// d1-2B's vision tower and projector in MLX (fp16, as LiquidAI/d1-2B-MLX-8bit keeps them), and with them the text
// layers 0...12: the stream after layer 12 that the Neural Engine's first two pieces give, here on the GPU (D1's .mlx).
// The math of coreai/d1_torch.py's vision() and forward(), on the weights as mlx-vlm's lfm3_vl stores them.
import MLX

enum Vision {
    static let tokens = 220, imageStart = 5  // the picture's tokens, spliced in after the system prefix (d1_common)
    static let D = 1024, H = 16, Hk = 8, hd = 64, patch = 16, eps: Float = 1e-5
}

extension Top {
    /// Layers 0...12 in MLX: `px` (Frame.pixels, [3, height, width] in [-1, 1]) through the vision tower, spliced into the
    /// prompt, then the text layers below Teach's. The stream [T, D] fp16, as D1.stream gives it from the Neural Engine.
    func stream(_ px: [Float], height: Int, width: Int, _ p: Prompt) -> MLXArray {
        let image = vision(MLXArray(px, [3, height, width]).asType(.float16))
        let x = concatenated([p.text[0 ..< Vision.imageStart], image, p.text[Vision.imageStart...]], axis: 0)
        let s = run(x.expandedDimensions(axis: 0), p, 0..<Top.first, lora: nil, scale: 1)[0]
        eval(s)
        return s
    }

    /// The picture's 220 tokens [220, 2048] fp16, its patches in raster order (row, column) throughout.
    func vision(_ px: MLXArray) -> MLXArray {
        func W(_ n: String) -> MLXArray { w["vision_tower." + n]! }
        func lin(_ h: MLXArray, _ n: String) -> MLXArray { matmul(h, W(n + ".weight").transposed()) }
        let D = Vision.D, ps = Vision.patch, gh = px.dim(1) / ps, gw = px.dim(2) / ps, N = gh * gw
        // the patchifier is a Linear over (channel, time, row, column) of 2 frames; a still's 2 frames are the same picture
        let patchifier = W("patchifier.weight").asType(.float32).reshaped([D, 3, 2, ps * ps]).sum(axis: 2).asType(.float16)
        let patches = px.reshaped([3, gh, ps, gw, ps]).transposed(1, 3, 0, 2, 4).reshaped([N, 3 * ps * ps])
        var x = MLXFast.rmsNorm(matmul(patches, patchifier.reshaped([D, 3 * ps * ps]).transposed()),
                                weight: W("embedding_norm.weight"), eps: Vision.eps)
        // 2-D RoPE: half the angles from the row, half from the column (fp32)
        let quarter = Vision.hd / 4
        let inv = pow(MLXArray(Float(1_000_000)), -MLXArray(Int32(0) ..< Int32(quarter)).asType(.float32) * 2 / Float(Vision.hd / 2))
        let n = MLXArray(Int32(0) ..< Int32(N))
        let rows = floorDivide(n, Int32(gw)).asType(.float32), cols = (n % Int32(gw)).asType(.float32)
        let angles = concatenated([rows.expandedDimensions(axis: 1) * inv, cols.expandedDimensions(axis: 1) * inv], axis: 1)
        let both = concatenated([angles, angles], axis: 1)  // [N, hd]
        let cos = MLX.cos(both).expandedDimensions(axis: 1), sin = MLX.sin(both).expandedDimensions(axis: 1)  // [N, 1, hd]
        func rope(_ t: MLXArray) -> MLXArray {  // [N, heads, hd]
            let t = t.asType(.float32), a = t[.ellipsis, 0 ..< (Vision.hd / 2)], b = t[.ellipsis, (Vision.hd / 2)...]
            return (t * cos + concatenated([-b, a], axis: -1) * sin).asType(.float16)
        }
        var i = 0
        while w["vision_tower.layers.\(i).operator_norm.weight"] != nil {
            let l = "layers.\(i)."
            let h = MLXFast.rmsNorm(x, weight: W(l + "operator_norm.weight"), eps: Vision.eps)
            if w["vision_tower." + l + "conv.in_proj.weight"] != nil {
                let bcv = split(lin(h, l + "conv.in_proj"), parts: 3, axis: -1)
                // 3x3 depthwise on the gh x gw grid, channels last (MLX's layout: the weight is [D, 3, 3, 1])
                let grid = conv2d((bcv[0] * bcv[2]).reshaped([1, gh, gw, D]), W(l + "conv.spatial_conv.weight"),
                                  padding: 1, groups: D)
                x = x + lin(bcv[1] * grid.reshaped([N, D]), l + "conv.out_proj")
            } else {
                let q = rope(MLXFast.rmsNorm(lin(h, l + "self_attn.q_proj").reshaped([N, Vision.H, Vision.hd]), weight: W(l + "self_attn.q_layernorm.weight"), eps: Vision.eps))
                let k = rope(MLXFast.rmsNorm(lin(h, l + "self_attn.k_proj").reshaped([N, Vision.Hk, Vision.hd]), weight: W(l + "self_attn.k_layernorm.weight"), eps: Vision.eps))
                let v = lin(h, l + "self_attn.v_proj").reshaped([N, Vision.Hk, Vision.hd])
                let o = MLXFast.scaledDotProductAttention(queries: q.transposed(1, 0, 2)[.newAxis], keys: k.transposed(1, 0, 2)[.newAxis],
                                                          values: v.transposed(1, 0, 2)[.newAxis], scale: 1 / Float(Vision.hd).squareRoot(), mask: .none)
                x = x + lin(o[0].transposed(1, 0, 2).reshaped([N, D]), l + "self_attn.out_proj")
            }
            let f = MLXFast.rmsNorm(x, weight: W(l + "ffn_norm.weight"), eps: Vision.eps)
            let g = lin(f, l + "feed_forward.w1")
            x = x + lin(g * sigmoid(g) * lin(f, l + "feed_forward.w3"), l + "feed_forward.w2")
            i += 1
        }
        // the projector: LayerNorm per patch, each 2x2 block of patches one token (blocks in raster order), an MLP
        func P(_ n: String) -> MLXArray { w["multi_modal_projector." + n]! }
        let normed = MLXFast.layerNorm(x, weight: P("layer_norm.weight"), bias: P("layer_norm.bias"), eps: 1e-6)
        let merged = normed.reshaped([gh / 2, 2, gw / 2, 2, D]).transposed(0, 2, 1, 3, 4).reshaped([N / 4, 4 * D])
        let y = matmul(merged, P("linear_1.weight").transposed()) + P("linear_1.bias")
        let gelu = y * 0.5 * (1 + erf(y * Float(0.5).squareRoot()))  // exact GELU, as nn.gelu
        return matmul(gelu, P("linear_2.weight").transposed()) + P("linear_2.bias")
    }
}
