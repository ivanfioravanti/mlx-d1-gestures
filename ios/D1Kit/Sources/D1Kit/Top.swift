// d1-2B's text layers, its final norm and readout in MLX, on the GPU. The top ones (13...23) take the stream after
// layer 12 (the first two pieces of the split export, or MLX's own: Vision.swift) and can carry a LoRA, which Teach
// trains on the device.
// The same math as coreai/d1_torch.py's language half and mlx-vlm's lfm3 (the 8-bit weights of LiquidAI/d1-2B-MLX-8bit).
import Foundation
import MLX

final class Top: @unchecked Sendable {
    static let first = 13  // the first layer here: the split export's pieces 0 and 1 run layers 0...12
    static let kinds: [Kind] = [.conv, .conv, .full, .conv, .sliding, .conv, .full, .conv, .sliding, .conv, .full, .conv,  // 0...23,
                                .sliding, .conv, .full, .conv, .sliding, .conv, .full, .conv, .sliding, .conv, .full, .conv]  // config's layer_types
    enum Kind { case conv, full, sliding }
    static let D = 2048, H = 16, Hk = 4, hd = 128, window = 256
    static let eps: Float = 1e-5, ts: Float = 32  // the Neural Engine carries the stream at 32x (d1_ane.py TS)

    let w: [String: MLXArray]

    /// `url`: a safetensors file with at least the layers 13...23 and the final norm (TopWeights.fetch), or the whole
    /// model.safetensors (vision tower and all 24 layers: D1's .mlx). The token embeddings stay on disk: the prompt
    /// comes embedded (prompt/text.f16).
    init(url: URL) throws {
        w = try loadArrays(url: url).filter { !$0.key.hasPrefix("language_model.model.embed_tokens.") }
        for l in Top.first..<Top.kinds.count { precondition(w[Top.key(l, "operator_norm.weight")] != nil, "\(url.lastPathComponent) lacks layer \(l)") }
        eval(Array(w.values))
    }

    static func key(_ l: Int, _ name: String) -> String { "language_model.model.layers.\(l).\(name)" }

    /// The modules a LoRA adapts (as the Mac's DEFAULT_TARGET_MODULES), "<layer>.<module>", with their (in, out) sizes.
    lazy var targets: [(name: String, inDims: Int, outDims: Int)] = (Top.first..<Top.kinds.count).flatMap { i -> [(String, Int, Int)] in
        let mods = (Top.kinds[i] == .conv ? ["conv.in_proj", "conv.out_proj"]
                    : ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "self_attn.gate_proj"])
            + ["feed_forward.w1", "feed_forward.w2", "feed_forward.w3"]
        return mods.map { m in
            let q = w[Top.key(i, m + ".weight")]!  // [out, in / 4] uint32: 8-bit
            return ("\(i).\(m)", q.dim(1) * 4, q.dim(0))
        }
    }

    /// The prompt-side constants of one question set, for T tokens.
    struct Prompt {
        let T: Int
        let full: MLXArray     // [T, T] bool: query i reads key j (d1's set mask)
        let sliding: MLXArray  // [T, T] bool: causal, 256 back
        let rope: [Kind: (cos: MLXArray, sin: MLXArray)]  // [T, hd] fp16
        let pos: MLXArray      // the answer slots' positions [S] int32
        let head: MLXArray     // the readout tokens' embeddings [U, D] fp16
        let columns: Int       // U, the logits' padded width (Layout.columns)
        let text: MLXArray     // the prompt's embeddings around the picture [T - 220, D] fp16 (MLX's own layers 0...12)
    }

    static func prompt(_ set: PromptSet) -> Prompt {
        let layout = set.layout, attend = set.raw["attend"]!
        let T = layout.inputTokens, tMax = layout.prompt["attend"]![0]
        let full = MLXArray(attend, [tMax, tMax])[0 ..< T, 0 ..< T] .> Float16(0.5)
        let i = MLXArray(Int32(0) ..< Int32(T))
        let q = i.expandedDimensions(axis: 1), k = i.expandedDimensions(axis: 0)
        let sliding = (q .>= k) .&& (q .< k + Int32(window))
        func table(_ theta: Double, _ partial: Double) -> (MLXArray, MLXArray) {  // lfm3's RotaryEmbedding: NoPE pairs past `angles`
            let angles = Int(Double(hd) * partial) / 2
            var c = [Float16](), s = [Float16]()
            for p in 0..<T {
                let a = (0..<(hd / 2)).map { j in j < angles ? Double(p) * pow(theta, -Double(j) * 2 / Double(hd)) : 0 }
                for v in a + a { c.append(Float16(cos(v))); s.append(Float16(sin(v))) }
            }
            return (MLXArray(c, [T, hd]), MLXArray(s, [T, hd]))
        }
        let pos = MLXArray(layout.slots.map { Int32($0.pos!) })
        let U = layout.prompt["head"]![0], text = layout.prompt["text"]!
        return Prompt(T: T, full: full, sliding: sliding,
                      rope: [.full: table(1_000_000, 0.5), .sliding: table(10_000, 1)],
                      pos: pos, head: MLXArray(set.raw["head"]!, [U, D]), columns: U,
                      text: MLXArray(set.raw["text"]!, text)[0 ..< (T - Vision.tokens)])
    }

    /// A LoRA: per target module A [in, r] and B [r, out] (fp32), applied as x + scale (x A) B.
    struct LoRA {
        var names: [String]
        var params: [MLXArray]  // A0, B0, A1, B1, ... in `names` order
        let scale: Float
        var byName: [String: (MLXArray, MLXArray)] {
            Dictionary(uniqueKeysWithValues: names.enumerated().map { ($1, (params[2 * $0], params[2 * $0 + 1])) })
        }

        /// For decisions after training: A and scale * B in fp16, so the LoRA runs in the stream's own dtype (no fp32 copies
        /// of the activations, about 140 casts a decision); training keeps fp32.
        func fp16() -> LoRA {
            let p = params.indices.map { i in (i % 2 == 0 ? params[i] : scale * params[i]).asType(.float16) }
            eval(p)
            return LoRA(names: names, params: p, scale: 1)
        }
    }

    func freshLoRA(rank: Int, alpha: Float) -> LoRA {
        var p: [MLXArray] = []
        for t in targets {
            p.append(MLXRandom.normal([t.inDims, rank]) * (1 / Float(t.inDims).squareRoot()))
            p.append(MLXArray.zeros([rank, t.outDims]))
        }
        return LoRA(names: targets.map(\.name), params: p, scale: alpha / Float(rank))
    }

    /// The final hidden states at the answer slots, [S, D] fp32: `x` the stream after layer 12 [T, D] at its true scale (fp16).
    func hidden(_ x: MLXArray, _ p: Prompt, lora: [String: (MLXArray, MLXArray)]?, scale: Float) -> MLXArray {
        let x = run(x.expandedDimensions(axis: 0), p, Top.first..<Top.kinds.count, lora: lora, scale: scale)
        let n = MLXFast.rmsNorm(x[0], weight: w["language_model.model.embedding_norm.weight"]!, eps: Top.eps)
        return n[p.pos].asType(.float32)
    }

    /// The stream [1, T, D] (fp16) through text layers `layers`, with a LoRA on the ones it adapts.
    func run(_ x: MLXArray, _ p: Prompt, _ layers: Range<Int>, lora: [String: (MLXArray, MLXArray)]?, scale: Float) -> MLXArray {
        var x = x
        for i in layers {
            let kind = Top.kinds[i]
            func W(_ n: String) -> MLXArray { w[Top.key(i, n)]! }
            func lin(_ h: MLXArray, _ m: String) -> MLXArray {
                let y = quantizedMM(h, W(m + ".weight"), scales: W(m + ".scales"), biases: W(m + ".biases"),
                                        transpose: true, groupSize: 64, bits: 8)
                guard let (a, b) = lora?["\(i).\(m)"] else { return y }
                if a.dtype == .float16 { return y + matmul(matmul(h, a), b) }  // LoRA.fp16: scale already in b
                return y + (scale * matmul(matmul(h.asType(.float32), a), b)).asType(y.dtype)
            }
            var h = MLXFast.rmsNorm(x, weight: W("operator_norm.weight"), eps: Top.eps)
            let T = p.T
            if kind == .conv {
                let bcx = split(lin(h, "conv.in_proj"), parts: 3, axis: -1)
                let bx = (bcx[0] * bcx[2]).asType(.float32)
                let kernel = W("conv.conv.weight").asType(.float32)  // [D, 7, 1]: y[t] = sum_k w[k] x[t + k - 6]
                let xp = padded(bx, widths: [0, IntOrPair((6, 0)), 0])
                var y = xp[0..., 0 ..< T, 0...] * kernel[0..., 0, 0]
                for k in 1..<7 { y = y + xp[0..., k ..< (k + T), 0...] * kernel[0..., k, 0] }
                h = lin(bcx[1] * y.asType(bcx[1].dtype), "conv.out_proj")
            } else {
                let (cos, sin) = p.rope[kind]!
                func rope(_ t: MLXArray) -> MLXArray {  // [1, heads, T, hd]
                    let a = t[.ellipsis, 0 ..< (Top.hd / 2)], b = t[.ellipsis, (Top.hd / 2)...]
                    return t * cos + concatenated([-b, a], axis: -1) * sin
                }
                let q = rope(MLXFast.rmsNorm(lin(h, "self_attn.q_proj").reshaped([1, T, Top.H, Top.hd]), weight: W("self_attn.q_norm.weight"), eps: Top.eps).transposed(0, 2, 1, 3))
                let k = rope(MLXFast.rmsNorm(lin(h, "self_attn.k_proj").reshaped([1, T, Top.Hk, Top.hd]), weight: W("self_attn.k_norm.weight"), eps: Top.eps).transposed(0, 2, 1, 3))
                let v = lin(h, "self_attn.v_proj").reshaped([1, T, Top.Hk, Top.hd]).transposed(0, 2, 1, 3)
                let o = MLXFast.scaledDotProductAttention(queries: q, keys: k, values: v, scale: 1 / Float(Top.hd).squareRoot(),
                                                          mask: .array(kind == .full ? p.full : p.sliding))
                let gated = o.transposed(0, 2, 1, 3) * sigmoid(lin(h, "self_attn.gate_proj")).expandedDimensions(axis: -1)
                h = lin(gated.reshaped([1, T, Top.D]), "self_attn.o_proj")
            }
            x = x + MLXFast.rmsNorm(h, weight: W("post_operator_norm.weight"), eps: Top.eps)
            let f = MLXFast.rmsNorm(x, weight: W("ffn_norm.weight"), eps: Top.eps)
            let g = lin(f, "feed_forward.w1")
            let m = lin(g * sigmoid(g) * lin(f, "feed_forward.w3"), "feed_forward.w2")
            x = x + MLXFast.rmsNorm(m, weight: W("post_ffn_norm.weight"), eps: Top.eps)
        }
        return x
    }

    /// The readout logits [S, U] (fp32) for the slots.
    func logits(_ x: MLXArray, _ p: Prompt, lora: LoRA?) -> MLXArray {
        matmul(hidden(x, p, lora: lora?.byName, scale: lora?.scale ?? 1), p.head.asType(.float32).transposed())
    }

    /// As the export gives them: row-major [rows x columns], the first S rows ours (Layout.readout's input).
    func paddedLogits(_ x: MLXArray, _ p: Prompt, lora: LoRA?, rows: Int) -> [Float] {
        let l = logits(x, p, lora: lora)
        let out = padded(l, widths: [IntOrPair((0, rows - l.dim(0))), 0])
        return out.asArray(Float.self)
    }
}
