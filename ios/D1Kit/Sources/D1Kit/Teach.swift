// Teach d1 on the device: a LoRA on the top 11 text layers (13...23), trained in MLX on the GPU from frames the camera
// caught with and without the thing, as decide.py's train_live_lora does on the Mac (rank 8, alpha 16, AdamW 2e-4 with
// warm-up and cosine decay, gradients accumulated over 4 frames, clipped at 1, 5 epochs).
//
// The Neural Engine runs layers 0...12 (pieces 0 and 1 of the split export; with .mlx, MLX runs them) once per frame;
// their stream is kept, and only the layers above it learn, so training never touches the Neural Engine. Afterwards
// every decision runs the same way: to layer 12, then MLX with the LoRA on or off (a 0 ms switch).
import CoreAI
import Foundation
import MLX

public enum TeachMode: Sendable, Equatable {
    case newThing(name: String)  // a yes/no and a box for it by its name, as the Mac asks (teach in coreai/questions.py)
    case sharpen(question: String, choice: String)  // one option of a choice question already asked

    var isNewThing: Bool { if case .newThing = self { true } else { false } }
}

public struct TeachResult: Sendable {
    public let positives: Int, negatives: Int, boxed: Int  // boxed: positive frames whose box base d1 found
    public let prepSeconds: Double, trainSeconds: Double
    public let loss: Double, accuracy: Double  // the last epoch's mean loss; the trained answer right on its own frames
}

public struct TeachProgress: Sendable {
    public let phase: String  // "frames" or "training"
    public let done: Int, total: Int
    public let loss: Double?
}

struct Taught {
    let set: PromptSet
    let prompt: Top.Prompt
    let lora: Top.LoRA
}

extension D1 {
    /// Whether this model can learn: the Neural Engine export in 4 pieces (layers 0...12 are its first two), or MLX.
    public var canTeach: Bool { fns.count == 4 || compute == .mlx }
    public var hasTop: Bool { top != nil }
    public var isTaught: Bool { taught != nil }

    /// Loads the top layers' weights (TopWeights.fetch), once (.mlx has them already).
    public func loadTop(_ url: URL) throws {
        if top == nil {
            Memory.cacheLimit = 256 << 20
            top = try Top(url: url)
        }
    }

    /// The LoRA on or off for the next decisions (after Teach).
    public func setLoRA(_ on: Bool) { loraOn = on }

    /// Forgets what was taught: back to the default questions, as before.
    public func forget() {
        taught = nil
        Memory.clearCache()
    }

    /// The mode's questions: a new thing's by its name (the first time a name is used, its embeddings download), else the
    /// default ones.
    func questionSet(_ mode: TeachMode) async throws -> PromptSet {
        guard case .newThing(let name) = mode else { return base }
        if teachSet?.name != name { teachSet = (name, try await PromptSet.named(name)) }
        return teachSet!.set
    }

    /// Layers 0...12 on the Neural Engine (or MLX): the stream [T, D] at its true scale, fp16, for one picture's pixels.
    func stream(_ px: [Float], _ set: PromptSet, _ p: Top.Prompt) async throws -> MLXArray {
        guard canTeach else { throw D1Error("Teach needs the Neural Engine model (4 pieces) or MLX") }
        if compute == .mlx { return top!.stream(px, height: layout.height, width: layout.width, p) }
        func take(_ o: inout InferenceFunction.Outputs) throws -> NDArray {
            guard let a = o.remove("x")?.ndArray else { throw D1Error("the model gave no x") }
            return a
        }
        setPixels(px)
        let attend = set.inputs["attend"]!
        var o = try await fns[0].run(inputs: ["image": input, "text": set.inputs["text"]!, "attend": attend])
        var x = try take(&o)
        var m = try await fns[1].run(inputs: ["x": x, "attend": attend])
        x = try take(&m)
        // [1, D, 1, T_MAX] fp16 (any strides) -> [T, D]
        let d = x.shape[1], tMax = x.shape[3], T = set.layout.inputTokens
        var buf = [Float16](repeating: 0, count: d * tMax)
        x.view(as: Float16.self).withUnsafePointer { ptr, _, strides in
            let sd = strides[1], st = strides[3]
            buf.withUnsafeMutableBufferPointer { out in
                if st == 1 && sd == tMax { out.baseAddress!.update(from: ptr, count: d * tMax); return }  // packed: one copy
                for c in 0..<d { for t in 0..<tMax { out[c * tMax + t] = ptr[c * sd + t * st] } }
            }
        }
        let s = (MLXArray(buf, [d, tMax]).transposed()[0 ..< T] * Float16(1 / Top.ts)).asType(.float16)
        eval(s)
        return s
    }

    /// To layer 12 (stream), then MLX 13...23: after Teach (`lora`), or every decision with .mlx.
    func decideTop(_ px: [Float], _ set: PromptSet, _ p: Top.Prompt, lora: Top.LoRA?, start: Date) async throws -> Decision {
        guard let top else { throw D1Error("the top layers are not loaded") }
        let t1 = Date()
        let x = try await stream(px, set, p)
        let t2 = Date()
        let logits = top.paddedLogits(x, p, lora: loraOn ? lora : nil, rows: set.layout.rows)
        let t3 = Date()
        let answers = set.layout.readout(logits)
        let ms = Date().timeIntervalSince(start) * 1000
        if D1.timing { print(String(format: "d1 MLX (ms): pixels %.0f | %@ 0-12 %.0f | MLX 13-23 %.0f | readout %.0f | total %.0f",
                                    t1.timeIntervalSince(start) * 1000, compute == .mlx ? "MLX" : "Neural Engine", t2.timeIntervalSince(t1) * 1000,
                                    t3.timeIntervalSince(t2) * 1000, Date().timeIntervalSince(t3) * 1000, ms)) }
        return Decision(answers: answers, ms: ms, inputTokens: set.layout.inputTokens, lora: lora.map { _ in loraOn })
    }

    /// Trains a LoRA from frames with the thing (`positives`) and without (`negatives`), each Frame.pixels' output; at
    /// least 2 of each. Then the LoRA is on, and decisions ask the mode's questions.
    public func teach(_ mode: TeachMode, positives: [[Float]], negatives: [[Float]], epochs: Int = 5, rank: Int = 8,
                      lr: Float = 2e-4, accumulate: Int = 4,
                      progress: @escaping @Sendable (TeachProgress) -> Void = { _ in }) async throws -> TeachResult {
        guard let top else { throw D1Error("the top layers are not loaded") }
        guard positives.count >= 2, negatives.count >= 2 else { throw D1Error("need at least 2 frames with it and 2 without") }
        let set = try await questionSet(mode)
        let layout = set.layout
        let prompt = Top.prompt(set)
        func question(_ n: String) throws -> Layout.Question {
            guard let q = layout.questions.first(where: { $0.name == n }) else { throw D1Error("no question \(n)") }
            return q
        }

        // What each frame should answer: per slot a hard option, "anything but" an option, or a soft spread (box edges)
        let main: Layout.Question, target: Int
        switch mode {
        case .newThing: main = try question("thing"); target = 0  // yes
        case .sharpen(let q, let c):
            main = try question(q)
            guard main.type == "choice", let i = main.keys?.firstIndex(of: c) else { throw D1Error("\(c) is not an option of \(q)") }
            target = i
        }
        let box = mode.isNewThing ? try question("thing_box") : nil
        let grid = Grid(layout.edgeGrid)
        var forms: [Int: MLXArray] = [:]
        func formsOf(_ k: Int) -> MLXArray {  // [options, most forms] into the logits' columns, short rows repeating their first
            if let f = forms[k] { return f }
            let rows = layout.slots[k].forms, width = rows.map(\.count).max()!
            let f = MLXArray(rows.flatMap { r in (r + Array(repeating: r[0], count: width - r.count)).map(Int32.init) }, [rows.count, width])
            forms[k] = f
            return f
        }
        struct Goal { let slot: Int; let gold: Int?; let not: MLXArray?; let soft: MLXArray?; let weight: Float }
        let others = MLXArray((0..<(main.keys?.count ?? 2)).filter { $0 != target }.map(Int32.init))

        let t0 = Date()
        var frames: [(x: MLXArray, goals: [Goal])] = []
        var boxed = 0
        let all = positives.map { ($0, true) } + negatives.map { ($0, false) }
        for (n, (px, positive)) in all.enumerated() {
            let x = try await stream(px, set, prompt)
            var goals = [Goal(slot: main.slots[0], gold: positive ? target : (mode.isNewThing ? 1 : nil),
                              not: positive || mode.isNewThing ? nil : others, soft: nil, weight: 1)]
            if let box {
                // where base d1 sees it: there (yes) and each edge a narrow Gaussian over the grid (decide.py, sigma 1%).
                // A frame with it but no box found teaches no box at all: untrained edges would draw one anywhere.
                if !positive {
                    goals.append(Goal(slot: box.slots[0], gold: 1, not: nil, soft: nil, weight: 1))  // not there
                } else if let b = layout.readout(top.paddedLogits(x, prompt, lora: nil, rows: layout.rows)).boxes["thing_box"]?.box {
                    boxed += 1
                    goals.append(Goal(slot: box.slots[0], gold: 0, not: nil, soft: nil, weight: 1))
                    for (slot, v) in zip(box.slots[1...], [b.top, b.bottom, b.left, b.right]) {
                        goals.append(Goal(slot: slot, gold: nil, not: nil, soft: MLXArray(Teach.gaussian(v, grid.values)), weight: 0.5))
                    }
                }
            }
            frames.append((x, goals))
            progress(TeachProgress(phase: "frames", done: n + 1, total: all.count, loss: nil))
        }
        let prep = Date().timeIntervalSince(t0)

        func loss(_ x: MLXArray, _ goals: [Goal], _ lora: Top.LoRA) -> MLXArray {
            let l = top.logits(x, prompt, lora: lora)
            var total = MLXArray(Float(0)), weights: Float = 0
            for g in goals {
                let scores = take(l[g.slot], formsOf(g.slot)).max(axis: -1) / Float(layout.slots[g.slot].temperature)
                let logp = scores - logSumExp(scores)
                let one = g.soft.map { -($0 * logp).sum() } ?? g.not.map { -logSumExp(take(logp, $0)) } ?? -logp[g.gold!]
                total = total + one * g.weight
                weights += g.weight
            }
            return total / weights
        }

        // AdamW as mlx.optimizers (no bias correction), the Mac's schedule: 10% linear warm-up from 1e-6, cosine to 5%
        MLXRandom.seed(42)
        var lora = top.freshLoRA(rank: rank, alpha: 2 * Float(rank))
        var m = lora.params.map { MLXArray.zeros(like: $0) }, v = m
        let steps = epochs * Int((Double(frames.count) / Double(accumulate)).rounded(.up))
        let warm = max(1, steps / 10)
        func rate(_ s: Int) -> Float {
            if s < warm { return 1e-6 + (lr - 1e-6) * Float(s) / Float(warm) }
            let decay = Float(max(1, steps - warm)), end = lr * 0.05
            return end + (lr - end) * 0.5 * (1 + cos(Float.pi * min(Float(s - warm), decay) / decay))
        }
        var rng = Teach.Seeded(42)  // the same frames train the same LoRA
        var step = 0, last = 0.0
        let t1 = Date()
        for _ in 0..<epochs {
            var sum = 0.0, acc: [MLXArray]? = nil, count = 0
            let order = frames.indices.shuffled(using: &rng)
            for (n, i) in order.enumerated() {
                let f = frames[i]
                let names = lora.names, scale = lora.scale
                let vg = valueAndGrad({ (p: [MLXArray]) -> [MLXArray] in [loss(f.x, f.goals, Top.LoRA(names: names, params: p, scale: scale))] },
                                      argumentNumbers: lora.params.indices)  // every array: the default is the first only
                let (value, grads) = vg(lora.params)
                acc = acc.map { zip($0, grads).map { $0 + $1 } } ?? grads
                eval(value, acc!)
                sum += Double(value[0].item(Float.self)); count += 1
                if count == accumulate || n == order.count - 1 {
                    let g = acc!.map { $0 / Float(count) }
                    let norm = sqrt(g.map { ($0 * $0).sum() }.reduce(MLXArray(Float(0)), +))
                    let clip = minimum(MLXArray(Float(1)), 1 / (norm + 1e-6))
                    let a = rate(step)
                    for k in lora.params.indices {
                        let gk = g[k] * clip
                        m[k] = 0.9 * m[k] + 0.1 * gk
                        v[k] = 0.999 * v[k] + 0.001 * gk * gk
                        lora.params[k] = lora.params[k] * (1 - a * 0.01) - a * m[k] / (sqrt(v[k]) + 1e-8)
                    }
                    eval(lora.params, m, v)
                    step += 1; acc = nil; count = 0
                    progress(TeachProgress(phase: "training", done: step, total: steps, loss: sum / Double(n + 1)))
                }
            }
            last = sum / Double(order.count)
        }
        let train = Date().timeIntervalSince(t1)

        // right on its own frames: the main question's best option (for "anything but": not the target)
        var right = 0
        for f in frames {
            let g = f.goals[0]
            let best = take(top.logits(f.x, prompt, lora: lora)[g.slot], formsOf(g.slot)).max(axis: -1).argMax().item(Int.self)
            if g.not != nil ? best != target : best == g.gold { right += 1 }
        }
        taught = Taught(set: set, prompt: prompt, lora: lora.fp16())
        loraOn = true
        Memory.clearCache()
        return TeachResult(positives: positives.count, negatives: negatives.count, boxed: boxed, prepSeconds: prep,
                           trainSeconds: train, loss: last, accuracy: Double(right) / Double(frames.count))
    }
}

enum Teach {
    /// SplitMix64: a seeded shuffle.
    struct Seeded: RandomNumberGenerator {
        var state: UInt64
        init(_ seed: UInt64) { state = seed }
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    /// decide.py's gaussian_grid_target: a normalised Gaussian over the edge grid around `value`, sigma 1% of it (>= 0.75 bins).
    static func gaussian(_ value: Double, _ grid: [Double], sigma: Double = 0.01) -> [Float] {
        let n = grid.count, step = (grid[n - 1] - grid[0]) / Double(n - 1)
        let center = (min(max(value, grid[0]), grid[n - 1]) - grid[0]) / step
        let s = max(0.75, sigma * Double(n - 1))
        let e = (0..<n).map { exp(-0.5 * pow((Double($0) - center) / s, 2)) }
        let total = e.reduce(0, +)
        return e.map { Float($0 / total) }
    }
}
