// Fixtures: cd coreai && .venv/bin/python export_app.py (MLX's logits and answers on the parity frames).
// End to end on this Mac: D1_MODEL=/path/d1_gpu_fp16.aimodel [D1_COMPUTE=gpu|neuralEngine] swift test
// All in MLX: D1_MLX=/path/LiquidAI/d1-2B-MLX-8bit/model.safetensors (xcodebuild: MLX's Metal shaders, TeachTests.swift)
import CoreGraphics
import Foundation
import ImageIO
import Testing
@testable import D1Kit

let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures")

struct Fixture: Decodable {
    let name: String
    let logits: [[Double]]
    let readout: [String: Want]
    let mlx: [String: Want]
}

struct Want: Decodable {
    let type: String
    let choice: String?
    let confidence: Double?
    let probabilities: [String: Double]?
    let box: [String: Double]?
    let found: Double?
    let noul: Double?
}

func load() throws -> [Fixture] {
    let url = fixtures.appendingPathComponent("fixtures.json")
    guard FileManager.default.fileExists(atPath: url.path) else {
        Issue.record("no fixtures: cd coreai && .venv/bin/python export_app.py"); return []
    }
    return try JSONDecoder().decode([Fixture].self, from: Data(contentsOf: url))
}

func image(_ name: String) -> CGImage {
    let src = CGImageSourceCreateWithURL(fixtures.appendingPathComponent(name + ".png") as CFURL, nil)!
    return CGImageSourceCreateImageAtIndex(src, 0, nil)!
}

func edges(_ b: Box) -> [String: Double] { ["top": b.top, "bottom": b.bottom, "left": b.left, "right": b.right] }

/// The same logits through mlx-vlm and through Swift: the same answers, to rounding.
@Test func readoutMatchesMlxVlm() throws {
    let layout = try Layout.bundled()
    for f in try load() {
        let got = layout.readout(f.logits.flatMap { $0.map(Float.init) })
        for (name, want) in f.readout {
            if want.type == "choice" {
                let c = try #require(got.choices[name])
                #expect(c.choice == want.choice, "\(f.name) \(name)")
                for (k, p) in zip(c.keys, c.probabilities) { #expect(abs(p - want.probabilities![k]!) < 1e-9, "\(f.name) \(name) \(k)") }
            } else {
                let b = try #require(got.boxes[name])
                #expect(abs(b.found - want.found!) < 1e-9, "\(f.name) \(name) found")
                #expect(abs(b.confidence - want.confidence!) < 1e-9, "\(f.name) \(name) confidence")
                #expect((b.box == nil) == (want.box == nil), "\(f.name) \(name) box")
                if let bb = b.box, let w = want.box { for (k, v) in edges(bb) { #expect(abs(v - w[k]!) < 1e-9, "\(f.name) \(name) \(k)") } }
            }
        }
    }
}

/// Swift's pixels against the Qwen3-VL processor's, on the same 640x360 frames: the same tensor.
@Test func pixelsMatchTheProcessor() throws {
    for f in try load() {
        let want = try Data(contentsOf: fixtures.appendingPathComponent(f.name + ".f32")).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let got = Frame.pixels(image(f.name))
        #expect(got.count == want.count)
        let diff = zip(got, want).map { abs($0 - $1) }.max()!
        #expect(diff < 1e-6, "\(f.name): max pixel diff \(diff)")
    }
}

/// d1's tokenizer in Swift against tokenizers': the same ids for " " + each name (export_app.py's names.json).
@Test func tokenizerMatchesPython() throws {
    struct Name: Decodable { let name: String; let ids: [Int] }
    for n in try JSONDecoder().decode([Name].self, from: Data(contentsOf: fixtures.appendingPathComponent("names.json"))) {
        #expect(Tokenizer.shared.encode(" " + n.name) == n.ids, "\(n.name)")
    }
    #expect(Tokenizer.clean("  red \t mug!? ") == "red mug" && Tokenizer.clean("pizza 🍕") == "pizza")
    #expect(throws: D1Error.self) { try Tokenizer.shared.name(" ?! ") }
    #expect(throws: D1Error.self) { try Tokenizer.shared.name("the big red ceramic coffee mug with a chipped handle") }
}

/// A name put into its bundled set (its tokens, their embeddings from Hugging Face) gives Python's own prompt for the
/// named questions, bit for bit, at the same positions.
@Test func namedPromptMatchesPython() async throws {
    struct Named: Decodable { let name: String; let file: String; let ids: [Int]; let inputTokens: Int; let pos: [Int] }
    let decoder = JSONDecoder()
    decoder.keyDecodingStrategy = .convertFromSnakeCase
    for n in try decoder.decode([Named].self, from: Data(contentsOf: fixtures.appendingPathComponent("named.json"))) {
        #expect(try Tokenizer.shared.name(n.name) == n.ids)
        let set = try await PromptSet.named(n.name)
        #expect(set.layout.inputTokens == n.inputTokens && set.layout.slots.map { $0.pos! } == n.pos, "\(n.name) layout")
        for k in ["text", "attend", "slots"] {
            let want = try Data(contentsOf: fixtures.appendingPathComponent("\(n.file)_\(k).f16"))
            #expect(set.raw[k]!.withUnsafeBytes { Data($0) } == want, "\(n.name) \(k)")
            #expect(flatten(set.inputs[k]!) == set.raw[k]!.map { Float($0) }, "\(n.name) \(k) NDArray")
        }
    }
}

/// coreai_backend.py's crop arithmetic.
@Test func cropAndUncrop() {
    let full = Box(top: 0, bottom: 1, left: 0, right: 1)
    #expect(Frame.uncrop(full, 640, 360) == full)
    #expect(Frame.uncrop(full, 400, 400) == Box(top: 87.0 / 400, bottom: 312.0 / 400, left: 0, right: 1))
    #expect(Frame.uncrop(full, 1000, 360) == Box(top: 0, bottom: 1, left: 180.0 / 1000, right: 820.0 / 1000))
    #expect(Frame.uncrop(Box(top: 0.5, bottom: 0.5, left: 0.25, right: 0.75), 640, 480)
            == Box(top: 240.0 / 480, bottom: 240.0 / 480, left: 0.25, right: 0.75))
}

/// A portrait frame is letterboxed: black bars left and right, the picture in the middle, boxes mapped back onto it.
@Test func portraitLetterbox() {
    let mid = Box(top: 0, bottom: 1, left: 0.5 - 0.5 * 720 / 2275, right: 0.5 + 0.5 * 720 / 2275)  // the picture's span
    let u = Frame.uncrop(mid, 720, 1280)
    #expect(abs(u.left) < 0.002 && abs(u.right - 1) < 0.002 && u.top == 0 && u.bottom == 1)
    let ctx = CGContext(data: nil, width: 720, height: 1280, bitsPerComponent: 8, bytesPerRow: 0,
                        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    ctx.setFillColor(gray: 1, alpha: 1); ctx.fill(CGRect(x: 0, y: 0, width: 720, height: 1280))
    let px = Frame.pixels(ctx.makeImage()!), row = 176 * 640
    #expect(px[row + 10] == -1 && px[row + 320] == 1 && px[row + 630] == -1)  // bar, picture, bar
}

/// Picture -> Swift pixels -> Core AI -> Swift readout, against MLX end to end (parity.py's gate: same choices, top
/// probability within 0.05, box edges within 0.03).
@Test(.enabled(if: ProcessInfo.processInfo.environment["D1_MODEL"] != nil)) func endToEndMatchesMlx() async throws {
    let env = ProcessInfo.processInfo.environment
    try await matchesMlx(try await D1(model: URL(fileURLWithPath: env["D1_MODEL"]!), compute: D1.Compute(rawValue: env["D1_COMPUTE"] ?? "gpu")!))
}

/// The same, all of it in MLX Swift (vision, 24 layers, readout) on the weights mlx-vlm ran for the fixtures.
@Test(.enabled(if: ProcessInfo.processInfo.environment["D1_MLX"] != nil)) func mlxBackendMatchesMlx() async throws {
    try await matchesMlx(try await D1(model: URL(fileURLWithPath: ProcessInfo.processInfo.environment["D1_MLX"]!), compute: .mlx))
}

func matchesMlx(_ d1: D1) async throws {
    let env = ProcessInfo.processInfo.environment
    var worstP = 0.0, worstEdge = 0.0
    for f in try load() {
        let r = try await d1.decide(image(f.name))
        var line = "\(f.name): \(Int(r.ms)) ms"
        for (name, want) in f.mlx {
            if want.type == "choice" {
                let c = try #require(r.answers.choices[name])
                let dp = abs(c.probabilities[c.keys.firstIndex(of: want.choice!)!] - want.confidence!)
                worstP = max(worstP, dp)
                line += " | \(name) \(c.choice) \(String(format: "%.2f", c.confidence)) (MLX \(want.choice!) \(String(format: "%.2f", want.confidence!)))"
                #expect(c.choice == want.choice, "\(f.name) \(name)")
                // the Neural Engine's one known miss (README): a uniform gray frame, same answer, its probability off a bit more
                withKnownIssue("Neural Engine on a uniform gray frame", isIntermittent: true) { #expect(dp <= 0.05, "\(f.name) \(name) p diff \(dp)") }
                    when: { env["D1_COMPUTE"] == "neuralEngine" && f.name == "blank_gray" }
            } else {
                let b = try #require(r.answers.boxes[name])
                #expect((b.box == nil) == (want.box == nil), "\(f.name) \(name) found")
                if let bb = b.box, let w = want.box {
                    let e = edges(bb).map { abs($0.value - w[$0.key]!) }.max()!
                    worstEdge = max(worstEdge, e)
                    line += " | \(name) edge \(String(format: "%.3f", e))"
                    #expect(e <= 0.03, "\(f.name) \(name) edge \(e)")
                }
            }
        }
        print(line)
    }
    print(String(format: "worst: probability %.4f, box edge %.4f", worstP, worstEdge))
}
