// Teach on this Mac: the Neural Engine export's first two pieces, then layers 13...23 in MLX (with and without a LoRA).
//   cd ios/D1Kit && TEST_RUNNER_D1_MODEL=$PWD/../../coreai/out/d1_ane_prompt_split_fp16 \
//     xcodebuild test -scheme D1Kit -destination platform=macOS -configuration Release ENABLE_TESTABILITY=YES      # MLX needs xcodebuild (its Metal shaders), not swift test
// The top layers' weights download once (0.7 GB, TopWeights.fetch) to coreai/out/d1_top_8bit.safetensors, or D1_TOP.
// TEST_RUNNER_D1_MLX=<LiquidAI/d1-2B-MLX-8bit's model.safetensors> runs them on the .mlx backend too (layers 0...12 in MLX).
import CoreGraphics
import Foundation
import Testing
@testable import D1Kit

let env = ProcessInfo.processInfo.environment
let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("../../../..").standardized

func topWeights() async throws -> URL {
    let url = env["D1_TOP"].map { URL(fileURLWithPath: $0) } ?? repo.appendingPathComponent("coreai/out/d1_top_8bit.safetensors")
    if !FileManager.default.fileExists(atPath: url.path) {
        print("downloading the top layers to \(url.path)…")
        let t = Date()
        try await TopWeights.fetch(to: url)
        print(String(format: "downloaded in %.0f s", Date().timeIntervalSince(t)))
    }
    return url
}

/// The backends Teach runs on here: the Neural Engine with D1_MODEL, MLX with D1_MLX.
let teachBackends: [D1.Compute] = (env["D1_MODEL"] != nil ? [.neuralEngine] : []) + (env["D1_MLX"] != nil ? [.mlx] : [])

func teachD1(_ c: D1.Compute) async throws -> D1 {
    if c == .mlx { return try await D1(model: URL(fileURLWithPath: env["D1_MLX"]!), compute: .mlx) }
    let d1 = try await D1(model: URL(fileURLWithPath: env["D1_MODEL"]!), compute: .neuralEngine)
    try await d1.loadTop(try await topWeights())
    return d1
}

extension D1 {
    /// The answers with nothing taught but through the taught path (Neural Engine to layer 12, then MLX, no LoRA).
    func untaught(_ image: CGImage, _ mode: TeachMode) async throws -> Answers {
        let set = try await questionSet(mode)
        let p = Top.prompt(set)
        let x = try await stream(Frame.pixels(image), set, p)
        return set.layout.readout(top!.paddedLogits(x, p, lora: nil, rows: set.layout.rows))
    }
}

struct TeachFixture: Decodable { let name: String; let thing: String; let mlx: [String: Want] }

func flipped(_ img: CGImage) -> CGImage {
    let ctx = CGContext(data: nil, width: img.width, height: img.height, bitsPerComponent: 8, bytesPerRow: 0,
                        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    ctx.translateBy(x: CGFloat(img.width), y: 0); ctx.scaleBy(x: -1, y: 1)
    ctx.draw(img, in: CGRect(x: 0, y: 0, width: img.width, height: img.height))
    return ctx.makeImage()!
}

func crop(_ img: CGImage, _ x: Double, _ y: Double, _ w: Double, _ h: Double) -> CGImage {
    img.cropping(to: CGRect(x: x * Double(img.width), y: y * Double(img.height), width: w * Double(img.width), height: h * Double(img.height)))!
}

/// With nothing taught, Neural Engine (or MLX) layers 0...12 + MLX (13...23, 8-bit) gives MLX's own answers: the default questions
/// on the parity frames and the set named "robot" and "phone" on the teach frames (same choices, probabilities within
/// 0.05, box edges within 0.03).
@Test(arguments: teachBackends) func taughtPathMatchesMlx(_ backend: D1.Compute) async throws {
    let d1 = try await teachD1(backend)
    let base = TeachMode.sharpen(question: "hand", choice: "ok")  // any sharpen: the default questions
    var cases: [(String, TeachMode, [String: Want])] = try load().map { ($0.name, base, $0.mlx) }
    let teach = try JSONDecoder().decode([TeachFixture].self, from: Data(contentsOf: fixtures.appendingPathComponent("teach_named.json")))
    cases += teach.map { ($0.name, .newThing(name: $0.thing), $0.mlx) }
    for (name, mode, want) in cases {
        let t = Date()
        let got = try await d1.untaught(image(name), mode)
        var line = "\(name)\(mode.isNewThing ? " \(mode)" : ""): \(Int(Date().timeIntervalSince(t) * 1000)) ms"
        for (q, w) in want {
            if w.type == "box" {
                let b = try #require(got.boxes[q])
                line += " | \(q) found \(String(format: "%.2f", b.found)) (MLX \(String(format: "%.2f", w.found!)))"
                withKnownIssue("a box on the edge of being found", isIntermittent: true) {
                    #expect((b.box == nil) == (w.box == nil), "\(name) \(q) found \(b.found) vs \(w.found!)")
                } when: { abs(w.found! - 0.5) < 0.1 }
                if let bb = b.box, let ww = w.box {
                    let e = edges(bb).map { abs($0.value - ww[$0.key]!) }.max()!
                    #expect(e <= (backend == .mlx ? 0.03 : 0.04), "\(name) \(q) edge \(e)")  // NE: two weight sets (fp16 to layer 12, 8-bit above), an unsure edge moves a bin
                }
            } else {
                let c = try #require(got.choices[q])
                let p = w.type == "noul" ? c.probabilities[0] : c.probabilities[c.keys.firstIndex(of: w.choice!)!]
                let wp = w.type == "noul" ? w.noul! : w.confidence!
                line += " | \(q) \(w.type == "noul" ? "yes" : c.choice) \(String(format: "%.2f", p)) (MLX \(String(format: "%.2f", wp)))"
                if w.type != "noul" { #expect(c.choice == w.choice, "\(name) \(q)") }
                withKnownIssue("Neural Engine on a uniform gray frame", isIntermittent: true) { #expect(abs(p - wp) <= 0.05, "\(name) \(q) p \(p) vs \(wp)") }
                    when: { backend == .neuralEngine && name == "blank_gray" }
            }
        }
        print(line)
    }
}

/// Teach a new thing by its name: "robot" on the robot frames, not on people and other things (yournal: a phone held up).
/// After training, LoRA on: yes on the robot frames, no on the others; LoRA off: base d1's own answer to the named question.
@Test(arguments: teachBackends) func teachLearnsANewThing(_ backend: D1.Compute) async throws {
    let d1 = try await teachD1(backend)
    let robotMode = TeachMode.newThing(name: "robot")
    let robot = image("teach_reachy")
    let pos = [robot, flipped(robot), crop(robot, 0, 0, 0.85, 0.85), crop(robot, 0.15, 0.1, 0.85, 0.9)]
    let neg = ["teach_ivan", "teach_lux", "teach_yournal", "teach_mlx-learn"].map(image)
    let before = try await d1.untaught(robot, robotMode).choices["thing"]!.probabilities[0]
    let r = try await d1.teach(robotMode, positives: pos.map { Frame.pixels($0) }, negatives: neg.map { Frame.pixels($0) }) { p in
        if p.phase == "training", p.done % 5 == 0 || p.done == p.total { print("step \(p.done)/\(p.total) loss \(String(format: "%.3f", p.loss ?? 0))") }
    }
    print(String(format: "trained: %d+ %d- (%d boxed), frames %.1f s, training %.1f s, loss %.3f, %.0f%% right",
                 r.positives, r.negatives, r.boxed, r.prepSeconds, r.trainSeconds, r.loss, r.accuracy * 100))
    #expect(r.accuracy == 1)
    let names = ["robot", "robot flipped", "robot crop", "robot crop 2", "ivan", "lux", "yournal", "mlx-learn"]
    for (i, img) in (pos + neg).enumerated() {
        let want = i < pos.count, name = names[i]
        let on = try await d1.decide(img)
        await d1.setLoRA(false)
        let off = try await d1.decide(img)
        await d1.setLoRA(true)
        let y = on.answers.choices["thing"]!.probabilities[0], y0 = off.answers.choices["thing"]!.probabilities[0]
        let b = on.answers.boxes["thing_box"]!
        print(String(format: "%@: LoRA on yes %.3f box found %.2f (%d ms) | off yes %.3f (%d ms)", name, y, b.found, Int(on.ms), y0, Int(off.ms)))
        #expect(on.lora == true && off.lora == false && on.inputTokens == 598)  // "robot": 1 token
        #expect((y > 0.5) == want, "\(name): yes \(y)")
        if !want { #expect(b.box == nil, "\(name): a box") }  // the robot frames' boxes: only if base d1 found them (r.boxed)
    }
    let off = try await d1.untaught(robot, robotMode).choices["thing"]!.probabilities[0]
    #expect(abs(off - before) < 1e-6, "LoRA off must be base d1")
    await d1.forget()
    #expect(try await d1.decide(robot).lora == nil)
}

/// Sharpen a choice: frames of the person in the screenshot (smiling) taught as "surprised", others not.
@Test(arguments: teachBackends) func teachSharpensAChoice(_ backend: D1.Compute) async throws {
    let d1 = try await teachD1(backend)
    let pos = ["screenshot", "screenshot_flip", "screenshot_center60"].map(image)
    let neg = ["ivan", "blank_gray", "teach_lux"].map(image)
    let r = try await d1.teach(.sharpen(question: "face", choice: "surprised"), positives: pos.map { Frame.pixels($0) }, negatives: neg.map { Frame.pixels($0) })
    print(String(format: "sharpen: frames %.1f s, training %.1f s, loss %.3f, %.0f%% right", r.prepSeconds, r.trainSeconds, r.loss, r.accuracy * 100))
    #expect(r.accuracy >= 0.8)
    let a = try await d1.decide(pos[0])
    print("screenshot face with LoRA: \(a.answers.choices["face"]!.choice) \(a.answers.choices["face"]!.confidence)")
    #expect(a.answers.choices["face"]!.choice == "surprised")
    #expect(a.inputTokens == 578 && a.answers.boxes["hand_box"] != nil)
}

/// Teach a held-up thing base d1 already boxes (yournal's phone): every positive frame boxed, the box learned where base d1 put
/// it (edges within 0.05 with the LoRA on), and nothing found on the other pictures.
@Test(arguments: teachBackends) func teachLearnsAHeldThingWithItsBox(_ backend: D1.Compute) async throws {
    let d1 = try await teachD1(backend)
    let held = image("teach_yournal")
    let pos = [held, crop(held, 0, 0, 0.9, 0.9), crop(held, 0.1, 0.1, 0.9, 0.9)]
    let neg = ["teach_ivan", "teach_lux", "teach_reachy", "teach_mlx-learn"].map(image)
    let base = try #require(try await d1.untaught(held, .newThing(name: "phone")).boxes["thing_box"]?.box)
    let r = try await d1.teach(.newThing(name: "phone"), positives: pos.map { Frame.pixels($0) }, negatives: neg.map { Frame.pixels($0) })
    print(String(format: "held: %d boxed, training %.1f s, %.0f%% right", r.boxed, r.trainSeconds, r.accuracy * 100))
    #expect(r.boxed == pos.count && r.accuracy == 1)
    let a = try await d1.decide(held).answers
    let b = try #require(a.boxes["thing_box"]?.box)
    let e = edges(b).map { abs($0.value - edges(base)[$0.key]!) }.max()!
    print("held box with LoRA \(edges(b)), base \(edges(base)), edge diff \(e)")
    #expect(e <= 0.05)
    for img in neg { #expect(try await d1.decide(img).answers.boxes["thing_box"]?.box == nil) }
}
