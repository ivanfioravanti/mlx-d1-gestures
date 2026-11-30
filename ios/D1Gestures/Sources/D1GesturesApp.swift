// d1 gestures on iPhone and iPad: the front camera in, hand gesture and facial expression out, with d1-2B (Liquid AI)
// on Core AI (the Neural Engine or the GPU) or on MLX (the GPU). Everything stays on the device.
import D1Kit
import SwiftUI

@main
struct D1GesturesApp: App {
    var body: some Scene {
        WindowGroup { ContentView().preferredColorScheme(.dark) }
    }
}

let minFound = 0.7  // a box is drawn when d1 is at least this sure the hand / face is there (as the page's default)

// The labels for the keys of QUESTIONS (decide.py, coreai/questions.py), as on the web page.
let HAND = ["thumbs_up": "👍 Thumbs up", "thumbs_down": "👎 Thumbs down", "ok": "👌 OK", "peace": "✌️ Peace / Victory",
            "open_palm": "✋ Open palm", "pointing": "☝️ Pointing", "fist": "✊ Fist", "none": "· No gesture"]
let FACE = ["smile": "🙂 Smile", "sad": "🙁 Sad", "surprised": "😮 Surprised", "neutral": "😐 Neutral"]

@MainActor @Observable
final class Live {
    var compute = D1.Compute(rawValue: ProcessInfo.processInfo.environment["D1_COMPUTE"] ?? "") ?? .neuralEngine  // env: debugging
    var status = "Starting…" {
        didSet { if ProcessInfo.processInfo.environment["D1_TIMING"] != nil, !status.hasPrefix("Downloading") { print("d1 status: \(status)") } }
    }
    var progress: Double?  // the download, 0...1, while it runs
    var preparing = false  // Core AI specialising the model
    var cameraLive = false
    var decision: Decision?
    var size = CGSize(width: 16, height: 9)  // the decided frame's, for its boxes
    var rate = 0.0
    var inputTokens = 0
    var off: Set<String> = []  // "hand" / "face" switched off with a tap: no box, no bars
    let camera = Camera()
    private(set) var d1: D1?
    private var loop: Task<Void, Never>?
    private var loading: Task<Void, Never>?  // the download and start of `compute`'s model; a switch cancels it
    var hot = false  // the device's thermal state serious or critical: iOS slows the chips down

    // Teach d1 (TeachPanel): frames with and without the thing, the LoRA trained from them, and whether it is on
    var teachMode = TeachKind.newThing
    var thingName = ""
    var sharpenQuestion = "hand"
    var sharpenChoice = "ok"
    var positives: [[Float]] = []  // Frame.pixels of each capture
    var negatives: [[Float]] = []
    var capturing = false
    var training = false
    var teachStatus = ""
    var teachOpen = false  // the Teach panel open: the bars step aside so its buttons fit on screen
    var topProgress: Double?  // the trainable layers' download, 0...1
    var topReady = false
    var taughtName: String?  // what the LoRA learned ("thing" tile and box label); nil: nothing taught
    var taught = false
    var loraOn = true

    func start() async {
        UIApplication.shared.isIdleTimerDisabled = true  // the download and the first start both need d1 open
        loading = Task { await load() }
        await loading?.value
    }

    /// The camera opens only once a model is ready to read it.
    private func openCamera() async -> Bool {
        if cameraLive { return true }
        do { try await camera.start() } catch { status = error.localizedDescription; return false }
        cameraLive = true
        return true
    }

    func select(_ c: D1.Compute) async {
        guard c != compute || d1 == nil else { return }
        compute = c
        loop?.cancel(); loop = nil
        loading?.cancel()  // a download still running for the previous choice stops (its .part stays, to resume)
        d1 = nil; decision = nil  // one model in memory at a time
        taught = false; taughtName = nil; topReady = false  // a new model knows nothing taught
        loading = Task { await load() }
        await loading?.value
    }

    private func load() async {
        let c = compute
        do {
            var url = Models.local(c)
            if !Models.ready(c) {
                progress = 0
                status = "Downloading the \(c.label) model (once; keep d1 open)"
                defer { progress = nil }
                url = try await Models.fetch(c) { got, total in
                    Task { @MainActor in
                        guard total > 0 else { return }
                        self.progress = Double(got) / Double(total)
                        self.status = String(format: "Downloading the %@ model: %.1f of %.1f GB (once; keep d1 open)", c.label, Double(got) / 1e9, Double(total) / 1e9)
                    }
                }
            }
            guard c == compute else { return }
            status = c == .neuralEngine ? "Preparing the Neural Engine: a few minutes the first time and after an iOS update, then seconds…" : "Preparing the \(c.label)…"
            preparing = true
            defer { preparing = false }
            let t = Date()
            let m = try await D1(model: url, compute: c)
            guard c == compute, await openCamera() else { return }
            d1 = m
            inputTokens = m.layout.inputTokens
            status = String(format: "%@ ready in %.1f s", c.label, Date().timeIntervalSince(t))
            run(m)
        } catch {
            guard c == compute else { return }  // cancelled by a switch
            status = "\(c.label): \(error.localizedDescription)"
        }
    }

    /// Pauses the decisions (training needs the GPU and the model), runs `work`, then picks them up again.
    func paused<T>(_ work: (D1) async throws -> T) async throws -> T {
        guard let m = d1 else { throw TeachError("d1 is not ready yet") }
        loop?.cancel(); loop = nil
        defer { if d1 === m { run(m) } }
        return try await work(m)
    }

    /// One frame in flight at a time: the next one is the latest the camera has when this answer comes back.
    func run(_ m: D1) {
        loop = Task {
            var n = 0, t1 = Date()
            while !Task.isCancelled {
                guard let img = camera.latest else { try? await Task.sleep(for: .milliseconds(50)); continue }
                do {
                    let r = try await m.decide(img)
                    if Task.isCancelled { break }
                    decision = r
                    hot = ProcessInfo.processInfo.thermalState.rawValue >= ProcessInfo.ThermalState.serious.rawValue
                    size = CGSize(width: img.width, height: img.height)
                    n += 1
                    let dt = Date().timeIntervalSince(t1)
                    if dt > 1 { rate = Double(n) / dt; n = 0; t1 = Date() }
                } catch {
                    status = "\(compute.label): \(error.localizedDescription)"
                    try? await Task.sleep(for: .seconds(1.5))
                }
            }
        }
    }
}

extension D1.Compute {
    var label: String { self == .mlx ? "MLX GPU" : self == .gpu ? "GPU" : "Neural Engine" }
}

struct ContentView: View {
    @State private var live = Live()

    var body: some View {
        GeometryReader { g in
            if g.size.height > g.size.width {  // portrait: the camera on top, the rest under it
                VStack(spacing: 12) {
                    Stage(live: live, portrait: true).frame(maxHeight: g.size.height * 0.5)
                    Stats(live: live)
                    ScrollView { Side(live: live) }
                }
            } else {
                HStack(alignment: .top, spacing: 20) {
                    VStack(spacing: 12) {
                        Stage(live: live, portrait: false)
                        Stats(live: live)
                    }
                    ScrollView { Side(live: live) }.frame(width: 300)
                }
            }
        }
        .padding(16)
        .background(Color(red: 0.05, green: 0.07, blue: 0.09))
        .task { await live.start() }
    }
}

/// The mirrored camera with the hand and face boxes on it (the boxes mirror with the picture, their labels don't).
/// In portrait the frame is 9:16 and d1 sees it letterboxed (Frame.crop16x9).
struct Stage: View {
    let live: Live
    let portrait: Bool

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 18).fill(Color.white.opacity(0.04))
            if live.cameraLive {
                CameraPreview(layer: live.camera.preview)
                    .overlay { GeometryReader { g in boxes(g.size) }.scaleEffect(x: -1) }  // the preview layer mirrors itself
                    .clipShape(RoundedRectangle(cornerRadius: 18))
            } else {
                VStack(spacing: 14) {
                    if let p = live.progress {
                        ProgressView(value: p).tint(.orange).frame(maxWidth: 360)
                        Text("\(Int(p * 100))%").font(.title3.monospacedDigit().weight(.semibold))
                    } else if live.preparing {
                        ProgressView().controlSize(.large)
                    }
                    Text(live.status).foregroundStyle(.secondary).multilineTextAlignment(.center)
                }
                .padding(24)
            }
        }
        .aspectRatio(portrait ? 9 / 16 : 16 / 9, contentMode: .fit)
        .frame(maxWidth: .infinity)
    }

    @ViewBuilder func boxes(_ s: CGSize) -> some View {
        if let a = live.decision?.answers {
            ForEach([("hand_box", "hand", HAND, Color.orange), ("face_box", "face", FACE, Color.teal)], id: \.0) { key, q, labels, color in
                if !live.off.contains(q), let x = a.boxes[key], x.found >= minFound, let b = x.box, let c = a.choices[q], c.choice != "none" {
                    let u = Frame.uncrop(b, Int(live.size.width), Int(live.size.height))
                    let r = CGRect(x: u.left * s.width, y: u.top * s.height, width: (u.right - u.left) * s.width, height: (u.bottom - u.top) * s.height)
                    RoundedRectangle(cornerRadius: 10).stroke(color, lineWidth: 3)
                        .frame(width: r.width, height: r.height)
                        .overlay(alignment: .topLeading) {
                            Text("\(labels[c.choice] ?? c.choice) \(Int(c.confidence * 100))%")
                                .font(.caption.monospaced().weight(.semibold)).foregroundStyle(.black)
                                .padding(.horizontal, 6).padding(.vertical, 2).background(color, in: .rect(cornerRadius: 6))
                                .scaleEffect(x: -1).fixedSize().offset(y: r.minY < 24 ? 0 : -22)
                        }
                        .position(x: r.midX, y: r.midY)
                        .animation(.linear(duration: 0.12), value: r)
                }
            }
            if let name = live.taughtName, !live.off.contains("thing"), let x = a.boxes["thing_box"], x.found >= minFound, let b = x.box,
               let yes = a.choices["thing"]?.probabilities.first {
                let u = Frame.uncrop(b, Int(live.size.width), Int(live.size.height))
                let r = CGRect(x: u.left * s.width, y: u.top * s.height, width: (u.right - u.left) * s.width, height: (u.bottom - u.top) * s.height)
                RoundedRectangle(cornerRadius: 10).stroke(Color.green, lineWidth: 3)
                    .frame(width: r.width, height: r.height)
                    .overlay(alignment: .topLeading) {
                        Text("\(name) \(Int(yes * 100))%")  // its name, not "Yes"
                            .font(.caption.monospaced().weight(.semibold)).foregroundStyle(.black)
                            .padding(.horizontal, 6).padding(.vertical, 2).background(Color.green, in: .rect(cornerRadius: 6))
                            .scaleEffect(x: -1).fixedSize().offset(y: r.minY < 24 ? 0 : -22)
                    }
                    .position(x: r.midX, y: r.midY)
                    .animation(.linear(duration: 0.12), value: r)
            }
        }
    }
}

struct Side: View {
    let live: Live
    @AppStorage("d1-all-bars") private var allBars = false  // default: each question's 3 likeliest choices

    var body: some View {
        let a = live.decision?.answers
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                headline("hand", a?.choices["hand"], HAND)
                headline("face", a?.choices["face"], FACE)
            }
            if !live.teachOpen {
                if !live.off.contains("hand") {
                    bars(a?.choices["hand"], HAND, order: ["thumbs_up", "thumbs_down", "ok", "peace", "open_palm", "pointing", "fist", "none"])
                }
                if !live.off.contains("face") { bars(a?.choices["face"], FACE, order: ["smile", "sad", "surprised", "neutral"]) }
                if !live.off.contains("hand") || !live.off.contains("face") {
                    Button(allBars ? "Top 3 only" : "All choices") { allBars.toggle() }.font(.caption).frame(maxWidth: .infinity, alignment: .trailing)
                }
            }
            if let name = live.taughtName { thing(name, a?.choices["thing"]) }
            HStack {
                Picker("Backend", selection: Binding(get: { live.compute }, set: { c in Task { await live.select(c) } })) {
                    ForEach(D1.Compute.allCases, id: \.self) { Text($0 == .gpu ? "Core AI GPU" : $0.label).tag($0) }
                }
                .pickerStyle(.segmented)
                if live.taught {  // the LoRA live, a 0 ms switch: compare with and without
                    Button(live.loraOn ? "LoRA: ON" : "LoRA: OFF") { Task { await live.toggleLoRA() } }
                        .buttonStyle(.bordered).tint(live.loraOn ? .orange : .gray).font(.callout.monospaced())
                }
            }
            TeachPanel(live: live)
            Text(live.status).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Text("d1-2B by Liquid AI, on Core AI or MLX. Frames never leave this device.").font(.caption2).foregroundStyle(.tertiary)
        }
    }

    /// Tap to switch the question's box and bars off (and on again).
    func headline(_ q: String, _ c: ChoiceAnswer?, _ labels: [String: String]) -> some View {
        let off = live.off.contains(q)
        return Button {
            if off { live.off.remove(q) } else { live.off.insert(q) }
        } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text(q.uppercased()).font(.caption2.monospaced()).foregroundStyle(.secondary)
                Text(off ? "off" : c.map { $0.choice == "none" ? "—" : "\(labels[$0.choice] ?? $0.choice) \(Int($0.confidence * 100))%" } ?? "—")
                    .font(.headline).lineLimit(1).minimumScaleFactor(0.6)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10).background(Color.white.opacity(0.05), in: .rect(cornerRadius: 12))
            .opacity(off ? 0.4 : 1)
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(q), \(off ? "off" : "on")")
        .accessibilityHint("Shows or hides its box and its decision")
    }

    /// The taught thing's tile: its name and d1's yes or no (tap: hide it and its box).
    func thing(_ name: String, _ c: ChoiceAnswer?) -> some View {
        let off = live.off.contains("thing"), yes = c?.probabilities.first
        return Button {
            if off { live.off.remove("thing") } else { live.off.insert("thing") }
        } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text(name.uppercased()).font(.caption2.monospaced()).foregroundStyle(.secondary)
                Text(off ? "off" : yes.map { $0 >= 0.5 ? "Yes \(Int($0 * 100))%" : "No \(Int((1 - $0) * 100))%" } ?? "—")
                    .font(.headline).lineLimit(1)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10).background(Color.green.opacity(0.12), in: .rect(cornerRadius: 12))
            .opacity(off ? 0.4 : 1)
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(name), \(off ? "off" : "on")")
    }

    func bars(_ c: ChoiceAnswer?, _ labels: [String: String], order: [String]) -> some View {
        func prob(_ k: String) -> Double { c.flatMap { c in c.keys.firstIndex(of: k).map { c.probabilities[$0] } } ?? 0 }
        let shown = allBars ? order : Array(order.enumerated().sorted { (prob($0.1), -$0.0) > (prob($1.1), -$1.0) }.prefix(3).map(\.1))  // ties: list order
        return VStack(spacing: 3) {
            ForEach(shown, id: \.self) { k in
                let p = prob(k)
                let top = c?.choice == k
                HStack(spacing: 8) {
                    Text(labels[k] ?? k).font(.footnote).foregroundStyle(top ? .primary : .secondary).frame(width: 130, alignment: .leading).lineLimit(1)
                    ProgressView(value: p).tint(top ? .orange : .gray)
                    Text(c == nil ? "—" : "\(Int(p * 100))%").font(.footnote.monospacedDigit()).frame(width: 40, alignment: .trailing)
                }
                .animation(.linear(duration: 0.15), value: p)
            }
        }
        .animation(.easeOut(duration: 0.2), value: shown)
    }

}

/// Under the camera: how fast d1 decides, what it reads, and where it runs.
struct Stats: View {
    let live: Live

    var body: some View {
        Grid(horizontalSpacing: 10, verticalSpacing: 10) {
            GridRow {
                tile(live.hot ? "ms per decision · hot" : "ms per decision", live.decision.map { "\(Int($0.ms.rounded()))" })
                tile("decisions / s", live.rate > 0 ? String(format: "%.1f", live.rate) : nil)
            }
            GridRow {
                tile("input tokens", live.decision.map { "\($0.inputTokens)" } ?? (live.inputTokens > 0 ? "\(live.inputTokens)" : nil))
                tile("running on", live.decision.map { d in d.lora.map { (live.compute == .mlx ? "MLX GPU" : "NE + GPU") + ($0 ? " · LoRA" : "") } ?? live.compute.label })
            }
        }
    }

    func tile(_ name: String, _ value: String?) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(name.uppercased()).font(.caption2.monospaced()).foregroundStyle(.secondary).lineLimit(1).minimumScaleFactor(0.7)
            Text(value ?? "—").font(.title2.monospacedDigit().weight(.semibold)).lineLimit(1).minimumScaleFactor(0.5)
                .contentTransition(.numericText())
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 12).padding(.vertical, 8)
        .background(Color.white.opacity(0.05), in: .rect(cornerRadius: 12))
    }
}
