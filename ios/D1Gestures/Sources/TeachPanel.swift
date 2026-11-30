// Teach d1 on the device, as the Mac page's "Teach d1 live": capture frames with the thing and without it, train a LoRA on
// d1's top 11 layers on the GPU (D1Kit Teach), then switch it on and off live. Needs the Neural Engine model (its first
// pieces give the stream the training starts from) and the trainable layers (0.7 GB, downloaded once), or MLX (has both).
import D1Kit
import SwiftUI

enum TeachKind: String, CaseIterable { case newThing = "New thing", sharpen = "Sharpen a choice" }

struct TeachError: LocalizedError {
    let errorDescription: String?
    init(_ s: String) { errorDescription = s }
}

extension Live {
    /// The trainable layers: downloaded the first time, then loaded into the model.
    func prepareTeach() async {
        guard !topReady, topProgress == nil, let m = d1, compute != .gpu else { return }
        if compute == .mlx { topReady = true; return }  // the whole model is in MLX already
        do {
            if !FileManager.default.fileExists(atPath: Models.top.path) {
                topProgress = 0
                defer { topProgress = nil }
                teachStatus = "Downloading the trainable layers (0.7 GB, once)…"
                try await TopWeights.fetch(to: Models.top) { got, total in
                    Task { @MainActor in self.topProgress = Double(got) / Double(max(1, total)) }
                }
            }
            try await m.loadTop(Models.top)
            topReady = true
            teachStatus = ""
        } catch {
            teachStatus = "Trainable layers: \(error.localizedDescription)"
        }
    }

    /// `count` frames from the camera, 0.2 s apart (move the thing between them), as frames with it or without it.
    func capture(positive: Bool, count: Int) async {
        guard !capturing, !training else { return }
        capturing = true
        defer { capturing = false }
        for i in 0..<count {
            guard let img = camera.latest else { teachStatus = "No camera frame yet."; return }
            let px = Frame.pixels(img)
            if positive { if positives.count < 30 { positives.append(px) } } else if negatives.count < 30 { negatives.append(px) }
            if i < count - 1 { try? await Task.sleep(for: .milliseconds(200)) }
        }
    }

    var canTrain: Bool {
        topReady && !training && !capturing && positives.count >= 2 && negatives.count >= 2
            && (teachMode == .sharpen || !thingName.trimmingCharacters(in: .whitespaces).isEmpty)
    }

    func train() async {
        guard canTrain else { return }
        training = true
        defer { training = false }
        let mode: TeachMode = teachMode == .newThing ? .newThing(name: thingName) : .sharpen(question: sharpenQuestion, choice: sharpenChoice)
        let pos = positives, neg = negatives, t = Date()
        let tick = Task { @MainActor in  // the clock while it trains
            while !Task.isCancelled, training {
                if !teachStatus.contains("·") { teachStatus = String(format: "Training… %.1f s", Date().timeIntervalSince(t)) }
                try? await Task.sleep(for: .milliseconds(100))
            }
        }
        defer { tick.cancel() }
        do {
            let r = try await paused { m in
                try await m.teach(mode, positives: pos, negatives: neg) { p in
                    Task { @MainActor in
                        self.teachStatus = p.phase == "frames" ? "Reading frames \(p.done)/\(p.total)…"
                            : String(format: "Training · step %d/%d · loss %.2f · %.0f s", p.done, p.total, p.loss ?? 0, Date().timeIntervalSince(t))
                    }
                }
            }
            taught = true; loraOn = true
            taughtName = teachMode == .newThing ? thingName.trimmingCharacters(in: .whitespaces) : nil
            off.remove("thing")
            rate = 0
            teachStatus = String(format: "Trained in %.0f s%@ · %.0f%% on its frames · LoRA ON", r.prepSeconds + r.trainSeconds,
                                 teachMode == .newThing ? " (\(r.boxed)/\(r.positives) boxed)" : "", r.accuracy * 100)
        } catch {
            teachStatus = "Training failed: \(error.localizedDescription)"
        }
    }

    func toggleLoRA() async {
        loraOn.toggle()
        rate = 0
        await d1?.setLoRA(loraOn)
    }

    /// Back to the default questions, nothing taught; the frames go too.
    func resetTeach() async {
        await d1?.forget()
        taught = false; taughtName = nil; loraOn = true
        positives = []; negatives = []
        rate = 0
        teachStatus = "Back to the default questions"
    }
}

struct TeachPanel: View {
    @Bindable var live: Live

    var body: some View {
        DisclosureGroup(isExpanded: $live.teachOpen) {
            VStack(alignment: .leading, spacing: 10) {
                if live.compute == .gpu {
                    Text("Teach runs on the Neural Engine model (its first layers feed the training) or MLX.").font(.caption).foregroundStyle(.secondary)
                    Button("Switch to the Neural Engine") { Task { await live.select(.neuralEngine) } }
                } else if !live.topReady {
                    if let p = live.topProgress {
                        ProgressView(value: p).tint(.orange)
                        Text("Downloading the trainable layers: \(Int(p * 100))% of 0.7 GB (once)").font(.caption).foregroundStyle(.secondary)
                    } else {
                        Text(live.teachStatus.isEmpty ? "Loading the trainable layers…" : live.teachStatus).font(.caption).foregroundStyle(.secondary)
                    }
                } else {
                    form
                }
            }
            .padding(.top, 8)
            .disabled(live.training)
        } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text("Teach d1").font(.headline)
                Text(live.taught ? live.teachStatus : "a LoRA trained here, on this device").font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
        .task(id: live.teachOpen && live.d1 != nil && live.compute != .gpu) {  // on opening, and once a switched model is ready
            if live.teachOpen { await live.prepareTeach() }
        }
        .padding(10).background(Color.white.opacity(0.05), in: .rect(cornerRadius: 12))
    }

    @ViewBuilder var form: some View {
        Picker("Mode", selection: $live.teachMode) {
            ForEach(TeachKind.allCases, id: \.self) { Text($0.rawValue).tag($0) }
        }
        .pickerStyle(.segmented)
        if live.teachMode == .newThing {
            TextField("What is it? (my badge, a mug, a logo)", text: $live.thingName)
                .textFieldStyle(.roundedBorder).autocorrectionDisabled()
            Text("With it: hold it up, vary angle and distance. Without it: hold up other things too, and show the empty scene.")
                .font(.caption2).foregroundStyle(.tertiary)
        } else {
            HStack {
                Picker("Question", selection: $live.sharpenQuestion) { Text("Hand").tag("hand"); Text("Face").tag("face") }
                Picker("Choice", selection: $live.sharpenChoice) {
                    ForEach(choices, id: \.self) { k in Text((live.sharpenQuestion == "hand" ? HAND : FACE)[k] ?? k).tag(k) }
                }
            }
            .onChange(of: live.sharpenQuestion) { live.sharpenChoice = choices[0] }
        }
        HStack(spacing: 8) {
            captureButton("+ With it", live.positives.count, positive: true, tint: .orange)
            captureButton("+ Without", live.negatives.count, positive: false, tint: .gray)
        }
        HStack {
            Button { Task { await live.train() } } label: {
                Label(live.training ? "Training…" : "Train LoRA", systemImage: "brain")
            }
            .buttonStyle(.borderedProminent).tint(.orange).disabled(!live.canTrain)
            Button("Clear") { live.positives = []; live.negatives = [] }.disabled(live.positives.isEmpty && live.negatives.isEmpty)
            Spacer()
            Button("Reset", role: .destructive) { Task { await live.resetTeach() } }.disabled(!live.taught)
        }
        if !live.teachStatus.isEmpty { Text(live.teachStatus).font(.caption.monospacedDigit()).foregroundStyle(.secondary) }
        Text("At least 2 of each, up to 30: vary angle and distance with it, show other things without it. ×8 takes 8 frames in 1.6 s.")
            .font(.caption2).foregroundStyle(.tertiary)
    }

    var choices: [String] {
        live.sharpenQuestion == "hand" ? ["thumbs_up", "thumbs_down", "ok", "peace", "open_palm", "pointing", "fist", "none"]
            : ["smile", "sad", "surprised", "neutral"]
    }

    func captureButton(_ title: String, _ n: Int, positive: Bool, tint: Color) -> some View {
        HStack(spacing: 4) {
            Button("\(title) (\(n))") { Task { await live.capture(positive: positive, count: 1) } }
                .buttonStyle(.borderedProminent).tint(tint)
            Button("×8") { Task { await live.capture(positive: positive, count: 8) } }.buttonStyle(.bordered)
        }
        .disabled(live.capturing || !live.cameraLive)
    }
}
