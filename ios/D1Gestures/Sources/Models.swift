// The two Core AI exports and the MLX weights, downloaded from Hugging Face on first use into Application Support (not
// backed up). The Neural Engine one comes in 4 pieces (coreai/export_ane_split.py): iOS's Neural Engine compiler can't
// take 3.1 GB at once. MLX runs LiquidAI/d1-2B-MLX-8bit's own model.safetensors (2.2 GB), one file.
import D1Kit
import Foundation

enum Models {
    static let repo = "ivanfioravanti/d1-2B-gestures-CoreAI"
    static func folder(_ c: D1.Compute) -> String {
        if c == .mlx { return "d1-2B-MLX-8bit.safetensors" }
        if let f = ProcessInfo.processInfo.environment["D1_MODEL_FOLDER"] { return f }  // debugging: another export already in models/
        return c == .gpu ? "d1_gpu_prompt_fp16.aimodel" : "d1_ane_prompt_split_fp16"  // the questions are inputs (D1Kit prompt/)
    }

    /// The folder's files, each moved into place only once complete: one .aimodel's, or each piece's.
    static func files(_ c: D1.Compute) -> [String] {
        let one = ["metadata.json", "main.hash", "main.mlirb"]
        return folder(c).hasSuffix(".aimodel") ? one : (0..<4).flatMap { p in one.map { "part\(p).aimodel/\($0)" } }
    }

    /// Teach's trainable layers (13...23 of LiquidAI/d1-2B-MLX-8bit, 0.7 GB), fetched with range requests (TopWeights).
    static let top = URL.applicationSupportDirectory.appendingPathComponent("models").appendingPathComponent("d1_top_8bit.safetensors")

    static func local(_ c: D1.Compute) -> URL {
        URL.applicationSupportDirectory.appendingPathComponent("models").appendingPathComponent(folder(c))
    }

    static func ready(_ c: D1.Compute) -> Bool {
        if c == .mlx { return FileManager.default.fileExists(atPath: local(c).path) }
        return files(c).allSatisfy { FileManager.default.fileExists(atPath: local(c).appendingPathComponent($0).path) }
    }

    /// The model folder, downloading what is missing; `progress(bytes, total)` over all of it (3.3 GB).
    static func fetch(_ c: D1.Compute, progress: @escaping @Sendable (Int64, Int64) -> Void) async throws -> URL {
        var dir = c == .mlx ? local(c).deletingLastPathComponent() : local(c)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try dir.setResourceValues(values)
        if c == .mlx {
            try await Download.run(TopWeights.source, to: local(c), progress: progress)
            return local(c)
        }
        let missing = files(c).filter { !FileManager.default.fileExists(atPath: dir.appendingPathComponent($0).path) }
        let sizes = try await Self.sizes(c)
        let total = missing.reduce(Int64(0)) { $0 + (sizes[$1] ?? 0) }
        var done: Int64 = 0
        for f in missing {
            let url = URL(string: "https://huggingface.co/\(repo)/resolve/main/\(folder(c))/\(f)")!
            let base = done
            try await Download.run(url, to: dir.appendingPathComponent(f)) { got, _ in progress(base + got, total) }
            done += sizes[f] ?? 0
        }
        return dir
    }

    /// Each file's size in the repo (for one progress bar over all of them), by its path inside the folder.
    static func sizes(_ c: D1.Compute) async throws -> [String: Int64] {
        struct Entry: Decodable { let path: String; let size: Int64? }
        let url = URL(string: "https://huggingface.co/api/models/\(repo)/tree/main/\(folder(c))?recursive=true")!
        let entries = try JSONDecoder().decode([Entry].self, from: try await URLSession.shared.data(from: url).0)
        return Dictionary(entries.map { (String($0.path.dropFirst(folder(c).count + 1)), $0.size ?? 0) }) { a, _ in a }
    }
}

/// One file over HTTPS into `dst`, resumable: it grows in `dst.part` by range requests of 32 MB, each retried, so a
/// timed-out request or a closed app carries on from where it stopped. ponytail: a resumed part is trusted to be of
/// the same revision (`resolve/main`); pin a commit in the URL if the repo files ever change.
enum Download {
    static func run(_ url: URL, to dst: URL, progress: @escaping @Sendable (Int64, Int64) -> Void) async throws {
        let part = dst.appendingPathExtension("part")
        try FileManager.default.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: part.path) { FileManager.default.createFile(atPath: part.path, contents: nil) }
        let h = try FileHandle(forWritingTo: part)
        defer { try? h.close() }
        var at = Int64(try h.seekToEnd()), total = Int64.max
        while at < total {
            let (data, size) = try await chunk(url, at, 32 << 20)
            total = size
            if data.isEmpty { break }  // 416: the part is already whole
            try h.write(contentsOf: data)
            at += Int64(data.count)
            progress(at, total)
        }
        try h.close()
        try? FileManager.default.removeItem(at: dst)
        try FileManager.default.moveItem(at: part, to: dst)
    }

    /// Up to `count` bytes from `offset`, and the file's whole size (Content-Range); 5 tries.
    static func chunk(_ url: URL, _ offset: Int64, _ count: Int64) async throws -> (Data, Int64) {
        var req = URLRequest(url: url)
        req.setValue("bytes=\(offset)-\(offset + count - 1)", forHTTPHeaderField: "Range")
        for attempt in 1... {
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                let r = resp as? HTTPURLResponse
                guard let r, r.statusCode == 206 || r.statusCode == 416,
                      let total = r.value(forHTTPHeaderField: "Content-Range")?.split(separator: "/").last.flatMap({ Int64($0) }) else {
                    throw URLError(.badServerResponse, userInfo: [NSLocalizedDescriptionKey:
                        "could not download \(url.lastPathComponent) (HTTP \((resp as? HTTPURLResponse)?.statusCode ?? 0))"])
                }
                return (r.statusCode == 416 ? Data() : data, total)
            } catch where attempt < 5 && !(error is CancellationError) {
                try await Task.sleep(for: .seconds(2 * attempt))
            }
        }
        fatalError("unreachable")
    }
}
