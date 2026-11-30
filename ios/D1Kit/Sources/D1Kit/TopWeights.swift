// The weights Top needs (layers 13...23 and the final norm, 0.7 GB of the 2.2 GB file), straight from the official
// LiquidAI/d1-2B-MLX-8bit on Hugging Face with HTTP range requests, written as a small safetensors file.
import Foundation

public enum TopWeights {
    public static let source = URL(string: "https://huggingface.co/LiquidAI/d1-2B-MLX-8bit/resolve/main/model.safetensors")!

    static func wanted(_ name: String) -> Bool {
        if name == "language_model.model.embedding_norm.weight" { return true }
        let p = "language_model.model.layers."
        guard name.hasPrefix(p), let i = Int(name.dropFirst(p.count).prefix { $0.isNumber }) else { return false }
        return i >= Top.first && i < Top.kinds.count
    }

    /// Downloads the tensors into `file` (moved into place only once complete); `progress(bytes, total)`.
    public static func fetch(to file: URL, progress: @escaping @Sendable (Int64, Int64) -> Void = { _, _ in }) async throws {
        let n = try await range(0, 8).withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }  // little-endian header length
        let header = try await range(8, Int64(n))
        guard var entries = try JSONSerialization.jsonObject(with: header) as? [String: Any] else { throw D1Error("bad safetensors header") }
        entries["__metadata__"] = nil
        let keep = entries.compactMap { k, v -> (String, [String: Any], Int64, Int64)? in
            guard wanted(k), let e = v as? [String: Any], let o = e["data_offsets"] as? [NSNumber] else { return nil }
            return (k, e, o[0].int64Value, o[1].int64Value)
        }.sorted { $0.2 < $1.2 }
        guard keep.count > 0 else { throw D1Error("no top-layer tensors in \(source.lastPathComponent)") }
        // the new header: the same tensors packed back to back in file order
        var out: [String: Any] = ["__metadata__": ["format": "mlx"]], at: Int64 = 0
        for (k, e, lo, hi) in keep {
            out[k] = ["dtype": e["dtype"]!, "shape": e["shape"]!, "data_offsets": [at, at + hi - lo]]
            at += hi - lo
        }
        var json = try JSONSerialization.data(withJSONObject: out, options: [.sortedKeys])
        json.append(contentsOf: [UInt8](repeating: 0x20, count: (8 - json.count % 8) % 8))  // pad the header to 8 bytes
        // the byte runs to fetch: neighbouring tensors in one request
        var runs: [(Int64, Int64)] = []
        for (_, _, lo, hi) in keep {
            if let last = runs.last, last.1 == lo { runs[runs.count - 1].1 = hi } else { runs.append((lo, hi)) }
        }
        let base = 8 + Int64(n), total = at
        let tmp = file.appendingPathExtension("part")
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        FileManager.default.createFile(atPath: tmp.path, contents: nil)
        let h = try FileHandle(forWritingTo: tmp)
        defer { try? h.close() }
        var len = UInt64(json.count)
        try h.write(contentsOf: Data(bytes: &len, count: 8) + json)
        var done: Int64 = 0
        for (lo, hi) in runs {
            var start = lo
            while start < hi {  // ponytail: 64 MB a request, all in memory; stream to disk if that ever matters
                let size = min(hi - start, 64 << 20)
                try h.write(contentsOf: try await range(base + start, size))
                start += size; done += size
                progress(done, total)
            }
        }
        try h.close()
        try? FileManager.default.removeItem(at: file)
        try FileManager.default.moveItem(at: tmp, to: file)
    }

    /// `count` bytes of the file (`url`) from `offset`, checking the server sent exactly those (206).
    static func range(_ offset: Int64, _ count: Int64, of url: URL = source) async throws -> Data {
        var req = URLRequest(url: url)
        req.setValue("bytes=\(offset)-\(offset + count - 1)", forHTTPHeaderField: "Range")
        for attempt in 0..<3 {
            do {
                let (data, resp) = try await URLSession.shared.data(for: req)
                let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
                guard code == 206, data.count == count else {
                    throw D1Error("Hugging Face sent \(data.count) bytes (HTTP \(code)) for a range of \(count)")
                }
                return data
            } catch where attempt < 2 {
                try await Task.sleep(for: .seconds(1 + attempt))
            }
        }
        fatalError("unreachable")
    }
}
