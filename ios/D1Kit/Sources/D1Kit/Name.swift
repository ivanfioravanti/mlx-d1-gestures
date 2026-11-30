// A new thing's name in Teach's questions, as the Mac asks them ("Is there a <name> visible in the image?", "Where is
// the <name>?"): d1's tokenizer splits it, its tokens' input embeddings come from Hugging Face (8 KB each, cached), and
// they go into the bundled set for that many tokens where its placeholder name was (coreai/export_app.py).
import CoreAI
import Foundation

/// d1's tokenizer (tokenizer.json), for a name only: byte-level BPE, the pre-tokenizer's regex, a piece in the
/// vocabulary whole as one token (ignore_merges), else merges by rank. tokenizer.bin holds the vocabulary as raw bytes
/// and the merges as id pairs. Special and added tokens (<think> and such) are not matched.
final class Tokenizer: Sendable {
    static let shared = try! Tokenizer()  // ponytail: loaded on the first Teach (0.2 s), kept
    static let split = try! NSRegularExpression(pattern: #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#)
    static let maxName = 8  // tokens: the longest name the bundled sets hold (612 of the export's 640 prompt tokens)

    let tokens: [[UInt8]]
    let ids: [[UInt8]: Int32]
    let ranks: [UInt64: Int32]  // (a << 32 | b): the merge's rank

    init() throws {
        let data = try Data(contentsOf: Bundle.module.url(forResource: "tokenizer", withExtension: "bin")!)
        var at = 0
        func u32() -> Int { defer { at += 4 }; return Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: at, as: UInt32.self) }) }
        var tokens: [[UInt8]] = [], ids: [[UInt8]: Int32] = [:], ranks: [UInt64: Int32] = [:]
        for i in 0..<u32() {
            let n = Int(data[at])
            tokens.append(Array(data[(at + 1)..<(at + 1 + n)]))
            ids[tokens[i]] = Int32(i)
            at += 1 + n
        }
        for r in 0..<u32() { ranks[UInt64(u32()) << 32 | UInt64(u32())] = Int32(r) }
        self.tokens = tokens; self.ids = ids; self.ranks = ranks
    }

    func encode(_ text: String) -> [Int] {
        let s = text as NSString
        return Tokenizer.split.matches(in: text, range: NSRange(location: 0, length: s.length)).flatMap { bpe(Array(s.substring(with: $0.range).utf8)) }
    }

    /// One pre-token: whole if it is a token, else its bytes merged, lowest rank first (leftmost on a tie), as tokenizers does.
    func bpe(_ bytes: [UInt8]) -> [Int] {
        if let id = ids[bytes] { return [Int(id)] }
        var parts = bytes.map { Int(ids[[$0]]!) }
        while parts.count > 1 {
            var best: (rank: Int32, at: Int)?
            for i in 0..<(parts.count - 1) {
                if let r = ranks[UInt64(parts[i]) << 32 | UInt64(parts[i + 1])], r < best?.rank ?? .max { best = (r, i) }
            }
            guard let b = best else { break }
            parts[b.at] = Int(ids[tokens[parts[b.at]] + tokens[parts[b.at + 1]]]!)
            parts.remove(at: b.at + 1)
        }
        return parts
    }

    /// A name as the questions hold it: NFC, whitespace collapsed, no trailing character but a letter or digit (it would
    /// merge with the "?" after it).
    static func clean(_ name: String) -> String {
        name.precomposedStringWithCanonicalMapping
            .replacingOccurrences(of: "\\s+", with: " ", options: .regularExpression)
            .replacingOccurrences(of: "[^\\p{L}\\p{N}]+$", with: "", options: .regularExpression)
            .trimmingCharacters(in: .whitespaces)
    }

    /// The name's tokens in the questions (after "a " / "the ": " " + name), 1...maxName of them.
    func name(_ name: String) throws -> [Int] {
        let clean = Tokenizer.clean(name)
        guard !clean.isEmpty else { throw D1Error("Type a name for it (letters or digits).") }
        let ids = encode(" " + clean)
        guard ids.count <= Tokenizer.maxName else {
            throw D1Error("“\(clean)” is \(ids.count) tokens for d1; names of up to \(Tokenizer.maxName) fit. Try a shorter one.")
        }
        return ids
    }
}

/// d1-2B's input embeddings, one token's row at a time: the Core AI repo's fp16 table (the one the bundled prompts are
/// made from, d1_common.embeddings), with HTTP range requests, each row kept in Application Support.
enum Embeddings {
    static let source = URL(string: "https://huggingface.co/ivanfioravanti/d1-2B-gestures-CoreAI/resolve/main/embed_tokens_fp16.npy")!
    static let dir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("d1-embeddings")

    /// Each token's row [D] fp16.
    static func rows(_ ids: [Int]) async throws -> [[Float16]] {
        var start: Int64?, out: [[Float16]] = []
        for id in ids {
            let file = dir.appendingPathComponent("\(id).f16")
            var data = try? Data(contentsOf: file)
            if data?.count != Top.D * 2 {
                do {
                    if start == nil { start = try await dataStart() }
                    data = try await TopWeights.range(start! + Int64(id * Top.D * 2), Int64(Top.D * 2), of: source)
                } catch {
                    throw D1Error("A new name needs its \(ids.count) token embeddings from Hugging Face, once: \(error.localizedDescription)")
                }
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
                try data!.write(to: file, options: .atomic)
            }
            out.append(data!.withUnsafeBytes { Array($0.bindMemory(to: Float16.self)) })
        }
        return out
    }

    /// Where the .npy's rows start, once its header says [128000, 2048] fp16 in C order.
    static func dataStart() async throws -> Int64 {
        let magic = try await TopWeights.range(0, 12, of: source)
        guard magic.starts(with: [0x93] + Array("NUMPY".utf8)) else { throw D1Error("\(source.lastPathComponent) is not a .npy") }
        let v1 = magic[6] == 1, at: Int64 = v1 ? 10 : 12  // the header's length: uint16 in version 1, uint32 after
        let n = v1 ? Int64(magic[8]) | Int64(magic[9]) << 8 : Int64(magic.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self) })
        let header = String(decoding: try await TopWeights.range(at, n, of: source), as: UTF8.self)
        guard header.contains("'<f2'"), header.contains("'fortran_order': False"), header.contains("(128000, \(Top.D))") else {
            throw D1Error("\(source.lastPathComponent) is not the [128000, \(Top.D)] fp16 table: \(header)")
        }
        return at + n
    }
}

extension PromptSet {
    /// Teach's questions for a thing called `name` (questions.teach in coreai): the bundled set for its token count, the
    /// name's embeddings where the placeholder's are (layout.nameSpans), for Core AI and for MLX.
    static func named(_ name: String) async throws -> PromptSet {
        let ids = try Tokenizer.shared.name(name)
        let rows = try await Embeddings.rows(ids).flatMap { $0 }
        var set = try PromptSet("_teach\(ids.count)")
        let shape = set.layout.prompt["text"]!, D = shape[1]
        for s in set.layout.nameSpans! { set.raw["text"]!.replaceSubrange((s * D)..<((s + ids.count) * D), with: rows) }
        set.inputs["text"] = PromptSet.array(set.raw["text"]!, shape)
        return set
    }
}
