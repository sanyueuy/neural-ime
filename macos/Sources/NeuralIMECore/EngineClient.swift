import Darwin
import Foundation

public struct CandidateItem: Equatable, Codable {
    public let text: String
    public let consumed: Int
    public let syllables: [String]
    public let isFull: Bool

    enum CodingKeys: String, CodingKey {
        case text
        case consumed
        case syllables
        case isFull = "is_full"
    }

    public init(text: String, consumed: Int, syllables: [String], isFull: Bool) {
        self.text = text
        self.consumed = consumed
        self.syllables = syllables
        self.isFull = isFull
    }
}

public struct DecodeResponse: Equatable, Codable {
    public let ok: Bool
    public let cleaned: String
    public let displayPinyin: String
    public let candidates: [CandidateItem]

    enum CodingKeys: String, CodingKey {
        case ok
        case cleaned
        case displayPinyin = "display_pinyin"
        case candidates
    }

    public init(ok: Bool, cleaned: String, displayPinyin: String, candidates: [CandidateItem]) {
        self.ok = ok
        self.cleaned = cleaned
        self.displayPinyin = displayPinyin
        self.candidates = candidates
    }
}

public struct LLMStatus: Equatable, Codable, Sendable {
    public let enabled: Bool
    public let fix: Bool
    public let polish: Bool
    public let translate: Bool

    public init(enabled: Bool = false, fix: Bool = false, polish: Bool = false, translate: Bool = false) {
        self.enabled = enabled
        self.fix = fix
        self.polish = polish
        self.translate = translate
    }

    public func isTaskEnabled(_ mode: String) -> Bool {
        guard enabled else { return false }
        switch mode {
        case "fix": return fix
        case "polish": return polish
        case "translate": return translate
        default: return false
        }
    }
}

public protocol EngineBackend: AnyObject {
    func ping() -> Bool
    func decode(pinyin: String, context: String, fuzzy: Bool) -> DecodeResponse?
    func commit(syllables: [String], word: String)
    func forget(word: String)
    func reload()
    func getLLMStatus() -> LLMStatus
    func setLLMConfig(enabled: Bool?, fix: Bool?, polish: Bool?, translate: Bool?) -> LLMStatus
    func enhanceAsync(mode: String, text: String, completion: @Sendable @escaping (String?) -> Void)
}

/// Strictly local AF_UNIX client (`~/Library/Application Support/NeuralIME/engine.sock`).
/// Enforces 50ms send / 150ms receive timeouts so IMK MainActor never freezes.
public final class UnixSocketEngineClient: EngineBackend {
    public let socketPath: String
    private var fd: Int32 = -1
    private var recvBuffer = Data()

    public init(socketPath: String? = nil) {
        if let path = socketPath {
            self.socketPath = path
        } else {
            let home = FileManager.default.homeDirectoryForCurrentUser.path
            self.socketPath = "\(home)/Library/Application Support/NeuralIME/engine.sock"
        }
    }

    deinit {
        disconnect()
    }

    private func disconnect() {
        if fd >= 0 {
            Darwin.close(fd)
            fd = -1
        }
        recvBuffer.removeAll(keepingCapacity: false)
    }

    private func ensureConnected() -> Bool {
        if fd >= 0 {
            return true
        }
        let sock = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard sock >= 0 else { return false }

        var sndTimeout = timeval(tv_sec: 0, tv_usec: 50_000)
        var rcvTimeout = timeval(tv_sec: 0, tv_usec: 150_000)
        setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &sndTimeout, socklen_t(MemoryLayout<timeval>.size))
        setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &rcvTimeout, socklen_t(MemoryLayout<timeval>.size))

        var noSigPipe: Int32 = 1
        setsockopt(sock, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let utf8 = socketPath.utf8CString
        let maxLen = MemoryLayout.size(ofValue: addr.sun_path)
        guard utf8.count <= maxLen else {
            Darwin.close(sock)
            return false
        }
        withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: maxLen) { dst in
                for i in 0..<utf8.count {
                    dst[i] = utf8[i]
                }
            }
        }

        let len = socklen_t(MemoryLayout<sockaddr_un>.size)
        let rc = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.connect(sock, sa, len)
            }
        }
        if rc != 0 {
            Darwin.close(sock)
            return false
        }
        self.fd = sock
        return true
    }

    private func sendLine(_ obj: [String: Any]) -> Data? {
        guard let json = try? JSONSerialization.data(withJSONObject: obj) else { return nil }
        var payload = json
        payload.append(0x0A)

        for attempt in 0..<2 {
            if !ensureConnected() {
                if attempt == 0 { continue }
                return nil
            }
            let sent = payload.withUnsafeBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                var total = 0
                while total < raw.count {
                    let n = Darwin.send(fd, base.advanced(by: total), raw.count - total, 0)
                    if n <= 0 { return -1 }
                    total += n
                }
                return total
            }
            if sent < 0 {
                disconnect()
                continue
            }

            // Read until '\n'
            var chunk = [UInt8](repeating: 0, count: 4096)
            while true {
                if let nl = recvBuffer.firstIndex(of: 0x0A) {
                    let line = recvBuffer.prefix(upTo: nl)
                    recvBuffer.removeSubrange(recvBuffer.startIndex...nl)
                    return Data(line)
                }
                let n = Darwin.recv(fd, &chunk, chunk.count, 0)
                if n <= 0 {
                    disconnect()
                    break
                }
                recvBuffer.append(contentsOf: chunk[0..<n])
            }
        }
        return nil
    }

    public func ping() -> Bool {
        guard let data = sendLine(["op": "ping"]),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let ok = obj["ok"] as? Bool else {
            return false
        }
        return ok
    }

    public func decode(pinyin: String, context: String, fuzzy: Bool) -> DecodeResponse? {
        let req: [String: Any] = [
            "op": "decode",
            "pinyin": pinyin,
            "context": context,
            "fuzzy": fuzzy,
        ]
        guard let data = sendLine(req) else { return nil }
        return try? JSONDecoder().decode(DecodeResponse.self, from: data)
    }

    public func commit(syllables: [String], word: String) {
        _ = sendLine([
            "op": "commit",
            "syllables": syllables,
            "word": word,
        ])
    }

    public func forget(word: String) {
        _ = sendLine([
            "op": "forget",
            "word": word,
        ])
    }

    public func reload() {
        _ = sendLine(["op": "reload"])
    }

    public func getLLMStatus() -> LLMStatus {
        guard let data = sendLine(["op": "llm_status"]),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return LLMStatus()
        }
        return LLMStatus(
            enabled: (obj["enabled"] as? Bool) ?? false,
            fix: (obj["fix"] as? Bool) ?? false,
            polish: (obj["polish"] as? Bool) ?? false,
            translate: (obj["translate"] as? Bool) ?? false
        )
    }

    public func setLLMConfig(enabled: Bool?, fix: Bool?, polish: Bool?, translate: Bool?) -> LLMStatus {
        var req: [String: Any] = ["op": "llm_set_config"]
        if let e = enabled { req["enabled"] = e }
        if let f = fix { req["fix"] = f }
        if let p = polish { req["polish"] = p }
        if let t = translate { req["translate"] = t }
        guard let data = sendLine(req),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return LLMStatus()
        }
        return LLMStatus(
            enabled: (obj["enabled"] as? Bool) ?? false,
            fix: (obj["fix"] as? Bool) ?? false,
            polish: (obj["polish"] as? Bool) ?? false,
            translate: (obj["translate"] as? Bool) ?? false
        )
    }

    public func enhanceAsync(mode: String, text: String, completion: @Sendable @escaping (String?) -> Void) {
        let path = self.socketPath
        DispatchQueue.global(qos: .userInitiated).async {
            let result = Self.oneShotUnixRequest(
                socketPath: path,
                payloadObj: ["op": "llm_enhance", "mode": mode, "text": text],
                recvTimeoutSec: 5
            )
            var outText: String? = nil
            if let data = result,
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let ok = obj["ok"] as? Bool, ok,
               let txt = obj["text"] as? String, !txt.isEmpty {
                outText = txt
            }
            DispatchQueue.main.async {
                completion(outText)
            }
        }
    }

    private static func oneShotUnixRequest(socketPath: String, payloadObj: [String: Any], recvTimeoutSec: Int) -> Data? {
        guard let json = try? JSONSerialization.data(withJSONObject: payloadObj) else { return nil }
        var payload = json
        payload.append(0x0A)

        let sock = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
        guard sock >= 0 else { return nil }
        defer { Darwin.close(sock) }

        var sndTimeout = timeval(tv_sec: 1, tv_usec: 0)
        var rcvTimeout = timeval(tv_sec: recvTimeoutSec, tv_usec: 500_000)
        setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &sndTimeout, socklen_t(MemoryLayout<timeval>.size))
        setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &rcvTimeout, socklen_t(MemoryLayout<timeval>.size))
        var noSigPipe: Int32 = 1
        setsockopt(sock, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_un()
        addr.sun_family = sa_family_t(AF_UNIX)
        let utf8 = socketPath.utf8CString
        let maxLen = MemoryLayout.size(ofValue: addr.sun_path)
        guard utf8.count <= maxLen else { return nil }
        withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
            ptr.withMemoryRebound(to: CChar.self, capacity: maxLen) { dst in
                for i in 0..<utf8.count { dst[i] = utf8[i] }
            }
        }

        let len = socklen_t(MemoryLayout<sockaddr_un>.size)
        let rc = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.connect(sock, sa, len)
            }
        }
        guard rc == 0 else { return nil }

        let sent = payload.withUnsafeBytes { raw -> Int in
            guard let base = raw.baseAddress else { return -1 }
            return Darwin.send(sock, base, raw.count, 0)
        }
        guard sent > 0 else { return nil }

        var buf = Data()
        var chunk = [UInt8](repeating: 0, count: 4096)
        while true {
            if let nl = buf.firstIndex(of: 0x0A) {
                return Data(buf.prefix(upTo: nl))
            }
            let n = Darwin.recv(sock, &chunk, chunk.count, 0)
            if n <= 0 { break }
            buf.append(contentsOf: chunk[0..<n])
        }
        return nil
    }
}
