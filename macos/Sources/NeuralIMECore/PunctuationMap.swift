import Foundation

public final class PunctuationMapper {
    private var openDoubleQuote = true
    private var openSingleQuote = true

    public init() {}

    public func resetQuotes() {
        openDoubleQuote = true
        openSingleQuote = true
    }

    /// Map ASCII punctuation to Chinese full-width punctuation in Chinese mode.
    /// Keeps `.` as half-width when immediately preceded by an ASCII digit (e.g. `3.14`).
    public func map(_ ch: Character, lastCommittedChar: Character?) -> String? {
        switch ch {
        case ",": return "，"
        case ".":
            if let prev = lastCommittedChar, prev >= "0", prev <= "9" {
                return "."
            }
            return "。"
        case "?": return "？"
        case "!": return "！"
        case ":": return "："
        case ";": return "；"
        case "(": return "（"
        case ")": return "）"
        case "[": return "【"
        case "]": return "】"
        case "<": return "《"
        case ">": return "》"
        case "\\": return "、"
        case "\"":
            let out = openDoubleQuote ? "“" : "”"
            openDoubleQuote.toggle()
            return out
        case "'":
            let out = openSingleQuote ? "‘" : "’"
            openSingleQuote.toggle()
            return out
        default:
            return nil
        }
    }
}
