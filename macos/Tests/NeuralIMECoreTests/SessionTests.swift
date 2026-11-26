import Cocoa
import NeuralIMECore

final class MockTextClient: TextClientProxy {
    var inserted: [String] = []
    var markedText: String = ""
    var backingText: String = ""

    func insertText(_ text: String, replacementRange: NSRange) {
        if replacementRange.location != NSNotFound,
           let range = Range(replacementRange, in: backingText) {
            backingText.replaceSubrange(range, with: text)
        } else {
            backingText.append(text)
        }
        inserted.append(text)
        markedText = ""
    }

    func setMarkedText(_ text: String, selectionRange: NSRange, replacementRange: NSRange) {
        if replacementRange.location != NSNotFound,
           let range = Range(replacementRange, in: backingText) {
            backingText.replaceSubrange(range, with: text)
        }
        markedText = text
    }

    func selectedRange() -> NSRange {
        NSRange(location: backingText.utf16.count, length: 0)
    }

    func attributedSubstring(from range: NSRange) -> String? {
        guard range.location != NSNotFound,
              let r = Range(range, in: backingText) else {
            return nil
        }
        return String(backingText[r])
    }
}

final class MockBackend: EngineBackend {
    var forgotten: [String] = []
    var committed: [([String], String)] = []

    func ping() -> Bool { true }

    func decode(pinyin: String, context: String, fuzzy: Bool) -> DecodeResponse? {
        if pinyin == "nihao" {
            return DecodeResponse(
                ok: true,
                cleaned: "nihao",
                displayPinyin: "ni'hao",
                candidates: [
                    CandidateItem(text: "你好", consumed: 5, syllables: ["ni", "hao"], isFull: true),
                    CandidateItem(text: "拟好", consumed: 5, syllables: ["ni", "hao"], isFull: true),
                ]
            )
        }
        if pinyin == "liuxingjieou" {
            return DecodeResponse(
                ok: true,
                cleaned: "liuxingjieou",
                displayPinyin: "liu'xing'jie'ou",
                candidates: [
                    CandidateItem(text: "流行解耦", consumed: 12, syllables: ["liu", "xing", "jie", "ou"], isFull: true),
                    CandidateItem(text: "流形", consumed: 7, syllables: ["liu", "xing"], isFull: false),
                ]
            )
        }
        if pinyin == "jieou" {
            return DecodeResponse(
                ok: true,
                cleaned: "jieou",
                displayPinyin: "jie'ou",
                candidates: [
                    CandidateItem(text: "解耦", consumed: 5, syllables: ["jie", "ou"], isFull: true),
                ]
            )
        }
        if pinyin == "nixiangchulaide" {
            return DecodeResponse(
                ok: true,
                cleaned: "nixiangchulaide",
                displayPinyin: "ni'xiang'chu'lai'de",
                candidates: [
                    CandidateItem(text: "逆向出来的", consumed: 15, syllables: ["ni", "xiang", "chu", "lai", "de"], isFull: true),
                ]
            )
        }
        return DecodeResponse(ok: true, cleaned: pinyin, displayPinyin: pinyin, candidates: [])
    }

    func commit(syllables: [String], word: String) {
        committed.append((syllables, word))
    }

    func forget(word: String) {
        forgotten.append(word)
    }

    func reload() {}

    var llmStatus = LLMStatus()
    var enhancedCalls: [(String, String)] = []

    func getLLMStatus() -> LLMStatus {
        return llmStatus
    }

    func setLLMConfig(enabled: Bool?, fix: Bool?, polish: Bool?, translate: Bool?) -> LLMStatus {
        llmStatus = LLMStatus(
            enabled: enabled ?? llmStatus.enabled,
            fix: fix ?? llmStatus.fix,
            polish: polish ?? llmStatus.polish,
            translate: translate ?? llmStatus.translate
        )
        return llmStatus
    }

    func enhanceAsync(mode: String, text: String, completion: @Sendable @escaping (String?) -> Void) {
        enhancedCalls.append((mode, text))
        completion("今天我们去公园散步")
    }
}

func check(_ cond: Bool, _ msg: String) {
    if !cond {
        fputs("TEST FAILED: \(msg)\n", stderr)
        exit(1)
    }
}

@main
struct TestRunner {
    static func main() {
        // 1. Full Pinyin & Space commit
        do {
            let backend = MockBackend()
            let session = InputSessionState(backend: backend)
            let client = MockTextClient()
            for ch in "nihao" {
                check(session.handleKeyDown(characters: String(ch), charactersIgnoringModifiers: String(ch), keyCode: 0, modifierFlags: [], client: client), "nihao key")
            }
            check(session.currentSnapshot.pageCandidates.first?.text == "你好", "top1 你好")
            check(session.handleKeyDown(characters: " ", charactersIgnoringModifiers: " ", keyCode: 49, modifierFlags: [], client: client), "space commit")
            check(client.inserted.last == "你好", "inserted 你好")
            check(backend.committed.last?.1 == "你好", "committed 你好")
        }

        // 2. Segmented selection synthesizes new compound word
        do {
            let backend = MockBackend()
            let session = InputSessionState(backend: backend)
            let client = MockTextClient()
            for ch in "liuxingjieou" {
                _ = session.handleKeyDown(characters: String(ch), charactersIgnoringModifiers: String(ch), keyCode: 0, modifierFlags: [], client: client)
            }
            check(session.handleKeyDown(characters: "2", charactersIgnoringModifiers: "2", keyCode: 19, modifierFlags: [], client: client), "pick prefix 2")
            check(session.lockedPrefixText == "流形", "locked prefix 流形")
            check(session.rawPinyin == "jieou", "remaining pinyin jieou")
            check(session.handleKeyDown(characters: " ", charactersIgnoringModifiers: " ", keyCode: 49, modifierFlags: [], client: client), "commit remainder")
            check(client.inserted.last == "流形解耦", "synthesized 流形解耦")
            check(backend.committed.last?.1 == "流形解耦", "learned 流形解耦")
            check(backend.committed.last?.0 == ["liu", "xing", "jie", "ou"], "syllables match")
        }

        // 3. Ctrl+Backspace forgets highlighted candidate
        do {
            let backend = MockBackend()
            let session = InputSessionState(backend: backend)
            let client = MockTextClient()
            for ch in "nihao" {
                _ = session.handleKeyDown(characters: String(ch), charactersIgnoringModifiers: String(ch), keyCode: 0, modifierFlags: [], client: client)
            }
            check(session.handleKeyDown(characters: "\u{7f}", charactersIgnoringModifiers: "\u{7f}", keyCode: 51, modifierFlags: [.control], client: client), "ctrl+bs")
            check(backend.forgotten == ["你好"], "forgotten 你好")
        }

        // 4. Ctrl+; rescues accidental English typo
        do {
            let backend = MockBackend()
            let session = InputSessionState(backend: backend)
            let client = MockTextClient()
            client.backingText = "刚才打错nixiangchulaide"
            check(session.handleKeyDown(characters: ";", charactersIgnoringModifiers: ";", keyCode: 41, modifierFlags: [.control], client: client), "ctrl+;")
            check(session.currentSnapshot.pageCandidates.first?.text == "逆向出来的", "rescued 逆向出来的")
            check(session.handleKeyDown(characters: " ", charactersIgnoringModifiers: " ", keyCode: 49, modifierFlags: [], client: client), "commit rescued")
            check(client.inserted.last == "逆向出来的", "inserted rescued")
        }

        // 5. Smart decimal & uppercase passthrough (native macOS handles Chinese/English switch)
        do {
            let backend = MockBackend()
            let session = InputSessionState(backend: backend)
            let client = MockTextClient()
            check(!session.handleKeyDown(characters: "A", charactersIgnoringModifiers: "a", keyCode: 0, modifierFlags: [.shift], client: client), "uppercase A passthrough")

            _ = session.handleKeyDown(characters: "3", charactersIgnoringModifiers: "3", keyCode: 20, modifierFlags: [], client: client)
            check(session.handleKeyDown(characters: ".", charactersIgnoringModifiers: ".", keyCode: 47, modifierFlags: [], client: client), "smart decimal")
            check(client.inserted.last == ".", "decimal stays half-width")

            _ = session.handleKeyDown(characters: "n", charactersIgnoringModifiers: "n", keyCode: 0, modifierFlags: [], client: client)
            for ch in "ihao" {
                _ = session.handleKeyDown(characters: String(ch), charactersIgnoringModifiers: String(ch), keyCode: 0, modifierFlags: [], client: client)
            }
            _ = session.handleKeyDown(characters: " ", charactersIgnoringModifiers: " ", keyCode: 49, modifierFlags: [], client: client)
            check(session.handleKeyDown(characters: ".", charactersIgnoringModifiers: ".", keyCode: 47, modifierFlags: [], client: client), "chinese period")
            check(client.inserted.last == "。", "chinese period is 。")
        }

        // 6. LLM default-off passthrough & single-sentence extraction
        do {
            let backend = MockBackend()
            let session = InputSessionState(backend: backend)
            let client = MockTextClient()
            client.backingText = "第一句已结束。今天去公圆散步"
            // Default OFF: Ctrl+' must pass through without calling backend
            check(!session.handleKeyDown(characters: "'", charactersIgnoringModifiers: "'", keyCode: 39, modifierFlags: [.control], client: client), "llm default off passthrough")
            check(backend.enhancedCalls.isEmpty, "no llm call when disabled")

            // Single-sentence extraction ignores previous sentence
            let target = session.extractCurrentSentenceTarget(client: client)
            check(target?.text == "今天去公圆散步", "single sentence extracted")
        }

        print("ALL_6_SWIFT_SESSION_TESTS_PASSED")
    }
}
