import Cocoa
import Foundation

public protocol TextClientProxy: AnyObject {
    func insertText(_ text: String, replacementRange: NSRange)
    func setMarkedText(_ text: String, selectionRange: NSRange, replacementRange: NSRange)
    func selectedRange() -> NSRange
    func attributedSubstring(from range: NSRange) -> String?
}

public struct PanelSnapshot: Equatable {
    public let visible: Bool
    public let preeditText: String
    public let lockedPrefix: String
    public let rawDisplayPinyin: String
    public let fuzzyEnabled: Bool
    public let pageCandidates: [CandidateItem]
    public let highlightedIndex: Int
    public let pageIndex: Int
    public let totalPages: Int

    public init(
        visible: Bool,
        preeditText: String,
        lockedPrefix: String = "",
        rawDisplayPinyin: String = "",
        fuzzyEnabled: Bool = false,
        pageCandidates: [CandidateItem],
        highlightedIndex: Int,
        pageIndex: Int,
        totalPages: Int
    ) {
        self.visible = visible
        self.preeditText = preeditText
        self.lockedPrefix = lockedPrefix
        self.rawDisplayPinyin = rawDisplayPinyin
        self.fuzzyEnabled = fuzzyEnabled
        self.pageCandidates = pageCandidates
        self.highlightedIndex = highlightedIndex
        self.pageIndex = pageIndex
        self.totalPages = totalPages
    }
}

public final class InputSessionState {
    public static let pageSize = 5
    private static let maxContextChars = 48

    public let backend: EngineBackend
    public var fuzzyPinyin: Bool = false

    public private(set) var rawPinyin: String = ""
    public private(set) var cleanedPinyin: String = ""
    public private(set) var displayPinyin: String = ""
    public private(set) var lockedPrefixText: String = ""
    public private(set) var lockedPrefixSyllables: [String] = []
    public private(set) var lockedPrefixRawSegments: [String] = []
    public private(set) var committedContext: String = ""
    public private(set) var lastCommittedChar: Character? = nil

    public private(set) var candidates: [CandidateItem] = []
    public private(set) var pageIndex: Int = 0
    public private(set) var highlightedInPage: Int = 0

    private let punctuation = PunctuationMapper()

    public init(backend: EngineBackend) {
        self.backend = backend
    }

    public var isComposing: Bool {
        !rawPinyin.isEmpty || !lockedPrefixText.isEmpty
    }

    public var currentSnapshot: PanelSnapshot {
        let total = candidates.count
        let totalPages = max(1, (total + Self.pageSize - 1) / Self.pageSize)
        let start = pageIndex * Self.pageSize
        let end = min(total, start + Self.pageSize)
        let slice = start < end ? Array(candidates[start..<end]) : []
        let rawDisp = displayPinyin.isEmpty ? rawPinyin : displayPinyin
        let preedit = lockedPrefixText + rawDisp
        return PanelSnapshot(
            visible: isComposing && !slice.isEmpty,
            preeditText: preedit,
            lockedPrefix: lockedPrefixText,
            rawDisplayPinyin: rawDisp,
            fuzzyEnabled: fuzzyPinyin,
            pageCandidates: slice,
            highlightedIndex: highlightedInPage,
            pageIndex: pageIndex,
            totalPages: totalPages
        )
    }

    public func resetComposition(client: TextClientProxy?) {
        rawPinyin = ""
        cleanedPinyin = ""
        displayPinyin = ""
        lockedPrefixText = ""
        lockedPrefixSyllables = []
        lockedPrefixRawSegments = []
        candidates = []
        pageIndex = 0
        highlightedInPage = 0
        client?.setMarkedText(
            "",
            selectionRange: NSRange(location: 0, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: 0)
        )
    }

    public func commitRawComposition(client: TextClientProxy?) {
        guard isComposing else { return }
        let rawText = lockedPrefixText + rawPinyin
        if !rawText.isEmpty {
            client?.insertText(rawText, replacementRange: NSRange(location: NSNotFound, length: 0))
            appendCommittedContext(rawText)
        }
        resetCompositionStateOnly()
    }

    private func resetCompositionStateOnly() {
        rawPinyin = ""
        cleanedPinyin = ""
        displayPinyin = ""
        lockedPrefixText = ""
        lockedPrefixSyllables = []
        lockedPrefixRawSegments = []
        candidates = []
        pageIndex = 0
        highlightedInPage = 0
    }

    private func appendCommittedContext(_ text: String) {
        lastCommittedChar = text.last
        committedContext.append(text)
        if committedContext.count > Self.maxContextChars {
            committedContext = String(committedContext.suffix(Self.maxContextChars))
        }
    }

    public func handleKeyDown(
        characters: String,
        charactersIgnoringModifiers: String,
        keyCode: UInt16,
        modifierFlags: NSEvent.ModifierFlags,
        client: TextClientProxy
    ) -> Bool {
        // Never intercept Command or Option shortcuts
        if modifierFlags.contains(.command) || modifierFlags.contains(.option) {
            return false
        }

        // Ctrl + ; : Accidental English-typo rescue ("nixiangchulaide" -> Chinese candidates)
        if modifierFlags.contains(.control), charactersIgnoringModifiers == ";" {
            return handleEnglishTypoRescue(client: client)
        }

        // Ctrl + ' / \ / / : On-demand gemini-3.8-flash fix / polish / translate (default OFF)
        if modifierFlags.contains(.control), !isComposing {
            if charactersIgnoringModifiers == "'" {
                return triggerLLMEnhance(mode: "fix", client: client)
            }
            if charactersIgnoringModifiers == "\\" {
                return triggerLLMEnhance(mode: "polish", client: client)
            }
            if charactersIgnoringModifiers == "/" {
                return triggerLLMEnhance(mode: "translate", client: client)
            }
        }

        // Ctrl + Backspace : Forget currently highlighted candidate
        if modifierFlags.contains(.control), keyCode == 51, isComposing {
            if let cand = currentHighlightedCandidate() {
                backend.forget(word: cand.text)
                refreshDecode(client: client)
                return true
            }
            return false
        }

        if modifierFlags.contains(.control) {
            return false
        }

        // Composing key handling
        if isComposing {
            switch keyCode {
            case 49: // Space
                return selectCandidate(inPageIndex: highlightedInPage, client: client)
            case 36, 76: // Return / Enter -> commit raw ASCII
                commitRawComposition(client: client)
                return true
            case 53: // Escape -> cancel
                resetComposition(client: client)
                return true
            case 51: // Backspace
                return handleBackspace(client: client)
            case 125, 121: // Down / PageDown
                nextPage()
                return true
            case 126, 116: // Up / PageUp
                prevPage()
                return true
            case 124: // Right
                moveHighlight(delta: 1)
                return true
            case 123: // Left
                moveHighlight(delta: -1)
                return true
            default:
                break
            }

            if characters == "=" || characters == "." && !candidates.isEmpty && candidates.count > Self.pageSize {
                nextPage()
                return true
            }
            if characters == "-" {
                prevPage()
                return true
            }
            if let d = Int(characters), d >= 1 && d <= Self.pageSize {
                return selectCandidate(inPageIndex: d - 1, client: client)
            }
        }

        // Lowercase a-z or apostrophe while composing
        if let ch = characters.first, ch >= "a", ch <= "z" {
            rawPinyin.append(ch)
            refreshDecode(client: client)
            return true
        }
        if characters == "'", isComposing {
            if rawPinyin.last != "'" {
                rawPinyin.append("'")
                refreshDecode(client: client)
            }
            return true
        }

        // If composing and user typed something else (e.g. punctuation or digit)
        if isComposing {
            _ = selectCandidate(inPageIndex: highlightedInPage, client: client)
        }

        // Chinese punctuation mapping when buffer is empty
        if let ch = characters.first, let mapped = punctuation.map(ch, lastCommittedChar: lastCommittedChar) {
            client.insertText(mapped, replacementRange: NSRange(location: NSNotFound, length: 0))
            appendCommittedContext(mapped)
            return true
        }

        if let ch = characters.first {
            lastCommittedChar = ch
        }
        return false
    }

    private func handleBackspace(client: TextClientProxy) -> Bool {
        if !rawPinyin.isEmpty {
            rawPinyin.removeLast()
            if rawPinyin.isEmpty && lockedPrefixText.isEmpty {
                resetComposition(client: client)
            } else {
                refreshDecode(client: client)
            }
            return true
        }
        if !lockedPrefixText.isEmpty {
            lockedPrefixText.removeLast()
            if !lockedPrefixRawSegments.isEmpty {
                rawPinyin = lockedPrefixRawSegments.removeLast()
            }
            if !lockedPrefixSyllables.isEmpty {
                lockedPrefixSyllables.removeLast()
            }
            if rawPinyin.isEmpty && lockedPrefixText.isEmpty {
                resetComposition(client: client)
            } else {
                refreshDecode(client: client)
            }
            return true
        }
        return false
    }

    private func handleEnglishTypoRescue(client: TextClientProxy) -> Bool {
        guard !isComposing else { return false }
        let sel = client.selectedRange()
        guard sel.location != NSNotFound, sel.location >= 2 else { return false }
        let lookback = min(40, sel.location)
        let queryRange = NSRange(location: sel.location - lookback, length: lookback)
        guard let before = client.attributedSubstring(from: queryRange), !before.isEmpty else {
            return false
        }

        // Extract trailing [a-zA-Z']{2,40}
        var asciiChars: [Character] = []
        for ch in before.reversed() {
            if ("a" <= ch && ch <= "z") || ("A" <= ch && ch <= "Z") || ch == "'" {
                asciiChars.append(ch)
            } else {
                break
            }
        }
        guard asciiChars.count >= 2 else { return false }
        let run = String(asciiChars.reversed()).lowercased()
        let replaceRange = NSRange(location: sel.location - run.count, length: run.count)

        rawPinyin = run
        let resp = backend.decode(pinyin: rawPinyin, context: committedContext, fuzzy: fuzzyPinyin)
        if let r = resp, r.ok {
            cleanedPinyin = r.cleaned
            displayPinyin = r.displayPinyin
            candidates = r.candidates
        } else {
            cleanedPinyin = rawPinyin
            displayPinyin = rawPinyin
            candidates = []
        }
        pageIndex = 0
        highlightedInPage = 0
        let preedit = displayPinyin.isEmpty ? rawPinyin : displayPinyin
        client.setMarkedText(
            preedit,
            selectionRange: NSRange(location: preedit.utf16.count, length: 0),
            replacementRange: replaceRange
        )
        return true
    }

    public func extractCurrentSentenceTarget(client: TextClientProxy) -> (text: String, replaceRange: NSRange)? {
        let sel = client.selectedRange()
        guard sel.location != NSNotFound else { return nil }
        if sel.length > 0 && sel.length <= 200 {
            if let s = client.attributedSubstring(from: sel)?.trimmingCharacters(in: .whitespacesAndNewlines),
               !s.isEmpty {
                return (s, sel)
            }
            return nil
        }
        guard sel.location >= 2 else { return nil }
        let lookback = min(80, sel.location)
        let queryRange = NSRange(location: sel.location - lookback, length: lookback)
        guard let before = client.attributedSubstring(from: queryRange), !before.isEmpty else {
            return nil
        }

        let delimiters: Set<Character> = ["。", "！", "？", "!", "?", "\n"]
        let chars = Array(before)
        var endIdx = chars.count
        if endIdx > 0 && delimiters.contains(chars[endIdx - 1]) {
            endIdx -= 1
        }
        var startIdx = endIdx
        while startIdx > 0 && !delimiters.contains(chars[startIdx - 1]) {
            startIdx -= 1
        }
        let slice = String(chars[startIdx..<endIdx]).trimmingCharacters(in: .whitespaces)
        guard slice.count >= 2 else { return nil }
        let replaceLen = endIdx - startIdx
        let replaceLoc = sel.location - (chars.count - startIdx)
        return (slice, NSRange(location: replaceLoc, length: replaceLen))
    }

    private func triggerLLMEnhance(mode: String, client: TextClientProxy) -> Bool {
        let st = backend.getLLMStatus()
        guard st.isTaskEnabled(mode) else {
            return false
        }
        guard let target = extractCurrentSentenceTarget(client: client) else {
            return false
        }
        nonisolated(unsafe) let targetClient = client
        let range = target.replaceRange
        backend.enhanceAsync(mode: mode, text: target.text) { [weak self] enhanced in
            guard let self = self, !self.isComposing, let newText = enhanced, !newText.isEmpty else {
                return
            }
            targetClient.insertText(newText, replacementRange: range)
            self.appendCommittedContext(newText)
        }
        return true
    }

    private func refreshDecode(client: TextClientProxy) {
        if rawPinyin.isEmpty {
            cleanedPinyin = ""
            displayPinyin = ""
            candidates = []
            pageIndex = 0
            highlightedInPage = 0
            let preedit = lockedPrefixText
            client.setMarkedText(
                preedit,
                selectionRange: NSRange(location: preedit.utf16.count, length: 0),
                replacementRange: NSRange(location: NSNotFound, length: 0)
            )
            return
        }

        let ctx = committedContext + lockedPrefixText
        if let resp = backend.decode(pinyin: rawPinyin, context: ctx, fuzzy: fuzzyPinyin), resp.ok {
            cleanedPinyin = resp.cleaned
            displayPinyin = resp.displayPinyin
            candidates = resp.candidates
        } else {
            cleanedPinyin = rawPinyin
            displayPinyin = rawPinyin
            candidates = []
        }
        pageIndex = 0
        highlightedInPage = 0

        let preedit = lockedPrefixText + (displayPinyin.isEmpty ? rawPinyin : displayPinyin)
        client.setMarkedText(
            preedit,
            selectionRange: NSRange(location: preedit.utf16.count, length: 0),
            replacementRange: NSRange(location: NSNotFound, length: 0)
        )
    }

    public func currentHighlightedCandidate() -> CandidateItem? {
        let idx = pageIndex * Self.pageSize + highlightedInPage
        guard idx >= 0 && idx < candidates.count else { return nil }
        return candidates[idx]
    }

    @discardableResult
    public func selectCandidateByMouse(inPageIndex: Int, client: TextClientProxy) -> Bool {
        return selectCandidate(inPageIndex: inPageIndex, client: client)
    }

    @discardableResult
    public func selectCandidate(inPageIndex: Int, client: TextClientProxy) -> Bool {
        let globalIdx = pageIndex * Self.pageSize + inPageIndex
        guard globalIdx >= 0 && globalIdx < candidates.count else {
            if isComposing {
                commitRawComposition(client: client)
                return true
            }
            return false
        }
        let cand = candidates[globalIdx]
        let remainingCleanCount = cleanedPinyin.count

        if cand.isFull || cand.consumed >= remainingCleanCount {
            let finalWord = lockedPrefixText + cand.text
            let finalSyllables = lockedPrefixSyllables + cand.syllables
            client.insertText(finalWord, replacementRange: NSRange(location: NSNotFound, length: 0))
            appendCommittedContext(finalWord)
            resetCompositionStateOnly()
            backend.commit(syllables: finalSyllables, word: finalWord)
            return true
        } else {
            // Partial prefix selection -> lock prefix and re-decode remainder
            let consumedSegment = consumeLeadingLetters(count: cand.consumed)
            lockedPrefixText += cand.text
            lockedPrefixSyllables.append(contentsOf: cand.syllables)
            lockedPrefixRawSegments.append(consumedSegment)
            refreshDecode(client: client)
            return true
        }
    }

    private func consumeLeadingLetters(count: Int) -> String {
        var consumedLetters = 0
        var idx = rawPinyin.startIndex
        while idx < rawPinyin.endIndex && consumedLetters < count {
            let ch = rawPinyin[idx]
            if ch != "'" {
                consumedLetters += 1
            }
            idx = rawPinyin.index(after: idx)
        }
        while idx < rawPinyin.endIndex && rawPinyin[idx] == "'" {
            idx = rawPinyin.index(after: idx)
        }
        let taken = String(rawPinyin[..<idx])
        rawPinyin = String(rawPinyin[idx...])
        return taken
    }

    public func nextPage() {
        let totalPages = max(1, (candidates.count + Self.pageSize - 1) / Self.pageSize)
        if pageIndex + 1 < totalPages {
            pageIndex += 1
            highlightedInPage = 0
        }
    }

    public func prevPage() {
        if pageIndex > 0 {
            pageIndex -= 1
            highlightedInPage = 0
        }
    }

    public func moveHighlight(delta: Int) {
        let start = pageIndex * Self.pageSize
        let countInPage = min(Self.pageSize, max(0, candidates.count - start))
        guard countInPage > 0 else { return }
        let next = highlightedInPage + delta
        if next >= countInPage {
            if pageIndex + 1 < max(1, (candidates.count + Self.pageSize - 1) / Self.pageSize) {
                pageIndex += 1
                highlightedInPage = 0
            }
        } else if next < 0 {
            if pageIndex > 0 {
                pageIndex -= 1
                highlightedInPage = Self.pageSize - 1
            }
        } else {
            highlightedInPage = next
        }
    }
}
