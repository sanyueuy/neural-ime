import Cocoa
import InputMethodKit
import NeuralIMECore

private final class IMKTextClientAdapter: TextClientProxy {
    private weak var clientObj: AnyObject?

    init(client: Any?) {
        self.clientObj = client as AnyObject?
    }

    private var textInput: IMKTextInput? {
        clientObj as? IMKTextInput
    }

    func insertText(_ text: String, replacementRange: NSRange) {
        textInput?.insertText(text, replacementRange: replacementRange)
    }

    func setMarkedText(_ text: String, selectionRange: NSRange, replacementRange: NSRange) {
        textInput?.setMarkedText(text, selectionRange: selectionRange, replacementRange: replacementRange)
    }

    func selectedRange() -> NSRange {
        textInput?.selectedRange() ?? NSRange(location: NSNotFound, length: 0)
    }

    func attributedSubstring(from range: NSRange) -> String? {
        textInput?.attributedSubstring(from: range)?.string
    }

    func cursorRect() -> NSRect {
        guard let ti = textInput else {
            return NSRect(x: 200, y: 400, width: 1, height: 18)
        }
        var rect = NSRect.zero
        _ = ti.attributes(forCharacterIndex: 0, lineHeightRectangle: &rect)
        if rect.size.height <= 0 && rect.origin == .zero {
            return NSRect(x: 200, y: 400, width: 1, height: 18)
        }
        return rect
    }
}

@MainActor
final class InputSessionCoordinator: NSObject {
    static let shared = InputSessionCoordinator()

    let backend = UnixSocketEngineClient()
    lazy var session = InputSessionState(backend: backend)
    private weak var lastClientObj: AnyObject?

    override init() {
        super.init()
        CandidatePanel.shared.onCandidateClicked = { [weak self] pageIdx in
            guard let self = self else { return }
            let proxy = IMKTextClientAdapter(client: self.lastClientObj)
            if self.session.selectCandidateByMouse(inPageIndex: pageIdx, client: proxy) {
                CandidatePanel.shared.update(snapshot: self.session.currentSnapshot, cursorRect: proxy.cursorRect())
            }
        }
    }

    func processEvent(_ event: NSEvent, client: Any?) -> Bool {
        lastClientObj = client as AnyObject?
        let proxy = IMKTextClientAdapter(client: client)
        if event.type == .keyDown {
            let chars = event.characters ?? ""
            let charsNoMod = event.charactersIgnoringModifiers ?? chars
            let handled = session.handleKeyDown(
                characters: chars,
                charactersIgnoringModifiers: charsNoMod,
                keyCode: event.keyCode,
                modifierFlags: event.modifierFlags,
                client: proxy
            )
            CandidatePanel.shared.update(snapshot: session.currentSnapshot, cursorRect: proxy.cursorRect())
            return handled
        }
        return false
    }

    func activate(client: Any?) {
        _ = client
        CandidatePanel.shared.hide()
    }

    func deactivate(client: Any?) {
        let proxy = IMKTextClientAdapter(client: client)
        if session.isComposing {
            session.resetComposition(client: proxy)
        }
        CandidatePanel.shared.hide()
    }

    func commitComposition(client: Any?) {
        let proxy = IMKTextClientAdapter(client: client)
        if session.isComposing {
            session.commitRawComposition(client: proxy)
        }
        CandidatePanel.shared.hide()
    }

    @objc func toggleFuzzyPinyin(_ sender: Any?) {
        _ = sender
        session.fuzzyPinyin.toggle()
    }

    @objc func toggleLayout(_ sender: Any?) {
        _ = sender
        let cur = UserDefaults.standard.bool(forKey: "verticalCandidates")
        UserDefaults.standard.set(!cur, forKey: "verticalCandidates")
    }

    @objc func togglePreeditHeader(_ sender: Any?) {
        _ = sender
        let cur = UserDefaults.standard.bool(forKey: "showPreeditHeader")
        UserDefaults.standard.set(!cur, forKey: "showPreeditHeader")
    }

    @objc func toggleFollowSystemDark(_ sender: Any?) {
        _ = sender
        let cur = UserDefaults.standard.bool(forKey: "followSystemDark")
        UserDefaults.standard.set(!cur, forKey: "followSystemDark")
    }

    @objc func reloadEngine(_ sender: Any?) {
        _ = sender
        backend.reload()
    }

    @objc func toggleLLMEnabled(_ sender: Any?) {
        _ = sender
        let cur = backend.getLLMStatus()
        _ = backend.setLLMConfig(enabled: !cur.enabled, fix: nil, polish: nil, translate: nil)
    }

    @objc func toggleLLMFix(_ sender: Any?) {
        _ = sender
        let cur = backend.getLLMStatus()
        _ = backend.setLLMConfig(enabled: nil, fix: !cur.fix, polish: nil, translate: nil)
    }

    @objc func toggleLLMPolish(_ sender: Any?) {
        _ = sender
        let cur = backend.getLLMStatus()
        _ = backend.setLLMConfig(enabled: nil, fix: nil, polish: !cur.polish, translate: nil)
    }

    @objc func toggleLLMTranslate(_ sender: Any?) {
        _ = sender
        let cur = backend.getLLMStatus()
        _ = backend.setLLMConfig(enabled: nil, fix: nil, polish: nil, translate: !cur.translate)
    }

    @objc func openLLMUsageReport(_ sender: Any?) {
        _ = sender
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let reportURL = URL(fileURLWithPath: "\(home)/Library/Application Support/NeuralIME/llm_usage_report.txt")
        if !FileManager.default.fileExists(atPath: reportURL.path) {
            try? "Neural IME — 暂无 Gemini 发送记录（默认关闭）。\n".write(to: reportURL, atomically: true, encoding: .utf8)
        }
        NSWorkspace.shared.open(reportURL)
    }

    func buildMenu() -> NSMenu {
        let m = NSMenu(title: "神经拼音")
        let fuzzyItem = NSMenuItem(
            title: "模糊音",
            action: #selector(toggleFuzzyPinyin(_:)),
            keyEquivalent: ""
        )
        fuzzyItem.target = self
        fuzzyItem.state = session.fuzzyPinyin ? .on : .off
        m.addItem(fuzzyItem)

        let isVert = UserDefaults.standard.bool(forKey: "verticalCandidates")
        let layoutItem = NSMenuItem(
            title: isVert ? "候选栏排列: 竖向 (切换横向)" : "候选栏排列: 横向 (切换竖向)",
            action: #selector(toggleLayout(_:)),
            keyEquivalent: ""
        )
        layoutItem.target = self
        m.addItem(layoutItem)

        let showHeader = UserDefaults.standard.bool(forKey: "showPreeditHeader")
        let headerItem = NSMenuItem(
            title: "候选框内显示拼音头",
            action: #selector(togglePreeditHeader(_:)),
            keyEquivalent: ""
        )
        headerItem.target = self
        headerItem.state = showHeader ? .on : .off
        m.addItem(headerItem)

        let followDark = UserDefaults.standard.bool(forKey: "followSystemDark")
        let darkItem = NSMenuItem(
            title: "候选框跟随系统深色",
            action: #selector(toggleFollowSystemDark(_:)),
            keyEquivalent: ""
        )
        darkItem.target = self
        darkItem.state = followDark ? .on : .off
        m.addItem(darkItem)

        m.addItem(NSMenuItem.separator())
        let llmStatus = backend.getLLMStatus()
        let aiMenuItem = NSMenuItem(title: "AI 增强 (gemini-3.8-flash)", action: nil, keyEquivalent: "")
        let aiSub = NSMenu(title: "AI 增强")

        let enItem = NSMenuItem(title: "启用 AI 增强总开关", action: #selector(toggleLLMEnabled(_:)), keyEquivalent: "")
        enItem.target = self
        enItem.state = llmStatus.enabled ? .on : .off
        aiSub.addItem(enItem)

        aiSub.addItem(NSMenuItem.separator())

        let fixItem = NSMenuItem(title: "整句纠错 (Ctrl + ')", action: #selector(toggleLLMFix(_:)), keyEquivalent: "")
        fixItem.target = self
        fixItem.state = llmStatus.fix ? .on : .off
        aiSub.addItem(fixItem)

        let polItem = NSMenuItem(title: "表达润色 (Ctrl + \\)", action: #selector(toggleLLMPolish(_:)), keyEquivalent: "")
        polItem.target = self
        polItem.state = llmStatus.polish ? .on : .off
        aiSub.addItem(polItem)

        let trItem = NSMenuItem(title: "中英互译 (Ctrl + /)", action: #selector(toggleLLMTranslate(_:)), keyEquivalent: "")
        trItem.target = self
        trItem.state = llmStatus.translate ? .on : .off
        aiSub.addItem(trItem)

        aiSub.addItem(NSMenuItem.separator())
        let logItem = NSMenuItem(title: "查看本地发送记录与月度统计...", action: #selector(openLLMUsageReport(_:)), keyEquivalent: "")
        logItem.target = self
        aiSub.addItem(logItem)

        m.setSubmenu(aiSub, for: aiMenuItem)
        m.addItem(aiMenuItem)

        m.addItem(NSMenuItem.separator())
        let reloadItem = NSMenuItem(
            title: "重新加载本地词库",
            action: #selector(reloadEngine(_:)),
            keyEquivalent: ""
        )
        reloadItem.target = self
        m.addItem(reloadItem)
        return m
    }
}

/// Pure pass-through IMKInputController (2026 IMK Guideline #5: holds no state).
@objc(NeuralIMEInputController)
public final class NeuralIMEInputController: IMKInputController {
    override public func recognizedEvents(_ sender: Any!) -> Int {
        _ = sender
        let mask: NSEvent.EventTypeMask = [.keyDown]
        return Int(mask.rawValue)
    }

    override public func handle(_ event: NSEvent!, client sender: Any!) -> Bool {
        guard let ev = event else { return false }
        if Thread.isMainThread {
            return MainActor.assumeIsolated {
                InputSessionCoordinator.shared.processEvent(ev, client: sender)
            }
        }
        return DispatchQueue.main.sync {
            InputSessionCoordinator.shared.processEvent(ev, client: sender)
        }
    }

    override public func activateServer(_ sender: Any!) {
        if Thread.isMainThread {
            MainActor.assumeIsolated { InputSessionCoordinator.shared.activate(client: sender) }
        } else {
            DispatchQueue.main.async { InputSessionCoordinator.shared.activate(client: sender) }
        }
    }

    override public func deactivateServer(_ sender: Any!) {
        if Thread.isMainThread {
            MainActor.assumeIsolated { InputSessionCoordinator.shared.deactivate(client: sender) }
        } else {
            DispatchQueue.main.async { InputSessionCoordinator.shared.deactivate(client: sender) }
        }
    }

    override public func commitComposition(_ sender: Any!) {
        if Thread.isMainThread {
            MainActor.assumeIsolated { InputSessionCoordinator.shared.commitComposition(client: sender) }
        } else {
            DispatchQueue.main.sync { InputSessionCoordinator.shared.commitComposition(client: sender) }
        }
    }

    override public func menu() -> NSMenu! {
        if Thread.isMainThread {
            return MainActor.assumeIsolated { InputSessionCoordinator.shared.buildMenu() }
        }
        return DispatchQueue.main.sync { InputSessionCoordinator.shared.buildMenu() }
    }
}
