import AVFoundation
import Carbon
import Cocoa
import Darwin
import Foundation

struct ASRResultItem: Decodable {
    let engine: String
    let label: String
    let text: String
    let latency_ms: Double
}

struct ASRResponse: Decodable {
    let ok: Bool
    let results: [ASRResultItem]?
}

final class AudioRecorder16k {
    private let engine = AVAudioEngine()
    private var audioFile: AVAudioFile?
    private(set) var currentURL: URL?
    private(set) var isRecording = false

    func start() -> Bool {
        guard !isRecording else { return false }
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("neural_voice_\(UUID().uuidString).wav")
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: 16000.0,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 16,
            AVLinearPCMIsFloatKey: false,
            AVLinearPCMIsBigEndianKey: false,
        ]
        guard let targetFmt = AVAudioFormat(settings: settings) else { return false }
        do {
            let file = try AVAudioFile(
                forWriting: tmp,
                settings: targetFmt.settings,
                commonFormat: .pcmFormatInt16,
                interleaved: true
            )
            try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: tmp.path)
            let input = engine.inputNode
            let hwFmt = input.outputFormat(forBus: 0)
            guard let converter = AVAudioConverter(from: hwFmt, to: targetFmt) else { return false }

            input.removeTap(onBus: 0)
            input.installTap(onBus: 0, bufferSize: 2048, format: hwFmt) { buf, _ in
                let ratio = targetFmt.sampleRate / hwFmt.sampleRate
                let cap = AVAudioFrameCount(Double(buf.frameLength) * ratio + 32)
                guard let outBuf = AVAudioPCMBuffer(pcmFormat: targetFmt, frameCapacity: cap) else { return }
                var err: NSError?
                var consumed = false
                converter.convert(to: outBuf, error: &err) { _, outStatus in
                    if consumed {
                        outStatus.pointee = .noDataNow
                        return nil
                    }
                    consumed = true
                    outStatus.pointee = .haveData
                    return buf
                }
                if err == nil && outBuf.frameLength > 0 {
                    try? file.write(from: outBuf)
                }
            }
            engine.prepare()
            try engine.start()
            self.audioFile = file
            self.currentURL = tmp
            self.isRecording = true
            return true
        } catch {
            return false
        }
    }

    func stop() -> URL? {
        guard isRecording else { return nil }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        audioFile = nil
        isRecording = false
        return currentURL
    }
}

func queryASRSocket(wavPath: String, engines: [String] = ["wtlocal_mlx", "sensevoice_onnx"]) -> [ASRResultItem] {
    let home = FileManager.default.homeDirectoryForCurrentUser.path
    let sockPath = "\(home)/Library/Application Support/NeuralIME/asr.sock"
    let obj: [String: Any] = ["op": "transcribe_wav", "wav_path": wavPath, "engines": engines]
    guard let json = try? JSONSerialization.data(withJSONObject: obj) else { return [] }
    var payload = json
    payload.append(0x0A)

    let sock = Darwin.socket(AF_UNIX, SOCK_STREAM, 0)
    guard sock >= 0 else { return [] }
    defer { Darwin.close(sock) }

    var tv = timeval(tv_sec: 10, tv_usec: 0)
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))

    var addr = sockaddr_un()
    addr.sun_family = sa_family_t(AF_UNIX)
    let utf8 = sockPath.utf8CString
    let maxLen = MemoryLayout.size(ofValue: addr.sun_path)
    guard utf8.count <= maxLen else { return [] }
    withUnsafeMutablePointer(to: &addr.sun_path) { ptr in
        ptr.withMemoryRebound(to: CChar.self, capacity: maxLen) { dst in
            for i in 0..<utf8.count { dst[i] = utf8[i] }
        }
    }
    let rc = withUnsafePointer(to: &addr) { ptr in
        ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.connect(sock, $0, socklen_t(MemoryLayout<sockaddr_un>.size)) }
    }
    guard rc == 0 else { return [] }

    _ = payload.withUnsafeBytes { Darwin.send(sock, $0.baseAddress!, $0.count, 0) }
    var buf = Data()
    var chunk = [UInt8](repeating: 0, count: 4096)
    while true {
        if let nl = buf.firstIndex(of: 0x0A) {
            let resp = try? JSONDecoder().decode(ASRResponse.self, from: Data(buf.prefix(upTo: nl)))
            return resp?.results ?? []
        }
        let n = Darwin.recv(sock, &chunk, chunk.count, 0)
        if n <= 0 { break }
        buf.append(contentsOf: chunk[0..<n])
    }
    return []
}

@MainActor
final class VoiceCompanionApp: NSObject, NSApplicationDelegate {
    private var statusItem: NSStatusItem!
    private let recorder = AudioRecorder16k()
    private let panel: NSPanel
    private let label: NSTextField
    private var optionDownAt: Date?

    override init() {
        let p = NSPanel(
            contentRect: NSRect(x: 0, y: 0, width: 320, height: 48),
            styleMask: [.borderless, .nonactivatingPanel],
            backing: .buffered,
            defer: false
        )
        p.level = .floating
        p.isOpaque = false
        p.backgroundColor = .clear
        p.hasShadow = true
        p.appearance = NSAppearance(named: .aqua)

        let card = NSView()
        card.wantsLayer = true
        card.layer?.cornerRadius = 9.0
        card.layer?.backgroundColor = NSColor(srgbRed: 1.0, green: 1.0, blue: 1.0, alpha: 0.985).cgColor
        card.layer?.borderWidth = 0.75
        card.layer?.borderColor = NSColor(srgbRed: 0.835, green: 0.859, blue: 0.816, alpha: 0.95).cgColor

        let lbl = NSTextField(labelWithString: "按住右 Option 说话…")
        lbl.font = NSFont(name: "PingFangSC-Regular", size: 13.0) ?? NSFont.systemFont(ofSize: 13.0)
        lbl.textColor = NSColor(srgbRed: 0.184, green: 0.212, blue: 0.161, alpha: 1.0)
        lbl.translatesAutoresizingMaskIntoConstraints = false
        card.addSubview(lbl)
        NSLayoutConstraint.activate([
            lbl.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 12),
            lbl.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -12),
            lbl.topAnchor.constraint(equalTo: card.topAnchor, constant: 8),
            lbl.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -8),
        ])
        p.contentView = card
        self.panel = p
        self.label = lbl
        super.init()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        statusItem.button?.title = "🎙"
        let menu = NSMenu()
        menu.addItem(NSMenuItem(title: "开始 / 停止录音", action: #selector(toggleRecord), keyEquivalent: ""))
        menu.addItem(NSMenuItem.separator())
        menu.addItem(NSMenuItem(title: "退出 NeuralVoice", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q"))
        statusItem.menu = menu

        NSEvent.addGlobalMonitorForEvents(matching: .flagsChanged) { [weak self] ev in
            guard ev.keyCode == 61 else { return } // Right Option
            Task { @MainActor [weak self] in
                self?.handleRightOption(flags: ev.modifierFlags)
            }
        }
    }

    private func handleRightOption(flags: NSEvent.ModifierFlags) {
        if flags.contains(.option) {
            if !recorder.isRecording {
                optionDownAt = Date()
                startRecordingHUD()
            }
        } else if recorder.isRecording {
            stopAndTranscribe()
        }
    }

    @objc private func toggleRecord() {
        if recorder.isRecording {
            stopAndTranscribe()
        } else {
            startRecordingHUD()
        }
    }

    private func startRecordingHUD() {
        guard recorder.start() else { return }
        showHUD("正在聆听（离线本地 ASR）…")
    }

    private func stopAndTranscribe() {
        guard let url = recorder.stop() else { return }
        showHUD("本地识别中…")
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let results = queryASRSocket(wavPath: url.path)
            try? FileManager.default.removeItem(at: url)
            DispatchQueue.main.async {
                guard let self = self else { return }
                if let best = results.first, !best.text.isEmpty {
                    let pb = NSPasteboard.general
                    pb.clearContents()
                    pb.setString(best.text, forType: .string)
                    let lines = results.map { "\($0.label) (\(Int($0.latency_ms))ms): \($0.text)" }.joined(separator: "\n")
                    self.showHUD("已复制上屏候选:\n" + lines)
                    DispatchQueue.main.asyncAfter(deadline: .now() + 2.5) { [weak self] in
                        self?.panel.orderOut(nil)
                    }
                } else {
                    self.showHUD("未识别到语音")
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { [weak self] in
                        self?.panel.orderOut(nil)
                    }
                }
            }
        }
    }

    private func showHUD(_ msg: String) {
        label.stringValue = msg
        panel.contentView?.layoutSubtreeIfNeeded()
        if let fit = panel.contentView?.fittingSize, let screen = NSScreen.main {
            let w = max(220, ceil(fit.width))
            let h = max(36, ceil(fit.height))
            let x = screen.visibleFrame.midX - w / 2
            let y = screen.visibleFrame.minY + 120
            panel.setFrame(NSRect(x: x, y: y, width: w, height: h), display: true)
        }
        panel.orderFrontRegardless()
    }
}

MainActor.assumeIsolated {
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    let delegate = VoiceCompanionApp()
    app.delegate = delegate
    app.run()
}
