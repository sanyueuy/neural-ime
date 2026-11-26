import Carbon
import Foundation

let appURL = URL(fileURLWithPath: NSHomeDirectory() + "/Library/Input Methods/NeuralIME.app") as CFURL
let targetIDs: Set<String> = [
    "io.github.neuralime.inputmethod.NeuralIME",
    "io.github.neuralime.inputmethod.NeuralIME.pinyin",
]

var wasSelected = false
if let curSrc = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue(),
   let curIdPtr = TISGetInputSourceProperty(curSrc, kTISPropertyInputSourceID) {
    let curId = Unmanaged<CFString>.fromOpaque(curIdPtr).takeUnretainedValue() as String
    wasSelected = (curId == "io.github.neuralime.inputmethod.NeuralIME.pinyin")
}

// Temporarily disable existing entries so macOS flushes cached icon/bundle metadata on re-register
let preList = TISCreateInputSourceList(nil, true)?.takeRetainedValue() as? [TISInputSource] ?? []
for src in preList {
    guard let idPtr = TISGetInputSourceProperty(src, kTISPropertyInputSourceID) else { continue }
    let id = Unmanaged<CFString>.fromOpaque(idPtr).takeUnretainedValue() as String
    if targetIDs.contains(id) {
        _ = TISDisableInputSource(src)
    }
}

let regStatus = TISRegisterInputSource(appURL)
print("TISRegisterInputSource:", regStatus)

let all = TISCreateInputSourceList(nil, true)?.takeRetainedValue() as? [TISInputSource] ?? []
var foundCount = 0
var modeEnabled = false

for src in all {
    guard let idPtr = TISGetInputSourceProperty(src, kTISPropertyInputSourceID) else { continue }
    let id = Unmanaged<CFString>.fromOpaque(idPtr).takeUnretainedValue() as String
    guard targetIDs.contains(id) else { continue }
    foundCount += 1

    let enStatus = TISEnableInputSource(src)
    let name: String
    if let np = TISGetInputSourceProperty(src, kTISPropertyLocalizedName) {
        name = Unmanaged<CFString>.fromOpaque(np).takeUnretainedValue() as String
    } else {
        name = "nil"
    }
    var enabledVal = false
    if let ep = TISGetInputSourceProperty(src, kTISPropertyInputSourceIsEnabled) {
        enabledVal = CFBooleanGetValue(Unmanaged<CFBoolean>.fromOpaque(ep).takeUnretainedValue())
    }
    let iconURL = TISGetInputSourceProperty(src, kTISPropertyIconImageURL).map {
        Unmanaged<CFURL>.fromOpaque($0).takeUnretainedValue() as URL
    }
    print("ID:", id, "| Name:", name, "| enableStatus:", enStatus, "| Enabled:", enabledVal, "| iconURL:", iconURL?.path ?? "nil")
    if id == "io.github.neuralime.inputmethod.NeuralIME.pinyin" {
        modeEnabled = enabledVal
        if wasSelected {
            _ = TISSelectInputSource(src)
        }
    }
}

if foundCount < 2 || !modeEnabled {
    print("kTISPropertyInputSourceIsEnabled: false")
    exit(1)
}
print("kTISPropertyInputSourceIsEnabled: true")
