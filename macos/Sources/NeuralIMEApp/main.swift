import Cocoa
import InputMethodKit

let connectionName = "io.github.neuralime.inputmethod.NeuralIME_Connection"
let bundleID = Bundle.main.bundleIdentifier ?? "io.github.neuralime.inputmethod.NeuralIME"

// Keep strong reference to IMKServer for application lifetime
let server = IMKServer(name: connectionName, bundleIdentifier: bundleID)
_ = server

let app = NSApplication.shared
app.setActivationPolicy(.accessory)
app.run()
