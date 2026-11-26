#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="$HOME/Library/Input Methods/NeuralIME.app"
PLIST_PATH="$HOME/Library/LaunchAgents/io.github.neuralime.daemon.plist"
LOG_DIR="$HOME/Library/Application Support/NeuralIME"

echo "[1/5] Building NeuralIME (release arm64)..."
cd "$ROOT/macos"
swift build -c release --arch arm64
BIN_DIR=$(swift build -c release --arch arm64 --show-bin-path)
BIN_PATH="$BIN_DIR/NeuralIME"

echo "[2/5] Assembling $APP_DIR..."
pkill -x NeuralIME 2>/dev/null || true
rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" \
         "$APP_DIR/Contents/Resources/zh-Hans.lproj" \
         "$APP_DIR/Contents/Resources/en.lproj"

cp "$BIN_PATH" "$APP_DIR/Contents/MacOS/NeuralIME"
cp "$ROOT/macos/Resources/Info.plist" "$APP_DIR/Contents/Info.plist"
cp "$ROOT/macos/Resources/zh-Hans.lproj/InfoPlist.strings" "$APP_DIR/Contents/Resources/InfoPlist.strings"
cp "$ROOT/macos/Resources/zh-Hans.lproj/InfoPlist.strings" "$APP_DIR/Contents/Resources/zh-Hans.lproj/"
cp "$ROOT/macos/Resources/en.lproj/InfoPlist.strings" "$APP_DIR/Contents/Resources/en.lproj/"
swift "$ROOT/scripts/generate_menu_icon.swift" "$APP_DIR/Contents/Resources/MenuIconTemplate.pdf"
cp "$APP_DIR/Contents/Resources/MenuIconTemplate.pdf" "$APP_DIR/Contents/Resources/MenuIcon.pdf"
swift "$ROOT/scripts/generate_app_icon.swift" "$APP_DIR/Contents/Resources/AppIcon.icns"

echo "[3/5] Ad-hoc signing NeuralIME.app..."
codesign --force --deep --sign - "$APP_DIR"
codesign --verify --verbose "$APP_DIR"
touch "$APP_DIR"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP_DIR"

echo "[4/5] Checking LaunchAgent daemon..."
mkdir -p "$HOME/Library/LaunchAgents" "$LOG_DIR"
chmod 700 "$LOG_DIR"

if ! "$ROOT/.venv/bin/python" -c "import socket,json; s=socket.socket(socket.AF_UNIX); s.settimeout(1.0); s.connect('$LOG_DIR/engine.sock'); s.sendall(b'{\"op\":\"ping\"}\n'); assert json.loads(s.makefile().readline()).get('ok')" 2>/dev/null; then

cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>io.github.neuralime.daemon</string>
    <key>ProgramArguments</key>
    <array>
        <string>$ROOT/.venv/bin/python</string>
        <string>$ROOT/src/daemon/server.py</string>
    </array>
    <key>WorkingDirectory</key>
    <string>$ROOT</string>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>$LOG_DIR/daemon.out.log</string>
    <key>StandardErrorPath</key>
    <string>$LOG_DIR/daemon.err.log</string>
</dict>
</plist>
EOF

launchctl bootout "gui/$(id -u)/io.github.neuralime.daemon" 2>/dev/null || true
sleep 1
launchctl bootstrap "gui/$(id -u)" "$PLIST_PATH" || launchctl kickstart -k "gui/$(id -u)/io.github.neuralime.daemon"
else
    echo "Daemon already healthy on engine.sock; keeping warm M5 GPU process."
fi

echo "[5/5] Registering NeuralIME input source in macOS..."
CACHE_ROOT="$(getconf DARWIN_USER_CACHE_DIR 2>/dev/null || true)"
if [ -n "$CACHE_ROOT" ] && [ -d "$CACHE_ROOT" ]; then
    rm -f "$CACHE_ROOT"/com.apple.Keyboard-Settings.extension/com.apple.IntlDataCache* 2>/dev/null || true
    find "$CACHE_ROOT" -maxdepth 2 -name "com.apple.IntlDataCache*" -delete 2>/dev/null || true
fi
swift "$ROOT/scripts/register_input_source.swift"
killall KeyboardSettings TextInputMenuAgent TextInputSwitcher 2>/dev/null || true
echo "INSTALL_P2_DONE"
