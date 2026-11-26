# Neural IME («神经拼音»)

<p align="center">
  <img src="docs/assets/app_icon.png" width="112" alt="Neural IME App Icon" />
</p>

A **privacy-first, 100% offline-capable** macOS Chinese Pinyin input method engineered for **Apple Silicon (`arm64`)**.

Zero N-gram statistical language models: Pinyin-to-Hanzi constraints are read via zero-copy `mmap` binary tables (`NIMELEX2`), while candidate scoring and whole-sentence decoding run on **Apple GPU Neural Accelerators via MLX** using an 8-bit quantized 25M-parameter Transformer distilled from `Qwen/Qwen3.5-4B`.

<p align="center">
  <img src="docs/assets/preview_light.png" width="420" alt="Light Editor Preview" />
  &nbsp;&nbsp;
  <img src="docs/assets/preview_dark.png" width="420" alt="Dark Editor Preview" />
</p>

---

## Highlights

- **Pure-Neural M5 / Apple Silicon Decoding (`MLX`)**: Batched KV-cached GPU beam search with 1-byte dictionary tier priors (`NIMELEX2`), archaic reading filtering, and over-split syllable penalties.
- **100% Offline & Zero Telemetry**: Listens strictly on a local `AF_UNIX` socket (`~/Library/Application Support/NeuralIME/engine.sock`, mode `0600`). Verified `0` IPv4/IPv6/TCP/UDP sockets (`lsof -nP`), zero cloud sync, and zero keystroke logging.
- **Zero Extra macOS Permissions**: Standard `InputMethodKit` bundle (`~/Library/Input Methods/NeuralIME.app`) — no Accessibility, Microphone, or Bluetooth permissions requested.
- **Online Personal Learning & One-Key Forget**:
  - `O(1)` incremental local learning in `data/user/user_lexicon.json` with 90-day time decay.
  - Segmented prefix selection (e.g. pick `流形` then `解耦`) automatically synthesizes and learns new compound words (`流形解耦`).
  - `Ctrl + Backspace` immediately suppresses an unwanted candidate locally.
- **Native macOS Chinese/English Switching**: Supports `CapsLock`, `Ctrl + Space`, and `Globe` natively (`TICapsLockLanguageSwitchCapable = true`), plus `Ctrl + ;` English-typo rescue (`nixiangchulaide` → `逆向出来的`).
- **Pure White + iPhone 17 Sage UI**: Compact single-row candidate ribbon styled in `#FFFFFF` and desaturated Sage (`#A9B689` / `#DCE3CE`) with `PingFangSC-Light` / `Regular` typography.

---

## Quick Start (Apple Silicon macOS)

### Prerequisites
- macOS on Apple Silicon (`arm64`)
- Xcode Command Line Tools (`xcode-select --install`, Swift 6+)
- Python 3.12+ (or `uv`)

### One-Command Install

```bash
git clone https://github.com/sanyueuy/neural-ime.git
cd neural-ime
bash scripts/quickstart.sh
```

`quickstart.sh` will:
1. Create `.venv` and install `mlx`, `safetensors`, `numpy`, and `ime-utils`.
2. Download open-source `rime-ice` dictionaries (`8105.dict.yaml` + `base.dict.yaml`) and compile `data/lexicon/lexicon.bin` locally.
3. Build `NeuralIME.app` (`arm64`), sign & install it to `~/Library/Input Methods/NeuralIME.app`, start the local LaunchAgent daemon (`io.github.neuralime.daemon`), and register **神经拼音** in macOS.

Then enable it in **System Settings → Keyboard → Input Sources → Edit → `+` → Chinese, Simplified → 神经拼音**.

---

## Architecture

```text
macOS Apps ──(IMKTextInput)──▶ NeuralIME.app (Native arm64 Swift, ~/Library/Input Methods/)
                                 │  Single shared NSPanel candidate window
                                 │  No Microphone / Bluetooth / Accessibility permissions
                                 ▼
                         AF_UNIX Socket (0600, ZERO IP sockets)
                         ~/Library/Application Support/NeuralIME/engine.sock
                                 │
                                 ▼
                         LaunchAgent Daemon (src/daemon/server.py)
                                 ├─ ConstraintTrie (data/lexicon/lexicon.bin, zero-copy mmap NIMELEX2)
                                 ├─ UserLexicon (data/user/user_lexicon.json, O(1) + 90d decay)
                                 └─ MLXCharLM (Apple Silicon GPU, 8x448 8-bit quantized)
```

---

## Hotkeys («神经拼音»)

| Action | Shortcut / Key | Behavior |
| :--- | :--- | :--- |
| **Select & Commit** | `Space` or `1`–`5` | Commits highlighted/numbered candidate; partial prefix selection locks prefix and continues decoding remainder, auto-synthesizing new compound words on completion |
| **Forget Highlighted Word** | `Ctrl + Backspace` | Immediately deletes and suppresses the highlighted candidate locally |
| **English-Typo Rescue** | `Ctrl + ;` | Converts accidental unswitched English keystrokes before cursor (e.g. `nixiangchulaide`) back into Chinese candidates |
| **Chinese / English Toggle** | macOS Native (`CapsLock` / `Ctrl + Space` / `Globe`) | Uses native macOS input-source switching (`TICapsLockLanguageSwitchCapable`) |
| **Commit Raw ASCII** | `Return` / `Enter` | Commits raw typed letters directly without conversion |
| **Page / Navigate** | `-` / `=` or Arrow keys | Pages through candidates or moves highlight |
| **Cancel Composition** | `Escape` | Clears preedit and hides candidate panel |

---

## Cell Lexicons & Personal Dictionary CLI

You can import `.scel` / `.bdict` / `.qcel` / `.qpyd` / `.uwl` cell lexicons locally or roll back to a previous `lexicon.bin` snapshot at any time:

```bash
.venv/bin/python scripts/lexicon_cli.py build --cells path/to/domain.scel
.venv/bin/python scripts/lexicon_cli.py rollback
```

Export, import, or forget personal entries locally:

```bash
.venv/bin/python scripts/user_dict_cli.py export my_backup.tsv
.venv/bin/python scripts/user_dict_cli.py import my_backup.tsv
.venv/bin/python scripts/user_dict_cli.py forget "不想要的词"
```

---

## Verification & Benchmarks

Run the Swift session test suite, privacy sandbox check, and end-to-end daemon audit:

```bash
cd macos && swift run NeuralIMETestRunner && cd ..
.venv/bin/python scripts/verify_p0_privacy.py
.venv/bin/python scripts/verify_p2.py
```

Measured on Apple Silicon M5 (`arm64`):
- **Daemon Memory (`phys_footprint`)**: `~80 MB` idle
- **Outbound Network Sockets**: `0` (`sandbox-exec (deny network*)` verified)
- **IPC + GPU Decode Latency**: `~8–9 ms` (1-syllable), `~11–20 ms` (2-syllable), `~37 ms` (12-syllable whole sentence)

---

## License & Acknowledgements

- Project source code is licensed under the [MIT License](LICENSE).
- Distilled runtime weights (`models/neural_lm_distilled_mlx_q8.safetensors`) are derived from `msime/pinyin-ime-reranker-25M` (`Apache-2.0`) and `Qwen/Qwen3.5-4B` (`Apache-2.0`).
- Dictionary compilation uses `ime-utils` (`MIT`) and downloads `iDvel/rime-ice` (`GPL-3.0`) locally via `scripts/quickstart.sh`.
