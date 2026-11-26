# 神经拼音（Neural IME）

<p align="center">
  <img src="docs/assets/app_icon.png" width="112" alt="神经拼音 App 图标" />
</p>

专为 **Apple Silicon（`arm64`）** 打造的**隐私优先、100% 离线可用** macOS 原生中文全拼输入法。

彻底抛弃传统 N-gram 统计语言模型：拼音-汉字约束仅通过零拷贝 `mmap` 二进制表（`NIMELEX2`）读取，候选重排与整句解码全部在 **Apple GPU 神经网络加速器（MLX）** 上完成，底层采用基于 `Qwen/Qwen3.5-4B` 蒸馏量化的 25M 8-bit Transformer 模型。

<p align="center">
  <img src="docs/assets/preview_light.png" width="420" alt="浅色编辑器候选框预览" />
  &nbsp;&nbsp;
  <img src="docs/assets/preview_dark.png" width="420" alt="深色编辑器候选框预览" />
</p>

---

## 核心特性

- **纯神经网络解码（Apple Silicon MLX）**：批量 KV-Cache GPU 束搜索（Beam Search），结合 1 字节词频分档先验（`NIMELEX2`）、古僻异读过滤与音节碎切惩罚，兼顾整句准确率与候选纯净度。
- **100% 离线与零遥测**：守护进程仅监听本地 `AF_UNIX` 套接字（`~/Library/Application Support/NeuralIME/engine.sock`，权限 `0600`）。经 `lsof -nP` 实测 `0` 个 IPv4/IPv6/TCP/UDP 网络套接字，无任何云端同步与按键日志。
- **零额外系统权限**：标准 macOS `InputMethodKit` 应用包（`~/Library/Input Methods/NeuralIME.app`），不申请辅助功能、麦克风或蓝牙权限。
- **本地实时越用越懂你 & 一键踢词**：
  - 本地 `data/user/user_lexicon.json` 支持 `O(1)` 增量在线学习与 90 天时间衰减。
  - **分段选词自动组新词**：例如先选 `流形` 再选 `解耦`，上屏后自动合成并记住新词 `流形解耦`。
  - **一键忘词**：高亮任意不想要的候选词按下 `Ctrl + Backspace`，立即在本地屏蔽。
- **遵循 macOS 原生中英切换**：原生支持 `CapsLock` / `Ctrl + Space` / `Globe` 切换（`TICapsLockLanguageSwitchCapable = true`），并附带 `Ctrl + ;` 英文误打一键救回中文（如 `nixiangchulaide` → `逆向出来的`）。
- **纯白 + iPhone 17 鼠尾草绿极简 UI**：紧凑单行悬浮候选条，采用纯白 `#FFFFFF` 底板与低饱和鼠尾草绿（`#A9B689` / `#DCE3CE`）高亮胶囊，搭配细体 `PingFangSC-Light` / `Regular` 排版。

---

## 快速开始（Apple Silicon macOS）

### 环境要求
- Apple Silicon Mac（`arm64`）
- Xcode Command Line Tools（`xcode-select --install`，Swift 6+）
- Python 3.12+（或 `uv`）

### 一键安装

```bash
git clone https://github.com/sanyueuy/neural-ime.git
cd neural-ime
bash scripts/quickstart.sh
```

`quickstart.sh` 会自动完成以下步骤：
1. 创建 `.venv` 并安装 `mlx`、`safetensors`、`numpy`、`ime-utils`。
2. 拉取开源 `rime-ice` 词典（`8105.dict.yaml` + `base.dict.yaml`）并在本地编译生成 `data/lexicon/lexicon.bin`。
3. 以 `arm64` 原生编译 `NeuralIME.app`，完成签名并安装至 `~/Library/Input Methods/NeuralIME.app`，启动后台 LaunchAgent 守护进程（`io.github.neuralime.daemon`），并向 macOS 注册「**神经拼音**」。

安装完成后，前往 **系统设置 → 键盘 → 输入法 → 编辑 → `+` → 简体中文 → 神经拼音** 添加即可使用。

---

## 系统架构

```text
macOS 应用 ──(IMKTextInput)──▶ NeuralIME.app (原生 arm64 Swift, ~/Library/Input Methods/)
                                 │  单共享 NSPanel 悬浮候选框
                                 │  零辅助功能 / 麦克风 / 蓝牙权限
                                 ▼
                         AF_UNIX 本地套接字 (0600，0 个 IP 套接字)
                         ~/Library/Application Support/NeuralIME/engine.sock
                                 │
                                 ▼
                         LaunchAgent 守护进程 (src/daemon/server.py)
                                 ├─ ConstraintTrie (data/lexicon/lexicon.bin, 零拷贝 mmap NIMELEX2)
                                 ├─ UserLexicon (data/user/user_lexicon.json, O(1) + 90 天衰减)
                                 └─ MLXCharLM (Apple Silicon GPU, 8x448 8-bit 量化模型)
```

---

## 快捷键说明

| 功能 | 快捷键 | 行为说明 |
| :--- | :--- | :--- |
| **选词上屏** | `Space` 或 `1`–`5` | 上屏当前高亮或对应编号的候选；若仅选择前缀，会锁定前缀并继续解码剩余拼音，完成后自动合成新词 |
| **遗忘/屏蔽候选词** | `Ctrl + Backspace` | 立即从本地删除并屏蔽当前高亮的候选词 |
| **英文误打救回** | `Ctrl + ;` | 将光标前未切换输入法误打的拼音（如 `nixiangchulaide`）直接转为中文候选 |
| **AI 整句纠错** | `Ctrl + '` | （默认关闭）调用 `gemini-3.8-flash` 仅修正当前光标前这一句的同音错别字 |
| **AI 表达润色** | `Ctrl + \` | （默认关闭）润色当前句或选中文本 |
| **AI 中英互译** | `Ctrl + /` | （默认关闭）对当前句或选中文本做中英互译 |
| **中英切换** | 系统原生（`CapsLock` / `Ctrl + Space` / `Globe`） | 使用 macOS 原生输入法切换（`TICapsLockLanguageSwitchCapable`） |
| **原始字母上屏** | `Return` / `Enter` | 直接将输入缓冲区中的原始英文字符上屏 |
| **翻页 / 移动高亮** | `-` / `=` 或方向键 | 翻页查看候选词或移动高亮选项 |
| **取消输入** | `Escape` | 清空输入缓冲并隐藏候选框 |

---

## 细胞词库与个人词典 CLI

支持随时在本地导入 `.scel` / `.bdict` / `.qcel` / `.qpyd` / `.uwl` 细胞词库，或一键回滚至上一个 `lexicon.bin` 快照：

```bash
.venv/bin/python scripts/lexicon_cli.py build --cells path/to/domain.scel
.venv/bin/python scripts/lexicon_cli.py rollback
```

导出、导入或手动屏蔽个人词库词条：

```bash
.venv/bin/python scripts/user_dict_cli.py export my_backup.tsv
.venv/bin/python scripts/user_dict_cli.py import my_backup.tsv
.venv/bin/python scripts/user_dict_cli.py forget "不想要的词"
```

---

## 按需云端 AI 增强（`gemini-3.8-flash`，默认关闭）

- **默认完全关闭**：`config/settings.json` 中 `llm.enabled` 与分场景开关（`fix` / `polish` / `translate`）默认均为 `false`，不做后台云端联想，日常打字零外发请求。
- **凭据与白名单**：API Key 或 Vertex AI 项目 ID 仅保存在 macOS **Keychain**（`io.github.neuralime.gemini`），仅允许访问白名单域名 `aiplatform.googleapis.com` 与 `generativelanguage.googleapis.com`。
- **本地透明审计**：每次外发请求的原文、Token 与耗时均保存在本机 `~/Library/Application Support/NeuralIME/llm_usage_report.txt`（`0600`），可在输入法菜单「AI 增强 → 查看本地发送记录与月度统计...」中随时查看。

```bash
.venv/bin/python scripts/llm_cli.py set-key "<YOUR_GEMINI_API_KEY>"
.venv/bin/python scripts/llm_cli.py status
.venv/bin/python scripts/llm_cli.py stats
```

---

## 可选独立本地语音伴侣（`NeuralVoice`，100% 离线）

语音识别拆分为独立可选进程（`scripts/start_voice_companion.sh`，按住右 `Option ⌥` 说话），`NeuralIME.app` 本身不申请麦克风权限、空闲零内存占用。双离线引擎均通过 `sandbox-exec (deny network*)` 断网实测：

| 离线引擎 | 推理后端 | 平均耗时 | 实时率 (RTF) | 字错率 (CER) | 说明 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`sensevoice_onnx` (默认)** | `sherpa-onnx` Int8 | `44.38 ms` | `0.0121` | **`7.32%`** | 识别准确度更高，断网可用 |
| `wtlocal_mlx` | M5 MLX GPU (FP16) | **`16.21 ms`** | **`0.0044`** | `29.27%` | 移植自 `J3n5en/voicekey` `wtlocal`（Apache-2.0），模型按需下载至本机自用，绝不随仓分发 |

```bash
.venv/bin/python scripts/asr_cli.py setup --sensevoice
bash scripts/start_voice_companion.sh
```

---

## 本地验证与实机基准

```bash
cd macos && swift run NeuralIMETestRunner && cd ..
.venv/bin/python scripts/verify_p0_privacy.py
.venv/bin/python scripts/verify_p2.py
.venv/bin/python scripts/verify_p3.py
```

Apple Silicon M5（`arm64`）实机测量结果：
- **守护进程内存占用（`phys_footprint`）**：约 `73–103 MB`
- **外网连接审计**：`0` 个 IP 套接字（通过 `sandbox-exec (deny network*)` 断网沙箱校验）
- **IPC + GPU 端到端解码延迟**：单音节 `~8.5 ms`、2 音节 `~23 ms`、12 音节整句 `~35 ms`

---

## 开源协议与致谢

- 本项目源码采用 [MIT License](LICENSE) 开源。
- 随仓分发的量化运行时模型（`models/neural_lm_distilled_mlx_q8.safetensors`）基于 `msime/pinyin-ime-reranker-25M`（`Apache-2.0`）与 `Qwen/Qwen3.5-4B`（`Apache-2.0`）蒸馏量化。
- 词典编译工具链使用 `ime-utils`（`MIT`），并通过 `scripts/quickstart.sh` 在用户本地拉取 `iDvel/rime-ice`（`GPL-3.0`）词典进行编译。
- 离线语音层参考并移植了 `J3n5en/voicekey`（`crates/wtlocal`，`Apache-2.0`）与 `k2-fsa/sherpa-onnx`（`Apache-2.0`）；厂商离线模型包仅按需下载至用户本机个人研究使用，不随仓库打包分发。
