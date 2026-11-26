# VoiceBase

![VoiceBase：声音与身份](docs/images/voicebase-cover.png)

**让语音 Agent 知道谁在说话、是否应该回应，以及何时可以关联个人上下文。**

VoiceBase 是一个本地优先的声音身份与对话判断 SDK。它将声纹识别、中文转写、说话人分段和话轮判断整合成统一事件，可接入不同的回复模型。项目包含 Python SDK、浏览器演示、Pipecat 示例和实验性的 ChatGPT 本地插件。

> **项目状态：研究原型。** 本地模型推理和接口已验证；真实多人、跨日准确率和实时延迟尚未完成系统评测。请勿将声纹结果用于支付、门锁或账户认证。

## 能做什么

- **认识说话人**：主动登记声音，区分已确认、候选和未知身份；支持人工纠正和删除。
- **理解对话**：识别中文语音，跟踪换人、标记重叠，判断是否面向 Agent 和话轮是否结束。
- **关联个人上下文**：对已授权且满足条件的发言提供个人偏好；身份变更或删除后重新校验。
- **接入 Agent**：通过事件订阅、Python SDK 和 Pipecat 示例消费结果，回复模型可替换。
- **本地体验**：网页展示登记、实时发言、判断结果和可选的本地模型回复。

```text
麦克风 / 音频流
       ↓
VAD · 声纹 · 中文 ASR · 说话人分段 · 话轮与对话判断
       ↓
发言事件：身份状态 / 文字 / 对话对象 / 重叠 / 话轮状态
       ↓
上下文门控 → 你的 Agent / Pipecat / 实验性 ChatGPT 插件
```

## 快速开始

目前主要在 **Apple Silicon Mac、Python 3.11、32 GB 内存**上验证。首次启动需要网络下载模型；权重不包含在仓库内，具体来源和许可见[模型清单](docs/MODELS.md)。其他设备和系统尚未完整验证。

```bash
git clone https://github.com/basionwang-bot/voicebase.git
cd voicebase
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[models,dev]'
.venv/bin/voicebase models download
.venv/bin/voicebase doctor --load
.venv/bin/voicebase serve --port 8785
```

打开 [本地研究台](http://127.0.0.1:8785/)，登记本人的声音，确认参与者同意后开始倾听。建议先用安静环境和单人长句验证，再尝试多人、短句和重叠发言。`doctor --load` 失败时请先检查模型下载与错误信息；服务不会用模拟结果冒充真实识别。

停止服务可在启动服务的终端按 `Ctrl+C`。声音档案默认存放于项目的 `private/` 目录；实时会话音频默认不保存，原始录音不自动用于训练或克隆。

## Python SDK

```python
from voicebase import SessionConfig, VoiceSDK

sdk = VoiceSDK(model_dir="models", profile_db="private/profiles.sqlite3")
sdk.load_models()
unsubscribe = sdk.subscribe(lambda event: print(event.model_dump()))

session_id = sdk.start_session(SessionConfig(application_id="my-agent"))
# sdk.push_audio(session_id, pcm)  # 16 kHz、单声道 float32，数值范围 -1～1
sdk.finish_session(session_id)
unsubscribe()
sdk.close()
```

`enroll()` 创建声音档案，`correct()` 纠正发言身份，`delete_speaker()` 删除档案。使用 `sdk.resolve_context(event)` 读取当前事件允许关联的偏好；它会重新检查身份、授权和事件修订。具体示例见 [独立 Agent](examples/independent_agent.py)、[Pipecat](examples/pipecat_agent.py) 和[架构说明](docs/ARCHITECTURE.md)。

## ChatGPT 插件试验

本项目提供只读的本地 MCP 工具，供支持本地插件的桌面客户端试验。**这不是已发布到 ChatGPT 插件目录的产品，也不能保证语音通话自动逐句调用。** 浏览器和 ChatGPT 分别采音，使用时需要核对返回文字与时间。

在完成上面的模型安装后：

```bash
.venv/bin/python -m pip install -e '.[chatgpt]'
codex plugin marketplace add .
codex plugin add voicebase@voicebase-local
scripts/start_chatgpt_plugin.command
```

在研究台主动勾选分享后，插件才可读取当前会话的文字和身份状态；声音向量和个人偏好不通过该插件导出。具体步骤、限制和验证方法见 [ChatGPT 插件说明](docs/CHATGPT_PLUGIN.md)。

## 评测与限制

```bash
.venv/bin/pytest -q
.venv/bin/ruff check src tests scripts examples
```

项目包含模型和接口的合成音频测试，不能代表真人准确率。目标是使用明确同意的参与者，在不同日期录制登记、开发与盲测数据，分别报告已登记用户准确率与覆盖率、未知用户误认率、对话判断和端到端延迟；详见[评测方案](evaluation/README.md)。

当前仍需重点验证短句、连续换人、多人重叠、远距离和背景电视等情况。身份相似度不是经过校准的概率；判断不确定时应保持未知。插件的两路音频无法保证逐句同步，工具读取结果也不能自动隔离 ChatGPT 账号已有的记忆。

## 模型、许可与隐私

代码采用 [MIT 许可证](LICENSE)。项目依赖的代码、模型权重和原生运行时有各自的许可证；本仓库不重新分发模型权重，使用前请查阅[模型清单](docs/MODELS.md)和[第三方说明](docs/THIRD_PARTY_NOTICES.md)。部分权重的使用和商业分发条款仍需逐项核实。

登记声音、留存评测录音和用于训练或克隆应分别取得同意。开启 ChatGPT 插件分享后，所选会话的转写与身份结果可能进入 ChatGPT；结束分享只能阻止后续读取，不能撤回已进入会话的信息。

## 参与贡献

欢迎提交问题和改进建议。涉及识别质量时，请说明设备、环境、发言长度及复现步骤，避免上传未获授权的录音或声音档案。功能开发请同时说明验证方式和已知限制。
