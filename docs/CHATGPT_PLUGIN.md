# VoiceBase × 桌面 ChatGPT：只读插件试验

目标是让 ChatGPT 在语音过程中读取本地识别的说话人。第一步验证称呼切换，不导出个人偏好，也不把声纹用作账号或操作鉴权。

## 已实现的接入

- `plugins/voicebase/plugin.json` 和 `mcp.json` 定义本地插件，连接 `http://127.0.0.1:8785/mcp/`。
- `.agents/plugins/marketplace.json` 注册当前项目的本地来源；`.codex/config.toml` 在此项目启用插件。
- `voicebase_status` 查看模型和已分享的会话；`get_current_speaker` 查看最新观察；`get_voice_turn` 重读指定发言的修订结果。
- 工具是只读的。网页未开启分享、会话已停止、其他应用的会话、多会话未指定编号时不返回人物。
- 只有新鲜、已完成、无重叠且通过身份阈值的发言才返回人物称呼。默认新鲜期 15 秒；纠正身份不会重置发言时间。
- 新发言正在开始、尚未形成识别事件时，不沿用上一位人物。已进入 ChatGPT 会话的文字无法由本地撤销分享自动清除。

## 安装和启动

在项目根目录运行：

```bash
.venv/bin/python -m pip install -e '.[chatgpt]'
codex plugin marketplace add .
codex plugin add voicebase@voicebase-local --json
codex plugin list --marketplace voicebase-local --json
scripts/start_chatgpt_plugin.command
```

服务使用 8785，避免与本机其他应用使用的 8765 冲突。原有本机声音档案保留在 `private/profiles.sqlite3`；试验不会自动更新档案。

本地来源适用于支持本地插件的桌面客户端及当前项目的 Codex 对话。它不是上传到 ChatGPT 公共插件目录的插件，也没有完成普通 Chat 模式的兼容验证。官方说明可查阅 [插件打包与本地安装](https://developers.openai.com/plugins/build/plugins)。

插件安装后重新打开当前项目的对话；若工具未出现，保存工作后重启桌面 ChatGPT，再打开此项目。启动脚本可在重启后重新运行。不要把模型加载成功或 CLI 显示 installed 当作官方语音已经完成接入。

## 真人通话试验

1. 打开 `http://127.0.0.1:8785/`，检查本地声音链路和插件入口均已就绪。
2. 首轮戴耳机，减少 ChatGPT 播音被另一路麦克风再次采入。两位测试者分别主动登记并同意本次分析；已有档案可以复用。
3. 勾选“参与者知道并同意本次实时分析”和“向 ChatGPT 插件分享本次发言的文字与身份”，点击“开始倾听”。保留本地回复关闭，避免同时产生两套回复。
4. 在当前项目的桌面 ChatGPT 对话中启用语音，先说：

   > 请使用 VoiceBase 的 get_current_speaker 工具判断刚才是谁说话。先核对它返回的发言文字和时间，再用对应称呼回答；未知、重叠或结果过期时先询问，不要猜。

5. 两人轮流说“请用我的称呼回答：你听到我了吗”，每句先保留至少 1.5 秒有效语音，句后停顿，让研究台出现完整发言，再观察 ChatGPT 是否调用工具及是否称呼正确。
6. 在研究台纠正一条身份，让 ChatGPT 用 `get_voice_turn` 重读同一发言。结束会话后，再查询应返回 `no_shared_session`。

## 必须分别记录的结果

| 检查 | 通过证据 |
|---|---|
| 本地安装 | CLI 显示 installed 与 enabled；已安装 MCP 配置地址正确 |
| MCP 连接 | SDK 客户端真实完成 initialize、tools/list、tools/call |
| 文本工具调用 | ChatGPT 自己调用工具，而不是仅复述网页显示的名字 |
| 语音工具可用 | 官方桌面语音过程中出现实际工具调用及其返回 |
| 发言同步 | 两人交替后，返回文字与正在回答的那句话相符 |
| 不确定性 | 未知、候选、重叠、短句、过期时保留询问或等待 |
| 分享撤销 | 会话停止后工具不能继续返回人物；身份纠正使用最新修订 |

目前已通过本地安装、MCP 连接及合成音频管线；官方语音调用、真人换人体验、跨日声纹准确率没有通过证据。`scripts/chatgpt_plugin_smoke.py` 使用临时声音库和明确标注的系统合成声音，证据在 `artifacts/chatgpt-plugin-smoke.json`；不改动用户档案。

## 同步与权限边界

浏览器与 ChatGPT 分别采音，VoiceBase 的发言编号不是 ChatGPT 原生语音的发言编号。工具查询不是逐句音频回调，也不会阻止 ChatGPT 自行开始回应。`session_started_at` 是服务创建会话的时间，`start_s/end_s` 是独立音频流中的位置，`updated_at` 是观察更新的时间；浏览器授权等待、处理延迟会让它们不能直接等同于 ChatGPT 的语音时间线。

因此必须结合转写、时间和轮流试验核对。若语音不调用插件或频繁取到上一句，记录失败并继续改接入层，不能把名字猜对一次当作自动同步已实现。身份识别也不会自动隔离 ChatGPT 账号已有记忆。

当前本地插件只返回文字与身份观察。以后需要把该服务接入其他 ChatGPT 表面时，可另外验证 [Secure MCP Tunnel](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels)，它需要对应账户的隧道权限和配置；本次没有创建隧道或公共端点。

## 关闭试验

结束网页会话会立即停止插件读取。停止本地服务后工具连接会失败。若不再需要插件，可使用：

```bash
codex plugin remove voicebase@voicebase-local
```

同时将 `.codex/config.toml` 中该插件的 `enabled` 改为 `false`，避免后续项目加载时再次启用。声音档案不随插件卸载删除。
