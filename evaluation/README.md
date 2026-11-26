# 真实多人评测

首轮目标为 4 位登记用户、6 位未登记用户，至少 500 条真实盲测发言。使用匿名参与者编号，不把姓名、联系方式或声音文件写入仓库。登记、开发、盲测分别采集；盲测在登记日期之后独立录制，不能复用相同录音。

覆盖八种场景：轮流讲话、突然换人、插话、多人重叠、短句、远距离、背景电视、对象切换。每条发言由人独立标注真实说话人、是否面向 Agent、有效语音时长与重叠情况，不使用模型输出反过来标注真值。

## 明确同意后采集

先取得参与者对评测录音与留存的同意，再执行命令。首次麦克风调用还需要操作者自行授予 macOS 麦克风权限。

```bash
.venv/bin/voicebase collect --microphone --seconds 10 --participant P01 --source real --split development --scenario 轮流讲话 --voiced-seconds 7.5 --address-truth yes --registered --speaker-truth REGISTERED_ID --consent
```

也可使用本人明确同意留存的已有录音，替换 `--microphone` 为 `--input recording.wav`。盲测使用 `--split blind --registration-date YYYY-MM-DD`。未知用户不传 `--registered` 和 `--speaker-truth`。重叠真值添加 `--overlap`。所有人必须允许参与本次采集；背景电视素材的来源也应记录。

每条声音及其 SHA256、来源、分组、日期、真值和同意范围保存到 `private/evaluation`。录音权限为 600，目录为 700。评测留存不授权训练或克隆；这两项默认始终为 false。

`--source synthetic` 与 `--source fixture` 用于合成和协议回归资料，绝不能标成 `real`。本工具记录操作者的采集声明；它不能自动证明真人确实同意，需另外保留可审核的同意记录。

## 推理与报告

```bash
.venv/bin/voicebase evaluate-run private/evaluation/dataset.jsonl
```

该命令在本地对开发／盲测录音执行实际推理，校验文件摘要，不偷偷把登记录音再次登记进模型。报告按真实盲测计算指标，合成、协议、登记和开发资料不进入真人验收计数。

文件推理不提供实时延迟验收。实时采集应记录：1.5 秒有效语音已经抵达 SDK 的时间、身份结果时间、实际话轮结束时间、判断结果时间，使用同一单调时钟。转成 `EvaluationRow` JSONL 后运行：

```bash
.venv/bin/voicebase evaluate private/evaluation/live-predictions.jsonl --output artifacts/live-acceptance.json
```

只有 `timing_mode=live` 的真实盲测记录能进入 P95。未提供的耗时保留为空。SDK 事件中的组件计算时间可用于定位瓶颈，不能直接替代端到端实时延迟。

## 验收定义

- 确认准确率：已登记、非重叠、有效语音 ≥1.5 秒的确认结果中，身份正确的比例，目标 ≥95%。
- 确认覆盖率：上述全部发言中得到确认身份的比例，目标 ≥85%；全部返回未知不能通过。
- 未知用户误认率：未登记真人被确认成某位登记用户的比例，必须单独报告。
- 明确面向 Agent 的检出率 ≥85%；旁聊误回应率 ≤5%；含糊发言返回不确定的比例单独报告。
- 身份附加延迟 P95 ≤500 ms；话轮结束至对话判断 P95 ≤1000 ms。
- 样本总数、人数、场景覆盖和核心指标均达到要求，才显示 `passed`。

`EvaluationRow.overlap` 是人工真值，不是模型预测。模型在干净语音上误报重叠，应作为未确认影响覆盖率，不能用它缩小测试集。首次报告尚无真人数据，必须是 `not_accepted`。
