# 模型与来源

| 组件 | 当前文件／模型 | 来源 | 权重许可说明 |
|---|---|---|---|
| 声纹 | WeSpeaker 中文 CN-Celeb ResNet34 ONNX | sherpa-onnx 官方发布的 speaker-recongition-models | 工具源码 Apache-2.0；发布权重前核对原模型卡和转换来源 |
| 中文转写 | Streaming Zipformer CTC multi-zh-hans int8，2023-12-13 | sherpa-onnx 官方 asr-models 发布 | 按所选权重的上游条款审核，不从工具许可证推导权重许可 |
| VAD | Silero VAD v5 ONNX | sherpa-onnx 官方发布 | 保留 Silero 的来源与许可说明 |
| 话轮 | pipecat-ai/smart-turn-v3，v3.2 CPU | Hugging Face 官方模型仓库 | BSD-2-Clause |
| 对话判断 | mlx-community/Qwen3-0.6B-4bit | 固定 Hugging Face revision | 模型卡 Apache-2.0；判定提示词也带版本号 |
| 人物分段 | NVIDIA Nemotron-3-Diarization Q8 GGUF | NVIDIA 官方模型仓库 | OpenMDW-1.1，按具体权重条款保留声明 |
| 原生运行时 | NeMo-Speech.cpp v0.2.0 macOS arm64 Metal | NVIDIA 官方发布，校验发布方 SHA256 | NVIDIA 代码 Apache-2.0；第三方组件分别保留条款 |
| 第二回复后端 | mlx-community/Qwen2.5-0.5B-Instruct-4bit | 固定 Hugging Face revision；可选 | 模型卡 Apache-2.0 |

下载源限定于仓库中的模型目录配置，不执行远程安装脚本。原生压缩包校验公开 SHA256，并拒绝越界路径；Hugging Face 权重固定 revision，仅获取本地运行需要的数据文件，不下载和执行远程 Python 代码。

实际文件摘要见本机 `models/receipts.json`。首次获取其他模型的摘要用于记录来源和完整性；不能将本地自算摘要误称为发布方签名。当前版本不重新分发权重，也未完成全部权重的公开商业分发审核。
