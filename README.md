🧠 边缘智能问答系统：本地大模型 RAG + LoRA 微调 + ESP32 调用平台

基于 通义千问 Qwen1.5-0.5B-Chat 开源大模型，实现一个轻量化的本地边缘智能问答系统。项目整合了 LoRA 轻量化微调、RAG 私有知识库检索，并通过 FastAPI 后端服务 与 内网穿透 技术，支持 ESP32 开发板进行远程调用，构建了一个可实际部署的本地边缘智能终端。

项目说明：本项目是一名双非大一学生的练习作品，制作过程中借助了 AI 工具的辅助。由于水平有限，项目仍存在诸多不足，欢迎大家交流指正，感谢每一位愿意花时间看的人喵~！
✨ 项目特性

- 🦙 轻量化大模型：采用仅 5 亿参数的 
"Qwen1.5-0.5B-Chat" 模型，在消费级显卡上即可流畅运行。
- 📚 私有知识库增强 (RAG)：集成 
"BGE-small-zh-v1.5" 向量模型与 
"Chroma" 向量数据库，通过检索增强生成技术，让模型回答基于您的特定领域知识。
- 🎯 高效参数微调 (LoRA)：使用 PEFT 库的 LoRA 方法对基座模型进行轻量化微调，以极低的训练成本适配下游任务。
- 🌐 边缘设备联动：提供完整的 Arduino 代码，使 ESP32 开发板能够通过 WiFi 访问本地部署的模型 API，实现“云端大脑，边缘执行”。
- 🚀 开箱即用：提供从环境搭建、知识库构建、模型微调到服务部署的全流程脚本。

🏗️ 软件架构

组件 技术选型 说明
大模型框架 PyTorch + Transformers 模型加载与推理基础
基座模型 "Qwen1.5-0.5B-Chat" (https://www.modelscope.cn/models/qwen/Qwen1.5-0.5B-Chat/summary) 通义千问轻量级对话模型
微调方式 LoRA (PEFT) 低秩适配，高效微调
向量模型 "BGE-small-zh-v1.5" (https://www.modelscope.cn/models/AI-ModelScope/bge-small-zh-v1.5/summary) 中文文本嵌入模型，用于 RAG
向量检索 LangChain + Chroma 构建与查询向量知识库
后端服务 FastAPI 提供模型推理 HTTP API
硬件通信 HTTP + 串口 ESP32 通过 WiFi 调用 API，结果通过串口输出
部署 本地 + 内网穿透 服务运行于本地，可通过内网穿透实现公网访问

📁 项目结构

本地大模型RAG检索+LoRA微调ESP32调用平台/
├── 硬件/                    # ESP32 硬件端代码
│   └── arduino硬件代码/     # 用于上传至 ESP32 的 Arduino 项目
├── api.py                   # 启动 FastAPI 后端服务与模型推理
├── build_knowledge.py       # 构建 RAG 向量知识库
├── lora.py                  # LoRA 模型微调脚本
├── lora_query_engine.py     # 仅加载 LoRA 微调后的模型进行推理
├── rag_lora_query_engine.py # 加载 RAG + LoRA 进行联合检索与回答
├── test_query.py            # 测试模型推理与 RAG 流程
├── requirements.txt         # Python 环境依赖列表
└── README.md               # 本说明文档

🚀 快速开始

1. 环境准备

- Python: 推荐使用 3.10 或更高版本。
- 创建并激活虚拟环境（可选但推荐）:
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows
- 安装依赖:
pip install -r requirements.txt
如果下载速度慢可用镜像源
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
若用50系显卡运行程序
请额外下载pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
镜像：pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 -f https://mirrors.aliyun.com/pytorch-wheels/cu128/

2. 模型准备

模型文件较大，未上传至仓库，请按以下步骤自行下载并放置于项目根目录。

1. 下载基座模型 (
"Qwen1.5-0.5B-Chat")
   - 从 ModelScope 下载: "Qwen1.5-0.5B-Chat" (https://www.modelscope.cn/models/qwen/Qwen1.5-0.5B-Chat/summary)
   - 将下载的模型文件解压，并放置于 
"./Qwen1_5-0_5B-Chat/" 目录下。
2. 下载向量模型 (
"BGE-small-zh-v1.5")
   - 从 ModelScope 下载: "BGE-small-zh-v1.5" (https://www.modelscope.cn/models/AI-ModelScope/bge-small-zh-v1.5/summary)
   - 将下载的模型文件解压，并放置于 
"./bge-small-zh-v1.5/" 目录下。

3. 构建 RAG 知识库

将您的私有知识文档（如 TXT, PDF, MD 文件）放入指定目录（请在 
"build_knowledge.py" 中配置路径），然后运行:

python build_knowledge.py

此脚本将使用 BGE 模型将文档切片并编码为向量，存入 Chroma 数据库。

4. 进行 LoRA 微调

如果您有领域特定的对话数据，可以使用 
"lora.py" 脚本对基座模型进行微调。请根据脚本内的注释准备和配置您的训练数据。

python lora.py

5. 启动后端服务

运行以下命令启动 FastAPI 服务，该服务将同时加载语言模型和 RAG 检索器。

python api.py

服务默认运行在 
"http://127.0.0.1:8000"。您可以通过访问 
"http://127.0.0.1:8000/docs" 查看并测试自动生成的 API 文档。

6. ESP32 硬件端调用

1. 用 Arduino IDE 打开 
"硬件/arduino硬件代码/" 中的项目。
2. 根据您的网络情况，修改代码中的 WiFi SSID、密码以及后端服务器的 IP 地址（如果使用内网穿透，则为穿透后的公网地址）。
3. 将代码编译并上传至 ESP32 开发板。
4. 确保 ESP32 与运行后端服务的电脑处于同一局域网，或后端服务已通过内网穿透暴露至公网。
5. ESP32 上电连接后，即可通过其串口发送指令，调用本地大模型 API 并获得语音/文本回答。

7. 测试推理

您也可以直接在电脑上测试模型的推理效果（无需启动 ESP32）：

python test_query.py

🤝 参与贡献

我们非常欢迎和感谢任何形式的贡献！

1. Fork 本仓库。
2. 新建功能分支 (
"git checkout -b feat/AmazingFeature")。
3. 提交您的更改 (
"git commit -m 'Add some AmazingFeature'")。
4. 推送到分支 (
"git push origin feat/AmazingFeature")。
5. 开启一个 Pull Request。


🙏 致谢

- 感谢 "Qwen" (https://github.com/QwenLM/Qwen1.5) 团队开源优秀的轻量级大模型。
- 感谢 "BAAI" (https://github.com/FlagOpen/FlagEmbedding) 团队开源的强大中文嵌入模型。
- 感谢所有优秀开源项目 (Transformers, PEFT, LangChain, FastAPI 等) 的贡献者。

如果这个项目对您有帮助，请点个 Star ⭐ 哦！