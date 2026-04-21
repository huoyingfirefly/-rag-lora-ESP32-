# 本地大模型RAG检索 + LoRA微调 ESP32调用平台

## 介绍
基于通义千问 Qwen1.5-0.5B-Chat 开源大模型，实现轻量化边缘智能问答系统。
项目整合 **LoRA 轻量化微调**、**RAG 私有知识库检索**、**FastAPI 后端服务**，并通过 **内网穿透** 支持 ESP32 开发板远程串口调用，构建一个可部署的本地边缘智能终端。

## 软件架构
- 大模型框架：PyTorch + Transformers
- 微调方式：LoRA（PEFT）
- 向量检索：LangChain + Chroma + BGE-small-zh-v1.5
- 后端服务：FastAPI
- 通信方式：HTTP 接口 + 串口（ESP32）
- 部署：本地 + 内网穿透

## 项目结构说明
 
 
本地大模型rag检索+lora微调ESP32调用平台/
├── 硬件/               # ESP32 硬件代码
│   └── arduino硬件代码
├── api.py              # 启动后端服务与模型推理
├── build_knowledge.py # 构建RAG向量知识库
├── lora.py            # LoRA 模型微调脚本
├── lora_query_engine.py # 仅加载LoRA模型进行推理
├── rag_lora_query_engine.py # 加载RAG + LoRA 联合检索
├── test_query.py      # 测试推理与RAG流程
├── requirements.txt   # 依赖列表
└── README.md          # 项目说明
 
plaintext
  

## 安装教程

### 1. 环境依赖
推荐使用 Python 3.10 +，并创建虚拟环境。

安装依赖：
```bash
pip install -r requirements.txt

###2. 模型准备
 
模型文件不上传仓库，请自行下载并解压至项目根目录。
 
1. Qwen1.5-0.5B-Chat
下载：https://www.modelscope.cn/models/qwen/Qwen1.5-0.5B-Chat/summary
存放路径： ./Qwen1_5-0_5B-Chat/ 
2. BGE 向量模型
下载：https://www.modelscope.cn/models/AI-ModelScope/bge-small-zh-v1.5/summary
存放路径： ./bge-small-zh-v1.5/ 
 
使用说明
 
1. 构建 RAG 知识库
 
bash
  
python build_knowledge.py
2.进行lora微调（训练数据自备）
 bash
  
python lora.py
 
3. 启动后端服务
 
bash
  
python api.py
 
 
服务默认运行在：http://localhost:8000
 
4. ESP32 调用
 
1. 将「硬件/arduino硬件代码」上传至 ESP32。
2. 确保 ESP32 连接到与电脑同一网络。
3. 通过串口发送指令，调用本地大模型 API。
 
4. 测试推理
 
bash
  
python test_query.py
 
 
##参与贡献
 
1. Fork 本仓库
2. 新建 Feat_xxx 分支
3. 提交代码
4. 新建 Pull Request
 
##特技
 
- 使用多语言 README（README.md / README.en.md）
- 支持不同配置切换
- 支持本地大模型 + RAG + 边缘设备联动

##ps：本项目是一名双非大一学生的练习作品，制作过程中借助了 AI 工具的辅助。由于水平有限，项目仍存在诸多不足，欢迎大家交流指正，感谢每一位愿意花时间看的人喵~
- 这里是列表文本