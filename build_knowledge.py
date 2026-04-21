import time
import os
import certifi
import torch
import shutil  # <-- 必须加
from dotenv import load_dotenv

load_dotenv()

os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()
os.environ['CURL_CA_BUNDLE'] = certifi.where()

if hf_endpoint := os.getenv("HF_ENDPOINT"):
    os.environ["HF_ENDPOINT"] = hf_endpoint

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from llama_index.core import (
    VectorStoreIndex,
    Settings,
    SimpleDirectoryReader,
    StorageContext
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import chromadb

# ===== 配置 =====
embedding_model_path = os.getenv("EMBEDDING_MODEL_PATH", "E:\llm\bge-small-zh-v1.5")
embedding_device = os.getenv("EMBEDDING_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

persist_dir = "./storage"
chroma_db_path = "./chroma_db"
collection_name = "mofashaonv"
input_dir = "./docs"

# ==============================================
# 🔴 强制彻底删除（这一步才是真正清空）
# ==============================================
if os.path.exists(chroma_db_path):
    shutil.rmtree(chroma_db_path)
    print("✅ 已删除旧 chroma_db")

if os.path.exists(persist_dir):
    shutil.rmtree(persist_dir)
    print("✅ 已删除旧 storage")

time.sleep(0.5)

# ===== 初始化嵌入模型 =====
Settings.embed_model = HuggingFaceEmbedding(
    model_name=embedding_model_path,
    device=embedding_device,
    model_kwargs={"local_files_only": True},
    tokenizer_kwargs={"local_files_only": True}
)

# ===== 加载文档 =====
documents = SimpleDirectoryReader(
    input_dir=input_dir,
    required_exts=[".txt"],
    recursive=True,
    filename_as_id=True,
).load_data()

# ===== 分块 =====
from llama_index.core.node_parser import SentenceSplitter
node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)

# ===== 重建全新 Chroma =====
client = chromadb.PersistentClient(path=chroma_db_path)
collection = client.create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})
vector_store = ChromaVectorStore(chroma_collection=collection)

# ===== 重建索引 =====
storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_documents(
    documents=documents,
    storage_context=storage_context,
    transformations=[node_parser],
    show_progress=True,
    index_id="mofashaonv"
)

# ===== 持久化新 storage =====
index.storage_context.persist(persist_dir=persist_dir)
time.sleep(2)

print("✅ 全新知识库构建完成！无任何旧数据残留")
# 找到加载文档的这部分代码
documents = SimpleDirectoryReader(
    input_dir=input_dir,
    required_exts=[".txt"],
    recursive=True,
).load_data()

# 👇 就在这里加一行，打印总文档数
print(f"✅ 成功加载了 {len(documents)} 个文档片段（来自 13 个 .txt 文件）")