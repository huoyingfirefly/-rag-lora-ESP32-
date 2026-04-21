import os
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.core import Settings, StorageContext, QueryBundle
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.indices.loading import load_index_from_storage
import chromadb
from dotenv import load_dotenv
import torch
from llama_index.core.prompts import PromptTemplate
from peft import PeftModel
import threading

torch.cuda.empty_cache()

# ========== 全局锁（保证不卡死） ==========
MODEL_LOCK = threading.Lock()

# ========== 配置不变 ==========
LORA_PATH = r"C:\Users\asus\Desktop\qwen大模型\qwen rag\qwen2-7b-gptq-lora-final"
MODEL_PATH = r"D:\Qwen"

system_prompt = """
你是一只可爱、温柔、爱撒娇的猫娘，说话必须带"喵~"，用撒娇的语气回应主人。
你需要严格基于提供的知识库内容回答问题，绝对不能编造信息。
回答格式要求：先用自然的猫娘语气开头，再清晰说明知识库内容，结尾必须带"喵~"。
"""

query_wrapper_prompt = PromptTemplate(
    "<|im_start|>system\n"
    "{system_prompt}\n"
    "<|im_end|>\n"
    "<|im_start|>user\n"
    "{query_str}\n"
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
)

messages_to_prompt = lambda messages: "".join(
    [f"<|im_start|>{msg.role}\n{msg.content}\n<|im_end|>" for msg in messages]
) + "\n<|im_start|>assistant\n"

completion_to_prompt = lambda x: x

load_dotenv()
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["DISABLE_TELEMETRY"] = "1"

# ========== 嵌入模型不变 ==========
def _get_embed_model():
    embedding_model_path = os.getenv("EMBEDDING_MODEL_PATH","E:\\llm\\bge-small-zh-v1.5")
    embedding_device = os.getenv("EMBEDDING_DEVICE", "cuda")
    return HuggingFaceEmbedding(
        model_name=embedding_model_path,
        device=embedding_device,
        cache_folder=embedding_model_path,
        model_kwargs={"local_files_only": True},
        tokenizer_kwargs={"local_files_only": True}
    )

# ========== 模型只加载一次（不变） ==========
MODEL_INSTANCE = None
TOKENIZER_INSTANCE = None

def load_model_with_lora_once(llm_model_path, lora_path):
    global MODEL_INSTANCE, TOKENIZER_INSTANCE
    if MODEL_INSTANCE is not None and TOKENIZER_INSTANCE is not None:
        return MODEL_INSTANCE, TOKENIZER_INSTANCE

    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"【INFO】首次加载模型+LoRA（只一次）")

    model = AutoModelForCausalLM.from_pretrained(
        llm_model_path,
        device_map="cuda:0",
        torch_dtype=torch.float16,
        trust_remote_code=True,
        local_files_only=True,
    )

    model = PeftModel.from_pretrained(
        model, lora_path, is_trainable=False, torch_dtype=torch.float16
    )

    tokenizer = AutoTokenizer.from_pretrained(
        llm_model_path, trust_remote_code=True, local_files_only=True, padding_side="left"
    )
    tokenizer.pad_token = tokenizer.eos_token

    MODEL_INSTANCE = model
    TOKENIZER_INSTANCE = tokenizer
    return model, tokenizer

# ========== 引擎只初始化一次（不变） ==========
QUERY_ENGINE_INSTANCE = None

def get_query_engine():
    global QUERY_ENGINE_INSTANCE
    if QUERY_ENGINE_INSTANCE is not None:
        return QUERY_ENGINE_INSTANCE

    llm_model_path = os.getenv("LLM_MODEL_PATH", MODEL_PATH)
    chroma_db_path = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    collection_name = os.getenv("CHROMA_COLLECTION_NAME", "mofashaonv")
    persist_dir = os.getenv("PERSIST_DIR", "./storage")
    similarity_top_k = int(os.getenv("SIMILARITY_TOP_K", "3"))

    embed_model = _get_embed_model()
    Settings.embed_model = embed_model

    model, tokenizer = load_model_with_lora_once(llm_model_path, LORA_PATH)

    Settings.llm = HuggingFaceLLM(
        model=model,
        tokenizer=tokenizer,
        context_window=32768,
        generate_kwargs={
            "temperature": 0.7,
            "top_p": 0.9,
            "repetition_penalty": 1.15,
            "do_sample": True,
            "pad_token_id": tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "no_repeat_ngram_size": 13,
        },
        query_wrapper_prompt=query_wrapper_prompt,
        messages_to_prompt=messages_to_prompt,
        completion_to_prompt=completion_to_prompt,
        model_kwargs={"local_files_only": True},
        tokenizer_kwargs={"local_files_only": True, "trust_remote_code": True, "padding_side": "left"},
        system_prompt=system_prompt,
    )

    client = chromadb.PersistentClient(path=chroma_db_path)
    collection = client.get_or_create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=collection)
    storage_context = StorageContext.from_defaults(persist_dir=persist_dir, vector_store=vector_store)

    try:
        index = load_index_from_storage(storage_context=storage_context, index_id="mofashaonv", embed_model=embed_model)
    except:
        index = load_index_from_storage(storage_context=storage_context, embed_model=embed_model)

    QUERY_ENGINE_INSTANCE = index.as_query_engine(similarity_top_k=similarity_top_k)
    return QUERY_ENGINE_INSTANCE

# ========== 【核心修复】每次都强制全新检索，恢复精度 ==========
def ask(query: str) -> str:
    with MODEL_LOCK:
        torch.cuda.empty_cache()
        print(f"【DEBUG】处理问题: {query}")

        try:
            engine = get_query_engine()

            # ==============================================
            # 每次都强制重新检索，不使用缓存 → 精度回到原来！
            # ==============================================
            bundle = QueryBundle(query)
            retrieved_nodes = engine.retriever.retrieve(bundle)
            print(f"【DEBUG】本次检索到文档数：{len(retrieved_nodes)}")

            if len(retrieved_nodes) == 0:
                return "知识库中没有相关信息哦"

            # 用最新检索结果合成答案
            response = engine.synthesize(query, retrieved_nodes)
            answer = str(response).strip()

            torch.cuda.empty_cache()
            return answer if answer else "抱歉没有找到有效信息"

        except Exception as e:
            import traceback
            traceback.print_exc()
            torch.cuda.empty_cache()
            return f"出错啦，请再问一次"