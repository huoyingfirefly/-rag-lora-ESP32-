from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch
from llama_index.core.llms import ChatMessage
from llama_index.llms.huggingface import HuggingFaceLLM
import re
import os

print("2. 模块导入成功")

# 定义更简洁的 prompt 模板
def messages_to_prompt(messages):
    prompt = ""
    
    # 系统提示放在最前面
    system_prompt_added = False
    for msg in messages:
        if msg.role == "system":
            prompt += f"<|im_start|>system\n{msg.content}<|im_end|>\n"
            system_prompt_added = True
    
    # 如果没有系统提示，添加默认的
    if not system_prompt_added:
        prompt += """<|im_start|>system。<|im_end|>\n"""
    
    # 添加用户和助手消息
    for msg in messages:
        if msg.role == "user":
            prompt += f"<|im_start|>user\n{msg.content}<|im_end|>\n"
        elif msg.role == "assistant" and msg.role != "system":  # 跳过已处理的system
            prompt += f"<|im_start|>assistant\n{msg.content}<|im_end|>\n"
    
    # 添加assistant开始标记
    prompt += "<|im_start|>assistant\n"
    return prompt

def completion_to_prompt(completion: str):
    """处理单轮对话"""
    return f"""<|im_start|>system<|im_end|>
<|im_start|>user
{completion}<|im_end|>
<|im_start|>assistant
"""

def clean_response(text, original_prompt=""):
    if not text or len(text.strip()) < 3:
        return "主人，还没想好怎么回答"
    
    # 移除原始prompt
    if original_prompt and original_prompt in text:
        text = text.replace(original_prompt, "").strip()
    
    # 移除特殊标记
    special_tokens = ["<|im_start|>", "<|im_end|>", "<|im_start|>assistant", "<|im_start|>user"]
    for token in special_tokens:
        text = text.replace(token, "").strip()
    
    # 检查是否只有喵~
    cleaned_text = text.replace("喵", "").replace("~", "").strip()
    if len(cleaned_text) < 3:  # 如果去掉喵~后基本没内容
        return "主人想问什么呢？不太明白"
    
    # 限制喵~数量
        text = ''.join(result)
    
    # 移除过度重复
    text = re.sub(r'([!?。，])\1{2,}', r'\1', text)  
    
    # 确保有完整句子
    
    return text.strip()

print("3. Prompt 模板和清理函数定义完成")

# 加载基础模型和LoRA适配器
print("4. 开始加载基础模型和LoRA...")

# 指定基础模型路径
base_model_path = "C:\Users\asus\Desktop\新建文件夹\Qwen1___5-0___5B-Chat"
# 指定LoRA适配器路径
lora_model_path = ""##这里填Lora后生成的文件的路径

try:
    # 首先加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path, 
        trust_remote_code=True
    )
    
    # 设置pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 加载基础模型
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="cuda"
    )
    
    print("✅ 基础模型加载成功")
    
    # 检查LoRA路径是否存在
    if not os.path.exists(lora_model_path):
        print(f"⚠️  LoRA路径不存在: {lora_model_path}")
        print("将使用基础模型（无LoRA）")
        model = base_model
    else:
        # 加载LoRA适配器
        print("正在加载LoRA适配器...")
        model = PeftModel.from_pretrained(base_model, lora_model_path)
        print("✅ LoRA适配器加载成功")
    
    # 设置模型为评估模式
    model.eval()
    
    print("5. 模型加载成功！")
    
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

try:
    # 使用HuggingFaceLLM包装 - 关键：添加生成参数！
    llm = HuggingFaceLLM(
        model=model,
        tokenizer=tokenizer,
        device_map="cuda",
        messages_to_prompt=messages_to_prompt,
        completion_to_prompt=completion_to_prompt,
        
        # 🔥 关键：添加生成参数，解决喵~循环问题
        generate_kwargs={          # 限制生成长度
            "temperature": 0.3,             # 降低温度，增加稳定性
            "top_p": 0.85,                  # 降低top_p
            "top_k": 50,                    # 添加top_k限制
            "repetition_penalty": 1.3,      # 🔥 强重复惩罚，防止喵~循环
            "no_repeat_ngram_size": 3,      # 防止3-gram重复
            "do_sample": True,              # 使用采样
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        },
        
        # 模型参数
        model_kwargs={
            "trust_remote_code": True,
            "torch_dtype": torch.float16,
        },
        
        # tokenizer参数
        tokenizer_kwargs={
            "trust_remote_code": True,
            "padding_side": "left",  # 对于生成，左侧填充
        },
        
        # 上下文窗口
        context_window=2048,
        
        # 系统提示
        system_prompt="""
""",
    )
    
    print("✅ HuggingFaceLLM包装成功")
    
except Exception as e:
    print(f"❌ HuggingFaceLLM包装失败: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# 测试函数

# 运行测试
def ask(query: str) -> str:
    content=query
    rsp = llm.chat([ChatMessage(role="user", content=content)])
        
        # 清理回复
    response_text = rsp.message.content
    cleaned = clean_response(response_text, content)
    answer=cleaned
    return answer




# 聊天循环
