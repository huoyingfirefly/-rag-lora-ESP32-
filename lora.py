import torch
import json
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model, TaskType

# ==================== 1. 自定义数据集 ====================
class SFTDataset(Dataset):
    """
    支持两种格式:
    格式1: {"instruction": "问题", "output": "回答"}
    格式2: {"conversations": [{"from": "user", "value": "..."}, {"from": "assistant", "value": "..."}]}
    """
    def __init__(self, file_path, tokenizer, max_length=1024):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    self.data.append(json.loads(line))
    
    def __len__(self):
        return len(self.data)
    
    def _format_qwen2(self, item):
        """格式化为 Qwen2 的 ChatML 格式"""
        if "conversations" in item:
            # 处理 ShareGPT 格式
            text = ""
            for turn in item["conversations"]:
                role = turn["from"]
                content = turn["value"]
                if role == "user":
                    text += f"<|im_start|>user\n{content}<|im_end|>\n"
                elif role == "assistant":
                    text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
                elif role == "system":
                    text += f"<|im_start|>system\n{content}<|im_end|>\n"
        else:
            # 处理 instruction-output 格式
            instruction = item.get("instruction", "")
            output = item.get("output", "")
            text = f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>"
        return text
    
    def __getitem__(self, idx):
        item = self.data[idx]
        text = self._format_qwen2(item)
        
        tokenized = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        
        return {
            "input_ids": tokenized["input_ids"].squeeze(),
            "attention_mask": tokenized["attention_mask"].squeeze(),
            "labels": tokenized["input_ids"].squeeze()
        }


# ==================== 2. 加载模型与分词器 ====================
model_name_or_path = "Qwen1___5-0___5B-Chat"  # 可改为本地路径

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    model_name_or_path,
    trust_remote_code=True,
    padding_side="right"
)

# Qwen2 tokenizer 设置
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading GPTQ model (this may take a few minutes)...")
model = AutoModelForCausalLM.from_pretrained(
    model_name_or_path,
    torch_dtype=torch.float16,          # 必须 FP16
    device_map="auto",
    trust_remote_code=True,                # 🔴 关键：微调必须禁用 ExLlama
)

# ==================== 3. 配置 QLoRA ====================
print("Preparing model for k-bit training...")
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=8,                                # rank，显存紧张可降至 4
    lora_alpha=16,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],  # Qwen2 的 attention 层
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"\n✅ 可训练参数: {trainable_params:,}")
print(f"✅ 总参数: {total_params:,}")
print(f"✅ 可训练占比: {100 * trainable_params / total_params:.4f}%")

if trainable_params == 0:
    raise ValueError("❌ LoRA 未挂载！请根据上面打印的模块名修正 target_modules")


# ==================== 4. 加载训练数据 ====================
train_file =r"C:\Users\asus\Desktop\qwen大模型\0.5B\LORA\train fixed.json"
print(f"Loading dataset from {train_file}...")
train_dataset = SFTDataset(
    file_path=train_file,
    tokenizer=tokenizer,
    max_length=1024                     # 8G 显存建议 512-1024
)


# ==================== 5. 训练参数配置 ====================
training_args = TrainingArguments(
    output_dir="./qwen2-7b-gptq-lora-checkpoints",
    per_device_train_batch_size=2,      # 8G 显存只能设为 1
    gradient_accumulation_steps=2,      # 模拟 batch_size = 8
    num_train_epochs=2,
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=2,
    learning_rate=3e-5,
    fp16=True,                          # 必须 FP16
    gradient_checkpointing=True,        # 省显存
    optim="adamw_torch",
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    report_to="none",                   # 不上报 wandb/tensorboard
    remove_unused_columns=False,
    dataloader_pin_memory=False,        # 省显存小技巧
)


# ==================== 6. 开始训练 ====================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=8
    ),
)

print("Starting training...")
trainer.train()

# ==================== 7. 保存 LoRA 权重 ====================
final_output = "./qwen0.5b-gptq-lora-final"
print(f"Saving LoRA adapter to {final_output}...")
model.save_pretrained(final_output)
tokenizer.save_pretrained(final_output)
print("Done!")