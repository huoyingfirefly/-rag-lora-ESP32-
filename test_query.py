import sys
# 强制使用 Hugging Face 镜像
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


print("1. 开始导入依赖...")

try:
    from rag_lora_query_engine import ask
    print("成功导入 query_engine.py")
except Exception as e:
    print(f"导入 query_engine.py 失败: {type(e).__name__}: {e}")
    exit(1)

print("2. 开始执行查询...")

try:
    question = "我累了"
    print(f"   提问: {question}")
    answer = ask(question)
    print(f"   回答: {answer}")
    sys.stdout.flush()  # ← 添加这行
except Exception as e:
    print(f"执行 ask() 函数时失败: {type(e).__name__}: {e}")

print("3. 测试结束。")