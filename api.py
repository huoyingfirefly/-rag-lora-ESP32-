# api.py

from fastapi import FastAPI, HTTPException,Query
from pydantic import BaseModel
from threading import Lock

from test01_copy import ask



app = FastAPI()
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许所有来源，测试用
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有请求方法（GET/POST）
    allow_headers=["*"],  # 允许所有请求头
)

class QueryRequest(BaseModel):
    query: str

# @app.post("/ask/")
# def ask(request: QueryRequest):
#     try:
#         # 执行检索和生成逻辑
#         return {"answer": generate_answer(request.query)}
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))

 #新增 GET 接口，供浏览器使用
@app.get("/")
def read_root():
    return {"status": "ok", "message": "Qwen RAG API服务正常运行"}

from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from threading import Lock
import torch

# ====================== 全局配置 ======================
app = FastAPI()

# 跨域配置（必须加，解决前端调用报错）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 🔴 核心：线程锁，强制串行推理，彻底解决并发死锁
model_lock = Lock()




# ====================== 修复后的接口 ======================
@app.get("/ask/")
def ask_get(query: str = Query(..., description="用户输入的问题")):
    # 🔴 加锁：同一时间只允许一个请求执行，彻底避免并发冲突
    with model_lock:
        try:
            # 🔴 推理前强制清理显存，避免溢出
            torch.cuda.empty_cache()
            
            # 调用你的生成逻辑
            answer = generate_answer(query)
            
            # 🔴 推理后再次清理显存，释放资源
            torch.cuda.empty_cache()
            
            return {"answer": answer}
        except Exception as e:
            # 🔴 异常时强制清理显存，避免卡死
            torch.cuda.empty_cache()
            print(f"请求处理失败: {type(e).__name__}: {e}")
            raise HTTPException(status_code=500, detail=f"服务器错误: {str(e)}")

def generate_answer(query: str):
    try:

        
        answer = ask(query)  # 保持你的原有调用
        return answer
    except Exception as e:
        print(f"执行ask()函数时失败: {type(e).__name__}: {e}")
        raise e  # 保持原有抛出逻辑


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)  # 改为 0.0.0.0 可被外部访问