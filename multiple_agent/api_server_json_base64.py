# api_server_json_base64.py

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Union
import torch
import uvicorn
from PIL import Image
import io
import base64
import os
import re

# 启动 FastAPI
app = FastAPI()

# 模型路径（改成你自己的）
model_path = os.getenv("MODEL_PATH", "Qwen/Qwen2.5-VL-7B-Instruct")

# 加载模型和处理器
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    # torch_dtype=torch.float16,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="auto",
    # load_in_8bit=True,
    trust_remote_code=True,
)
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

# ---------------------
# JSON 接口的数据模型
# ---------------------

class MessageContent(BaseModel):
    type: str
    text: Union[str, None] = None
    image: Union[str, None] = None

class Message(BaseModel):
    role: str
    content: List[MessageContent]

class ChatRequest(BaseModel):
    messages: List[Message]

# ---------------------
# 🔷 Base64 图片处理函数
# ---------------------

def load_base64_image(base64_str: str) -> Image.Image:
    """
    支持格式: "data:image/jpeg;base64,/9j/4AAQSk..." 或纯 base64
    """
    # 去掉前缀（如果有）
    match = re.match(r"data:image/[^;]+;base64,(.*)", base64_str)
    if match:
        base64_str = match.group(1)
    image_bytes = base64.b64decode(base64_str)
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return image

# ---------------------
# 🔁 主推理 API
# ---------------------

@app.post("/generate_json")
async def generate_json(chat: ChatRequest):
    messages = []

    image_inputs = []

    for message in chat.messages:
        message_dict = {"role": message.role, "content": []}
        for item in message.content:
            if item.type == "text":
                message_dict["content"].append({"type": "text", "text": item.text})
            elif item.type == "image":
                try:
                    image = load_base64_image(item.image)
                    image_inputs.append(image)
                    message_dict["content"].append({"type": "image", "image": item.image})  # 保留原格式给模板
                except Exception as e:
                    print(f"[⚠️] Image loading failed: {e}")
        messages.append(message_dict)

    # 构建输入文本（模板）
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # 构建模型输入
    inputs = processor(
        text=[text],
        images=image_inputs if image_inputs else None,
        padding=True,
        return_tensors="pt"
    ).to("cuda")

    # 生成
    generated_ids = model.generate(**inputs, max_new_tokens=1024)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    return {"response": output_text[0]}

# ---------------------
# 启动入口
# ---------------------

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
