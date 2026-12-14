import os
import json
from typing import List, Dict, Any
from openai import OpenAI

import re
import json

JSON_BLOCK_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
FIRST_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)

def extract_json_block(text: str) -> dict:
    m = JSON_BLOCK_RE.search(text)
    if m:
        candidate = m.group(1).strip()
    else:
        m2 = FIRST_OBJ_RE.search(text)
        if not m2:
            raise ValueError("No JSON object found in model output.")
        candidate = m2.group(0).strip()

    # 这里再尝试 loads；如果失败，给出一眼定位的报错
    try:
        return json.loads(candidate)
    except Exception as e:
        # 打印前 400 字符用于排错
        preview = candidate[:400]
        raise ValueError(f"JSON parse failed: {e}. Candidate preview: {preview}")

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")  # export DASHSCOPE_API_KEY=xxx
DASHSCOPE_BASE_URL  = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_VL_MODEL = "qwen2.5-vl-7b-instruct"
# -------------------------------------------------

ALL_TOOLS = [
    "Arm Left", "Arm Right", "Needle Holder", "Suction Tool",
    "Clip Applier", "Catheter", "Suture Cutter", "Camera"
]

# def to_data_url(b64_str: str, mime: str = "image/png") -> str:
#     """把纯 base64 编码包装成 data URL，以符合 OpenAI 兼容多模态入参。"""
#     return f"data:{mime};base64,{b64_str}"

class SingleAgent:
    def __init__(self):
        """
        单智能体：一次性为所有工具预测下一步动作
        """
        if not DASHSCOPE_API_KEY:
            raise RuntimeError("请先设置环境变量 DASHSCOPE_API_KEY")

        self.client = OpenAI(
            api_key=DASHSCOPE_API_KEY,
            base_url=DASHSCOPE_BASE_URL,
        )
        self.model = QWEN_VL_MODEL

        # 你说 task_background 暂时可以空，这里预留字段方便后续填充
        self.task_background = f"""
        The current surgical scenario is a prostatectomy (prostate removal surgery) in the suturing phase. Your task is to analyze the provided information, which includes:

1. **Historical Summary**: This section provides a textual summary of the surgical progress up to this point.
2. **Selected Images**: These are extracted from the recent 40 images, specifically images 0, 10, 20, 30. The original video is 60 fps, and we capture the images each 6 frames. So the recent 40 images are within the latest 4 seconds of the original video. 

### Task Description
Using the historical summary, the recent frames, and the selected images, predict the next step (or next frame) for each tool involved in the surgery. Your primary focus should be:
- The coordination and collaboration between the two mechanical arms ("Arm Left" and "Arm Right").
- The specific actions and interactions between the tools listed below:
  - "Arm Left"
  - "Arm Right"
  - "Needle Holder"
  - "Suction Tool"
  - "Clip Applier"
  - "Catheter"
  - "Suture Cutter"
  - "Camera"

### Important Notes
- Pay close attention to the information contained in the images, as they reflect the actual surgical scene and are crucial for accurate predictions.
- Base your reasoning on the provided data and avoid speculative assumptions that cannot be supported by the input.

### Tool Functions
1. Arm Left & Arm Right: All of the actions applied to needle and thread (except "threadCut") are done by arm left or arm right. TissueRetraction is also done by them. Specifically, needleHandover should be done by both arm left and arm right.
2. Needle Holder: Only at the beginning or the end of a surgery, a needle holder will appear and give needle to robotic arm or take needle from robotic arm. For most of the time, needle holder does not involve in the surgery.
3. Suction Tool: Suction tool has only one action called "FluidAspirate".
4. Clip Applier: Only at the end of a surgery, clip applier will do "VesselClipping" to fasten the thread to the tissue. Most of the cases, its action should be '0'.
5. Catheter: Currently it is not involved. Most of the cases, its action should be '0'.
6. Suture Cutter: Its only action is "threadCut". Do not infere "threadCut" as long as there is no suture cutter in the scene. Most of the cases, its action should be '0'.
7. Camera: Camera could be move in six directions by six actions: "EndoscopyUp", "EndoscopyDown", "EndoscopyLeft", "EndoscopyRight", "EndoscopyZoomIn", "EndoscopyZoomOut".

### Possible Actions
Here is the explaination of each action:
1. NeedleGrasp: The robotic arm approaches the needle with the intent to grasp it, emphasizing the transitional motion toward grasping. The needle may not yet be held, but the arm is clearly moving in to grasp it.

2. NeedleHandover: A coordinated transfer of the needle between two robotic arms, where both briefly hold the needle before one releases it.

3. NeedlePuncture: The robotic arm pushes the needle into the tissue, initiating entry for suturing.

4. SuturePulling: The robotic arm pulls the needle or thread out of the tissue, either reversing the puncture or tightening a stitch. Tension on the suture indicates active pulling.

5. NeedleHolding: The robotic arm holds the needle steadily without performing puncturing or pulling actions. Movement may occur, but without active manipulation.

6. ThreadCatch: The robotic arm moves to grasp the thread, indicating intent to secure it. Once caught, this may lead to threadHolding or suturePulling.

7. ThreadHolding: The arm holds the thread loosely without tension. If the thread is taut, the action becomes suturePulling.

8. ThreadCut: Performed by the suture cutter, this action includes approaching, positioning, and cutting the thread.

9. Looping: Both robotic arms create a loop with the thread, preparing for knotting.

10. Knotting: One arm pulls the thread through a loop to form and tighten a knot, completing the tying process.

11. TissueRetraction: The robotic arm adjusts the tissue's position—lifting, pushing, or pulling—to aid visibility and needle access.

12. FluidAspirate: The suction tool removes blood or fluids to keep the surgical field clear.

13. VesselClipping: The clip applier secures the thread to tissue, usually at the end of suturing.

14. EndoscopyUp: This action moves the camera upward to adjust the view.
EndoscopyDown: This action moves the camera downward to adjust the view.
EndoscopyLeft: This action moves the camera to the left to adjust the view.
EndoscopyRight: This action moves the camera to the right to adjust the view.
EndoscopyZoomIn: This action zooms the camera in to provide a closer view of the surgical area.
EndoscopyZoomOut: This action zooms the camera out to provide a wider view of the surgical area.

### Prediction Goal
Your task is to predict the next action for each tool involved in the surgery. Return the result in a structured format that resembles a JSON object, as described below:

Example format:
"frame_id": "123",
"actions": 
  "Arm Left": "needleGrasp",
  "Arm Right": "the_action_you_predict",
  "Needle Holder": "the_action_you_predict",
  "Suction Tool": "the_action_you_predict",
  "Clip Applier": "the_action_you_predict",
  "Catheter": "the_action_you_predict",
  "Suture Cutter": "the_action_you_predict",
  "Camera": "the_action_you_predict"

Ensure your output follows this json structure and replaces the example data with your predictions.
Predict "idle" if you consider the tool should do nothing.

### Output Format
You must return your result as a JSON object in the format specified above. Do not give any other response except the json format output.
        """

        # 当前推理输入缓存
        self.current_images_base64: List[str] = []
        self.history_text: str = ""


    def receive_input(self, images_base64: List[str], history_text: str):
        """接收输入（已经base64编码好的图片字符串 + 历史操作文本）"""
        self.current_images_base64 = images_base64
        self.history_text = history_text

    def build_messages(self, current_frame_id: str) -> List[Dict[str, Any]]:
        """
        构建单 agent 的提示：一次输出所有工具的 action。
        OpenAI 兼容多模态：messages[0].content 为一个列表，包含 image_url 与 text。
        """
        content: List[Dict[str, Any]] = []

        # 依次追加图像（转为 data URL）
        # for img_b64 in self.current_images_base64:
        #     content.append({
        #         "type": "image_url",
        #         "image_url": {"url": img_b64}
        #     })

        # 背景
        content.append({"type": "text", "text": f"Background:\n{self.task_background}\n"})

        # 历史与帧号
        content.append({
            "type": "text",
            "text": (
                "Historical Summary:\n"
                f"{self.history_text}\n\n"
                "If an action entry has End_frame='?', it means the action is ongoing.\n"
                "You should tend to maintain that ongoing action if consistent with the images."
            )
        })
        content.append({"type": "text", "text": f"Current frame to predict: {current_frame_id}"})

        messages = [{"role": "user", "content": content}]
        return messages

    def infer_all_tools(self, current_frame_id: str) -> Dict[str, Any]:
        """
        调用百炼 OpenAI 兼容接口，使用 Qwen2.5-VL-7B-Instruct 做一次性全工具推理
        """
        messages = self.build_messages(current_frame_id)

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_tokens=512,
        )

        # 兼容：拿到模型文本输出
        text = resp.choices[0].message.content if resp and resp.choices else "{}"
        # print(text)

        try:
            parsed = extract_json_block(text)
            # print(parsed)
        except Exception:
            # 打印原始响应便于排错
            print("Raw model output:\n", text)
            raise

        # # 兜底校验：确保每个工具都有条目；缺失则补默认
        # have = {tp.get("tool") for tp in parsed.get("tool_plans", []) if isinstance(tp, dict)}
        # for tool in ALL_TOOLS:
        #     if tool not in have:
        #         parsed.setdefault("tool_plans", []).append({
        #             "tool": tool,
        #             "proposed_action": "0" if tool != "Arm Left" and tool != "Arm Right" else "idle",
        #             "coordination_requests": "none"
        #         })

        # # 写入帧号（如果模型漏填）
        # parsed["frame_id"] = str(parsed.get("frame_id", current_frame_id))
        return parsed

    # 为了对接你现有 master 逻辑，保留一个外层包装（直接返回全量结果）
    def output_action_plan(self, current_frame_id: str) -> Dict[str, Any]:
        return self.infer_all_tools(current_frame_id)
