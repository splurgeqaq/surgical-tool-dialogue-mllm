import requests
import json
from typing import List, Dict, Any

class ToolAgent:
    def __init__(self, 
                 tool_name: str, 
                 api_url: str):
        """
        初始化一个工具代理
        Args:
            tool_name: 工具的名字（例如 LeftArm, RightArm, Camera）
            api_url: FastAPI部署的推理服务器地址，比如 "http://localhost:8000/generate_json"
            task_background: 手术背景信息
        """
        self.tool_name = tool_name
        self.api_url = api_url
        self.task_background = f"""
The current surgical scenario is a prostatectomy (prostate removal surgery) in the suturing phase. Your task is to analyze the provided information, which includes:

1. **Historical Summary**: This section provides a textual summary of the surgical progress up to this point.
2. **Selected Images**: These are extracted from the recent 40 images, specifically images 0, 10, 20, 30. The original video is 60 fps, and we capture the images each 6 frames. So the recent 40 images are within the latest 4 seconds of the original video. 

### Task Description
You are an angent for {self.tool_name}, it is one of the bellowing tools.
  - "Arm Left"
  - "Arm Right"
  - "Needle Holder"
  - "Suction Tool"
  - "Clip Applier"
  - "Catheter"
  - "Suture Cutter"
  - "Camera"
Using the historical summary, and the selected images, predict the next step (or next frame) for your own tool {self.tool_name} involved in the surgery. Your primary focus should be:
- The coordination and collaboration between the two mechanical arms ("Arm Left" and "Arm Right").
- The specific actions and interactions between the tools.

### Important Notes
- Pay close attention to the information contained in the images, as they reflect the actual surgical scene and are crucial for accurate predictions.
- Base your reasoning on the provided data and avoid speculative assumptions that cannot be supported by the input.

### Tool Functions
1. Arm Left & Arm Right: All of the actions applied to needle and thread (except "threadCut") are done by arm left or arm right. TissueRetraction is also done by them. Specifically, needleHandover should be done by both arm left and arm right. Most of the time, you can repeat the recent action in last frame!
2. Needle Holder: Only at the beginning or the end of a surgery, a needle holder will appear and give needle to robotic arm or take needle from robotic arm. For most of the time, needle holder does not involve in the surgery.
3. Suction Tool: If the view is influenced heavily by the blood, it should do "FluidAspirate". In other times, its action should be '0'.
4. Clip Applier: Only at the end of a surgery, clip applier will do "VesselClipping" to fasten the thread to the tissue. Most of the cases, its action should be '0'.
5. Catheter: Currently it is not involved. Most of the cases, its action should be '0'.
6. Suture Cutter: Only at the end of a surgery, its action will be "threadCut". Do not infere "threadCut" as long as there is no suture cutter in the scene. At any time, its action should be '0'. 
7. Camera: Camera could be move in six directions by six actions: "EndoscopyUp", "EndoscopyDown", "EndoscopyLeft", "EndoscopyRight", "EndoscopyZoomIn", "EndoscopyZoomOut". Most of the cases, camera should not be moved, and its action should be '0'.

### Possible Actions
Here is the explaination of each action:
1. NeedleGrasp: The robotic arm approaches the needle with the intent to grasp it, emphasizing the transitional motion toward grasping. The needle may not yet be held, but the arm is clearly moving in to grasp it.

2. NeedleHandover: A coordinated transfer of the needle between two robotic arms, where both briefly hold the needle before one releases it.

3. NeedlePuncture: The robotic arm pushes the needle into the tissue, initiating entry for suturing.

4. SuturePulling: The robotic arm pulls the needle or thread out of the tissue, either reversing the puncture or tightening a stitch. Tension on the suture indicates active pulling.

5. NeedleHolding: The robotic arm holds the needle steadily without performing puncturing or pulling actions. Movement may occur, but without active manipulation.

6. ThreadCatch: The robotic arm moves to grasp the thread, indicating intent to secure it. Once caught, this may lead to threadHolding or suturePulling.

7. ThreadHolding: The arm holds the thread loosely without tension. If the thread is taut, the action becomes suturePulling.

8. ThreadCut: Performed by the suture cutter, this action includes approaching, positioning, and cutting the thread. Most of the time, it should not be predicted.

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
Your task is to predict the next action for your own tool {self.tool_name} involved in the surgery. Return the result in a structured format that resembles a JSON object, as described below:

Example format (assume you are Arm Left):
"frame_id": "123",
"proposed_actions": "needleGrasp"
"coordination_requests": "none"

Ensure your output follows this json structure and replaces the example data with your predictions.

For Needle Holder, Suction Tool, Clip Applier, Catheter, Suture Cutter, and Camera, most of the time your action should be '0'! 
DO NOT PREDICT ANY ACTION RATHER THAT '0' WHEN YOUR TOOL DOES NOT APPEAR IN THE SCENE!
If your tool does not appear in the image, predict its action as '0'!
If arm left or arm right appears but does not do any actions, predict its action as 'idle'!
For arm left and arm right, if you cannot determine the action, you can follow the most recent action in the history text of Recent surgical actions.

### Output Format
You must return your result as a JSON object in the format specified above. Make sure to focus on your own tool {self.tool_name} in your prediction.

"""

        # 当前推理输入缓存
        self.current_images_base64: List[str] = []
        self.history_text: str = ""

    def receive_input(self, images_base64: List[str], history_text: str):
        """接收输入（已经base64编码好的图片字符串 + 历史操作文本）"""
        self.current_images_base64 = images_base64
        self.history_text = history_text

    def build_messages(self, current_frame_id) -> List[Dict[str, Any]]:
        """构建符合API要求的messages JSON"""
        content = []

        for img_b64 in self.current_images_base64:
            content.append({"type": "image", "image": img_b64})

        content.append({"type": "text", "text": f"Tool: {self.tool_name}. Background: {self.task_background}\n"})
        content.append({"type": "text", "text": f"Recent surgical actions:\n{self.history_text}\nIf End_frame is '?', it means that the corresponding action has not been done. So you should tend to maintain that action."})
        content.append({"type": "text", "text": f"The frame id to be predicted is {current_frame_id}"})

        messages = [
            {
                "role": "user",
                "content": content
            }
        ]

        # print(content)
        
        return messages

    def infer_action(self, current_frame_id) -> Dict[str, Any]:
        """通过API调用远程推理，返回动作计划"""
        messages = self.build_messages(current_frame_id)
        payload = {"messages": messages}
        headers = {"Content-Type": "application/json"}

        response = requests.post(self.api_url, headers=headers, json=payload)

        if response.status_code == 200:
            try:
                resp_json = response.json()
                print(json.dumps(resp_json, indent=2))
                generated_text = resp_json.get("response", "{}")
                cleaned_text = generated_text.strip().strip("```json").strip("```").strip()
                # action_plan = eval(generated_text)  # 简单eval，后续可以用更安全的json.loads
                action_plan = json.loads(cleaned_text)
                return action_plan
                # return generated_text
            except Exception as e:
                print(f"Failed to parse server response: {e}")
                return {}
        else:
            print(f"API call failed: {response.status_code} {response.text}")
            return {}

    def output_action_plan(self, current_frame_id) -> Dict[str, Any]:
        """整理输出，发送给 master agent"""
        action_plan = self.infer_action(current_frame_id)
        wrapped_plan = {
            "tool": self.tool_name,
            "proposed_action": action_plan.get("proposed_actions", "unknown"),
            "coordination_requests": action_plan.get("coordination_requests", [])
        }
        return wrapped_plan
