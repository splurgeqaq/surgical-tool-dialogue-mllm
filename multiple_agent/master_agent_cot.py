import requests
import json
from typing import List, Dict, Any

class MasterAgent:
    def __init__(self, api_url: str):
        self.api_url = api_url
        self.task_background = f"""
The current surgical scenario is a prostatectomy (prostate removal surgery) in the suturing phase. Your task is to analyze the provided information, which includes:

1. **Historical Summary**: This section provides a textual summary of the surgical progress up to this point.
2. **Selected Images**: These are extracted from the recent 40 images, specifically images 0, 10, 20, 30. The original video is 60 fps, and we capture the images each 6 frames. So the recent 40 images are within the latest 4 seconds of the original video. 

### Task Description
You are the master of an agent system. You need to arbitrate between each tools and decide the final action list for each tool using the historical summary, and the selected images.
Your primary focus should be:
- The coordination and collaboration between the two mechanical arms ("Arm Left" and "Arm Right").
- If there is any conflict between each tool's action.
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
4. Clip Applier: Only at the end of a surgery, clip applier will do "VesselClipping" to fasten the thread to the tissue.
5. Catheter: Currently it is not involved.
6. Suture Cutter: Its only action is "threadCut". Do not infere "threadCut" as long as there is no suture cutter in the scene.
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
You are the master controller of multiple surgical tools. First, analyze the proposed actions from each tool. Consider whether any of them are redundant, in conflict, or require coordination.
Step through each tool's plan carefully, think about their roles in this surgical phase, and reason step-by-step.

"""
        self.current_images_base64: List[str] = []
        self.history_text: str = ""
        self.received_plans: List[Dict[str, Any]] = []

    def receive_context(self, images_base64: List[str], history_text: str):
        self.current_images_base64 = images_base64
        self.history_text = history_text

    def receive_action_plans(self, plans: List[Dict[str, Any]]):
        self.received_plans = plans

    def build_messages(self, current_frame_id) -> List[Dict[str, Any]]:
        content = []

        for img_b64 in self.current_images_base64:
            content.append({"type": "image", "image": img_b64})

        content.append({"type": "text", "text": f"Background: {self.task_background}"})
        content.append({"type": "text", "text": f"Recent surgical actions:\n{self.history_text}"})

        plans_text = "\n".join(
            [f"Tool {plan['tool']} proposes action: {plan['proposed_action']} with coordination: {plan['coordination_requests']}" for plan in self.received_plans]
        )

        content.append({"type": "text", "text": f"Proposed actions from tools:\n{plans_text}"})
        content.append({"type": "text", "text": f"The frame id to be predicted is {current_frame_id}"})

        content.append({"type": "text", "text": "Please analyze the proposed actions. Are there any conflicts, redundancies, or coordination needs?\n"
                                                "Think step by step and explain your reasoning. Shorten your reasoning.\n"
                                                "Please use the recent surgical actions to guide your reasoning. Most of the cases, you can follow the lastest action in the previous frame."})

        messages = [
            {
                "role": "user",
                "content": content
            }
        ]
        return messages

    def arbitrate_actions(self, current_frame_id) -> List[Dict[str, Any]]:
        messages = self.build_messages(current_frame_id)
        payload = {"messages": messages}
        headers = {"Content-Type": "application/json"}

        response_1 = requests.post(self.api_url, headers=headers, json=payload)

        if response_1.status_code != 200:
            print(f"API call failed: {response_1.status_code} {response_1.text}")
            return []

        try:
            resp_json_1 = response_1.json()
            reasoning_text = resp_json_1.get("response", "[]")
            print(f"CoT Reasoning:\n{reasoning_text}\n")
        except Exception as e:
            print(f"Failed to parse server response: {e}")
            return []
        # else:
        #     print(f"API call failed: {response.status_code} {response.text}")
        #     return []

        messages[0]["content"] = [item for item in messages[0]["content"] if item["type"] != "image"]
        
        final_request = {
            "type": "text",
            "text": f"""
Then, based on your reasoning, output the final decision for each tool in the following JSON format:

Example format:
"frame_id": "123",
"action plan": 
  "Arm Left": "needleGrasp",
  "Arm Right": "the_action_you_arbitrate",
  "Needle Holder": "the_action_you_arbitrate",
  "Suction Tool": "the_action_you_arbitrate",
  "Clip Applier": "the_action_you_arbitrate",
  "Catheter": "the_action_you_arbitrate",
  "Suture Cutter": "the_action_you_arbitrate",
  "Camera": "the_action_you_arbitrate"

Ensure your output follows this json structure and replaces the example data with your predictions.

### Output Format
You must return your result as a JSON object in the format specified above. DO NOT SAY ANY OTHER WORDS!
"""
        }

        messages.append({
        "role": "assistant",
        "content": [{"type": "text", "text": reasoning_text}]
    })
        messages.append({
        "role": "user",
        "content": [final_request]
    })
        
        response_2 = requests.post(self.api_url, headers={"Content-Type": "application/json"}, json={"messages": messages})

        if response_2.status_code != 200:
            print(f"API call 2 failed: {response_2.status_code} {response_2.text}")
            return []

        try:
            resp_json_2 = response_2.json()
            generated_text = resp_json_2.get("response", "[]")
            cleaned_text = generated_text.strip().strip("```json").strip("```").strip()
            print(cleaned_text)
            final_action_list = json.loads(cleaned_text)
            return final_action_list
        except Exception as e:
            print(f"Failed to parse final plan: {e}")
            return []

    def output_final_plan(self, current_frame_id) -> List[Dict[str, Any]]:
        final_plan = self.arbitrate_actions(current_frame_id)
        return final_plan
