import os
import json
from pathlib import Path
from typing import List
import time

# from tool_agent import ToolAgent
from tool_agent_cot import ToolAgent
# from master_agent import MasterAgent
from master_agent_cot import MasterAgent
from summarization_test import get_or_create_summary, extract_recent_history
import tqdm

# 设置基础参数
FRAME_INTERVAL = 6
HISTORY_WINDOW = 2000
IMAGE_LOOKBACK = 40
IMAGE_SAMPLE_STEP = 10
NEXT_FRAME_GAP = 40

VIDEO_BASE64_PATH = os.getenv("VIDEO_BASE64_PATH", "./data/video_base64")

def get_frame_id_list(base64_dict: dict) -> List[str]:
    """返回所有frame id组成的有序列表"""
    # return sorted(base64_dict.keys(), key=lambda x: int(x))
    sorted_ids = sorted(base64_dict.keys(), key=lambda x: int(x))
    return [sorted_ids[i] for i in range(0, len(sorted_ids), NEXT_FRAME_GAP)]

def sample_image_ids(current_frame_id: int) -> List[str]:
    """返回从前20*6帧中每隔4帧取一帧的帧id（5帧）"""
    frame_ids = [
        f"{current_frame_id - FRAME_INTERVAL * (IMAGE_LOOKBACK - i * IMAGE_SAMPLE_STEP):08d}" 
        for i in range(4)
    ]
    return frame_ids

# def run_single_video(video_dir: str, tool_names: List[str]):
def run_single_video(video_dir: str, anno_file: str, tool_names: List[str]):
    video_path = Path(video_dir)
    video_base64_path = Path(VIDEO_BASE64_PATH)
    video_name = os.path.basename(video_path)

    print(f"------ Video: {video_path} starts to infere. ------")

    # === 预加载图像、背景、历史总结 ===
    with open(video_base64_path / f"{video_name}.json", "r") as f:
        base64_images = json.load(f)

    summary = get_or_create_summary(
        excel_path=video_path / anno_file,
        summary_json_path=video_path / "history.json"
    )

    frame_ids = get_frame_id_list(base64_images)

    # === 初始化 Agent ===
    api_url = os.getenv("VLM_API_URL", "http://localhost:8000/generate_json")  # 修改为你的地址
    tool_agents = [ToolAgent(name, api_url) for name in tool_names]
    master_agent = MasterAgent(api_url)

    results = []

    # for fid in tqdm.tqdm(frame_ids, desc=f"Processing {video_dir}"):
    for fid in frame_ids:
        print(f"Frame {fid} starts to infere!")
        
        start_time = time.time()

        current_frame_num = int(fid)
        
        # 图像输入（采样前图像）
        image_ids = sample_image_ids(current_frame_num)
        selected_images = [base64_images.get(f, None) for f in image_ids if base64_images.get(f)]
        if not selected_images:
            print(f"Frame {fid}: No valid image sequence found, skipping.")
            continue

        # 文本输入
        history_text = extract_recent_history(summary, current_frame_num)

        # 调用各个 ToolAgent
        tool_plans = []
        for agent in tool_agents:
            print(f"-----{agent.tool_name} is reasoning!-----")
            agent.receive_input(selected_images, history_text)
            plan = agent.output_action_plan(current_frame_num)
            tool_plans.append(plan)

        # 调用 MasterAgent
        master_agent.receive_context(selected_images, history_text)
        master_agent.receive_action_plans(tool_plans)
        final_plan = master_agent.output_final_plan(current_frame_num)

        results.append({
            "frame_id": fid,
            "tool_plans": tool_plans,
            "final_plan": final_plan
        })

        end_time = time.time()

        used_time = end_time - start_time

        print(f"Cost time: {used_time:.2f} seconds")

    # === 保存结果 ===
    out_path = video_path / "inference_result_cot.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved inference to {out_path}")

if __name__ == "__main__":
    video_folder_path = os.getenv("VIDEO_FOLDER_PATH", "./data/dataset/video_02")
    annotation_file = "SAR Context 1 Long; video2; Frame 4380-10314_v2.xlsx"

    video_path = Path(video_folder_path)

    video_base64_path = Path(VIDEO_BASE64_PATH)

    tool_names = ["Arm Left", "Arm Right", "Needle Holder", "Suction Tool", "Clip Applier", "Catheter", "Suture cutter", "Camera"]

    start_time = time.time()

    run_single_video(video_path, annotation_file, tool_names)

    end_time = time.time()

    used_time = end_time - start_time

    print(f"Total cost time: {used_time:.2f} seconds")



    # start_time = time.time()

    # # === 预加载图像、背景、历史总结 ===
    # with open(video_base64_path / "video_02.json", "r") as f:
    #     base64_images = json.load(f)

    # # To change
    # # background_text = (video_path / "background.txt").read_text()
    # background_text = f"The current surgical scenario is a prostatectomy (prostate removal surgery) in the suturing phase."

    # summary = get_or_create_summary(
    #     excel_path=video_path / annotation_file,
    #     summary_json_path=video_path / "history_v2.json"
    # )

    # frame_ids = get_frame_id_list(base64_images)


    # # === 初始化 Agent ===
    # api_url = "http://localhost:8000/generate_json"
    # tool_agents = [ToolAgent(name, api_url) for name in tool_names]
    # master_agent = MasterAgent(api_url)

    # fid = 6000

    # current_frame_num = int(fid)
    
    # start_time = time.time()

    # # 图像输入（采样前图像）
    # image_ids = sample_image_ids(current_frame_num)
    # selected_images = [base64_images.get(f, None) for f in image_ids if base64_images.get(f)]
    # if not selected_images:
    #     print(f"Frame {fid}: No valid image sequence found, skipping.")
    #     # continue

    # # 文本输入
    # history_text = extract_recent_history(summary, current_frame_num)

    # # 调用各个 ToolAgent
    # tool_plans = []
    # for agent in tool_agents:
    #     print(f"-----{agent.tool_name} is reasoning!-----")
    #     agent.receive_input(selected_images, history_text)
    #     plan = agent.output_action_plan(current_frame_num)
    #     # break
    #     # print(f"{agent}: {plan}\n")
    #     tool_plans.append(plan)
    
    # print(tool_plans)

    # # 调用 MasterAgent
    # print(f"-----Master is reasoning!-----")
    # master_agent.receive_context(selected_images, history_text)
    # master_agent.receive_action_plans(tool_plans)
    # final_plan = master_agent.output_final_plan(current_frame_num)

    # print(final_plan)

    # end_time = time.time()

    # used_time = end_time - start_time

    # print(f"Total cost time: {used_time:.2f} seconds")