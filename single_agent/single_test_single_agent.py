import os
import json
from pathlib import Path
from typing import List
import time
import tqdm

from single_agent import SingleAgent

# ===== 基础参数（保持不变或按需调整） =====
FRAME_INTERVAL = 6
HISTORY_WINDOW = 2000
IMAGE_LOOKBACK = 40
IMAGE_SAMPLE_STEP = 10
NEXT_FRAME_GAP = 40

VIDEO_BASE64_PATH = os.getenv("VIDEO_BASE64_PATH", "./data/video_base64")

def get_frame_id_list(base64_dict: dict) -> List[str]:
    """返回抽样后的 frame id 列表"""
    sorted_ids = sorted(base64_dict.keys(), key=lambda x: int(x))
    return [sorted_ids[i] for i in range(0, len(sorted_ids), NEXT_FRAME_GAP)]

def sample_image_ids(current_frame_id: int) -> List[str]:
    """
    返回从前 40 帧里每隔 10 帧取一帧（共4帧）
    对应你在提示里举例的 0,10,20,30（注意这里是以 6 帧/图 的抽帧频率）
    """
    return [
        f"{current_frame_id - FRAME_INTERVAL * (IMAGE_LOOKBACK - i * IMAGE_SAMPLE_STEP):08d}"
        for i in range(4)
    ]

def run_single_video(video_dir: str, anno_file: str):
    """
    单智能体 baseline：一次性预测所有工具动作
    video_dir: 某个视频的目录
    anno_file: 该视频对应的标注 Excel 文件名（用于历史总结）
    """
    from summarization_test import get_or_create_summary, extract_recent_history

    video_path = Path(video_dir)
    video_base64_path = Path(VIDEO_BASE64_PATH)
    video_name = os.path.basename(video_path)

    print(f"------ Video: {video_path} starts to infer. ------")

    # === 预加载图像、历史总结 ===
    with open(video_base64_path / f"{video_name}.json", "r") as f:
        base64_images = json.load(f)

    summary = get_or_create_summary(
        excel_path=video_path / anno_file,
        summary_json_path=video_path / "history.json"
    )

    frame_ids = get_frame_id_list(base64_images)

    # === 初始化单智能体 ===
    single_agent = SingleAgent()  # SingleAgent 内部已配置好百炼 OpenAI 兼容接口与模型名

    results = []

    for fid in tqdm.tqdm(frame_ids, desc=f"Processing {video_dir}"):
        print(f"Frame {fid} starts to infer!")
        start_time = time.time()

        current_frame_num = int(fid)

        # 图像输入（采样前图像）
        image_ids = sample_image_ids(current_frame_num)
        selected_images = [base64_images.get(f, None) for f in image_ids if base64_images.get(f)]
        if not selected_images:
            print(f"Frame {fid}: No valid image sequence found, skipping.")
            continue

        # 文本输入（历史操作窗口）
        history_text = extract_recent_history(summary, current_frame_num)

        # === 单智能体一次性推理所有工具 ===
        single_agent.receive_input(selected_images, history_text)
        full_plan = single_agent.output_action_plan(str(current_frame_num))  # 返回包含 tool_plans 的 JSON

        # 组织与保存当前帧的结果
        results.append({
            "frame_id": fid,
            "tool_plans": full_plan,  # 单 agent 输出的全集
            # 不再有 master 决策，保留字段结构的同时删除 final_plan
        })

        used_time = time.time() - start_time
        print(f"Cost time: {used_time:.2f} seconds")

    # === 保存结果 ===
    out_path = video_path / "inference_result_single_agent.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved inference to {out_path}")
