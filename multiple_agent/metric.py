import pandas as pd
import os
import json
from collections import defaultdict
from pathlib import Path

def find_excel_file(directory: Path) -> str:
    """返回目录下唯一的 .xlsx 文件名"""
    excel_files = list(directory.glob("*.xlsx"))
    if len(excel_files) != 1:
        raise FileNotFoundError(f"Expected one .xlsx file in {directory}, found {len(excel_files)}")
    return excel_files[0].name

def is_correct(pred: str, gt: str) -> bool:
    """判断单个操作是否正确"""
    if gt in ["idle", "0"] and pred == "0":
        return True
    return pred == gt

def load_ground_truth(excel_path: str) -> dict:
    """
    从Excel读取ground truth，返回结构如下：
    {
        frame_id1: {"tool1": action, "tool2": action, ...},
        frame_id2: {...},
        ...
    }
    """
    df = pd.read_excel(excel_path)
    df.columns = [col.strip() for col in df.columns]
    
    frame_col = "Frame ID"
    ignore_cols = {"remark"}
    
    # 获取工具列（除了frame id和remark）
    tool_names = [col for col in df.columns if col != frame_col and col not in ignore_cols]
    
    ground_truth = {}
    for _, row in df.iterrows():
        frame_id = str(row[frame_col])
        actions = {tool: str(row[tool]).strip() for tool in tool_names}
        ground_truth[frame_id] = actions

    return ground_truth


def evaluate_predictions(gt_dict, inference_data):
    """
    计算各个 tool agent 的准确率 + master agent 的准确率
    """
    # 初始化统计
    correct_tool_counts = defaultdict(int)
    total_tool_counts = defaultdict(int)

    correct_master = 0
    total_master = 0

    for item in inference_data:
        frame_id = str(int(item["frame_id"]))  # 去除前导0，与gt对齐
        if frame_id not in gt_dict:
            continue  # 若ground truth中没有这个frame，则跳过

        gt_actions = gt_dict[frame_id]

        # —— Tool agent 层级比对 ——
        for plan in item["tool_plans"]:
            tool = plan["tool"].strip()
            pred = plan["proposed_action"]
            gt = gt_actions.get(tool)

            if gt is None:
                continue  # 该工具不在GT中，跳过

            total_tool_counts[tool] += 1
            if is_correct(pred, gt):
                correct_tool_counts[tool] += 1

        # —— Master agent 层级比对 ——
        final_plan = item.get("final_plan", {}).get("action plan", {})
        total_master += len(final_plan)
        for tool, pred in final_plan.items():
            gt = gt_actions.get(tool)
            if gt is None:
                continue
            if is_correct(pred, gt):
                correct_master += 1

    # 输出结果
    tool_accuracies = {
        tool: correct_tool_counts[tool] / total_tool_counts[tool]
        for tool in total_tool_counts
    }
    master_accuracy = correct_master / total_master if total_master > 0 else 0.0

    return tool_accuracies, master_accuracy

def batch_run_all_videos(root_dir: str, output_file: str):
    root = Path(root_dir)
    all_video_dirs = [d for d in root.iterdir() if d.is_dir()]

    output = []

    for video_dir in all_video_dirs:
        try:
            print(f"\n\n====== Start metric video: {video_dir.name} ======")

            anno_file = find_excel_file(video_dir)
            # inference_data_path = video_dir / "inference_result.json"
            inference_data_path = video_dir / "inference_result_cot.json"
            ground_truth_excel_path = video_dir / anno_file

            ground_truth_data = load_ground_truth(ground_truth_excel_path)

            with open(inference_data_path) as f:
                inference_data = json.load(f)

            tool_acc, master_acc = evaluate_predictions(ground_truth_data, inference_data)

            current_output= f"{video_dir.name}:\nTool accuracies:\n{tool_acc}\nMaster accuracy:\n{master_acc}\n"

            output.append(current_output)
            
        except Exception as e:
            print(f"Error while processing {video_dir.name}: {e}")

    output_file = root / output_file
    with open(output_file, "w") as f:
        f.write("\n".join(output))


if __name__ == "__main__":

    root_folder = os.getenv("DATASET_ROOT", "./data/dataset")  # 所有子视频文件夹的上级目录
    # output_file = "metric_results_1.txt"
    output_file = "metric_results_cot.txt"
    batch_run_all_videos(root_folder, output_file)

    # video_folder = "/mnt/data/llm_projects/dataset/video_03"

    # video_folder_path = Path(video_folder)

    # inference_data_path = video_folder_path / "inference_result.json"

    # excel_name = find_excel_file(video_folder_path)

    # ground_truth_excel_path = video_folder_path / excel_name

    # ground_truth_data = load_ground_truth(ground_truth_excel_path)

    # with open(inference_data_path) as f:
    #     inference_data = json.load(f)

    # tool_acc, master_acc = evaluate_predictions(ground_truth_data, inference_data)

    # print(f"These are tool accuracies:\n{tool_acc}")

    # print(f"This is master accuracy:\n{master_acc}")


