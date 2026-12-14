import os
from pathlib import Path
import time

from single_test import run_single_video

# === 用户自定义参数 ===
ROOT_DIR = os.getenv("DATASET_ROOT", "./data/dataset")  # 所有子视频文件夹的上级目录
TOOL_NAMES = ["Arm Left", "Arm Right", "Needle Holder", "Suction Tool", "Clip Applier", "Catheter", "Suture cutter", "Camera"]

def find_excel_file(directory: Path) -> str:
    """返回目录下唯一的 .xlsx 文件名"""
    excel_files = list(directory.glob("*.xlsx"))
    if len(excel_files) != 1:
        raise FileNotFoundError(f"Expected one .xlsx file in {directory}, found {len(excel_files)}")
    return excel_files[0].name

def batch_run_all_videos(root_dir: str):
    root = Path(root_dir)
    all_video_dirs = [d for d in root.iterdir() if d.is_dir()]

    total_start_time = time.time()

    for video_dir in all_video_dirs:
        try:
            print(f"\n\n====== Start testing video: {video_dir.name} ======")
            anno_file = find_excel_file(video_dir)
            run_single_video(str(video_dir), anno_file, TOOL_NAMES)
        except Exception as e:
            print(f"Error while processing {video_dir.name}: {e}")

    total_end_time = time.time()
    print(f"\n\nAll videos processed. Total time: {total_end_time - total_start_time:.2f} seconds")

if __name__ == "__main__":
    batch_run_all_videos(ROOT_DIR)
