import pandas as pd
import json
import os
from pathlib import Path

def summarize_operations(data):
    summary = []
    for column in ["Arm Left", "Arm Right", "Needle Holder", "Suction Tool", "Clip Applier", "Catheter", "Suture cutter", "Camera"]:
        operations = []
        current_op = None
        start_frame = None

        for _, row in data.iterrows():
            if row[column] != current_op:
                if current_op is not None and start_frame is not None:
                    operations.append({
                        "instrument": column,
                        "action": current_op,
                        "start_frame": start_frame,
                        "end_frame": row["Frame ID"] - 6
                    })
                current_op = row[column]
                start_frame = row["Frame ID"]
        
        # Handle the last operation
        if current_op is not None and start_frame is not None:
            operations.append({
                "instrument": column,
                "action": current_op,
                "start_frame": start_frame,
                "end_frame": int(data['Frame ID'].iloc[-1])
            })
        
        summary.extend(operations)

    # Sort by start_frame
    summary = sorted(summary, key=lambda x: x["start_frame"])
    return summary

def get_or_create_summary(excel_path: Path, summary_json_path: Path):
    if summary_json_path.exists():
        print('The history summary file existes.')
        with open(summary_json_path, 'r') as f:
            return json.load(f)
    else:
        df = pd.read_excel(excel_path)
        summary = summarize_operations(df)
        with open(summary_json_path, 'w') as f:
            json.dump(summary, f, indent=2)
        return summary

def extract_recent_history(summary: list, current_frame_id: int, window: int = 2000) -> str:
    recent = []
    start_range = current_frame_id - window
    for entry in summary:
        if entry["end_frame"] < start_range:
            continue
        if entry["start_frame"] >= current_frame_id:
            break

        # if operation continues after current_frame_id, do not show its end frame
        if entry["start_frame"] < current_frame_id <= entry["end_frame"]:
            end = '?'
        else:
            end = entry['end_frame']

        text = f"Instrument: {entry['instrument']}, Action: {entry['action']}, Start_frame: {entry['start_frame']}, End_frame: {end}"
        # text = f"{entry}"
        recent.append(text)
        # recent.append(entry)
    return "\n".join(recent)

if __name__ == "__main__":
    file_path = Path(os.getenv("ANNO_EXCEL_PATH", "./data/dataset/video_02/annotations.xlsx"))
    json_path = Path(os.getenv("HISTORY_JSON_PATH", "./data/dataset/video_02/history.json"))
    summary_content = get_or_create_summary(file_path, json_path)
    recent_history = extract_recent_history(summary_content, 6000)
    # for i in recent_history:
    #     print(i)

    print(recent_history)
    # print(summary_content)