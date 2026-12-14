# Surgical Tool Dialogue: Multi-Agent MLLM Architecture for Robotic-Assisted Surgery

This repository contains the core implementation for our ICBIR 2025 paper published in *Procedia Computer Science*:

> **Surgical Action Collaboration Through Multimodal Large Language Model-Driven Surgical Tool Dialogue in Robotic Assisted Surgery**  
> Mengya Xu, **Xinrui Xie**, Hongliang Ren\*  
> *Procedia Computer Science*, Vol. 271, pp. 336–342, Nov. 2025 (*Proceedings of the 2025 International Conference on Biomimetic Intelligence and Robotics, ICBIR 2025*).

---

## Overview

In robotic-assisted surgery (such as suturing during robot-assisted radical prostatectomy), multiple surgical instruments must coordinate in real time (e.g., needle handover, tissue retraction, suturing, and endoscopic camera control). Monolithic single-agent MLLM pipelines struggle to resolve inter-instrument dependencies and conflicts.

We implement a **decentralized-planning, centralized-arbitration multi-agent MLLM architecture**:

1. **Multimodal Input Pipeline**:
   - **Historical Surgical Images**: 4-second temporal window sampled at fixed intervals and base64-encoded for HTTP transport.
   - **Historical Action Summarization**: Structured JSON timeline of preceding surgical actions per instrument (`summarization_test.py`).
   - **Role-Specific Goal-Oriented Prompts**: Domain knowledge of prostatectomy suturing, tool functions, and 20 fine-grained collaborative actions across 8 surgical tools.
2. **Distributed Tool Agents (`tool_agent.py`, `tool_agent_cot.py`)**:
   - 8 specialized agents (one per instrument: Arm Left, Arm Right, Needle Holder, Suction Tool, Clip Applier, Catheter, Suture Cutter, Camera) independently propose next actions and explicit inter-tool cooperation requests.
3. **Central Master Arbitrator (`master_agent.py`, `master_agent_cot.py`)**:
   - Aggregates all tool proposals and cooperation requests, resolves conflicts via two-phase Zero-shot Chain-of-Thought (CoT) reasoning, and outputs a unified JSON action plan.
4. **Cloud GPU Serving Backend (`api_server_json_base64.py`)**:
   - FastAPI + Uvicorn inference server hosting **Qwen2.5-VL-7B-Instruct** (`bfloat16`, `flash_attention_2`) on a single 24 GB VRAM GPU (NVIDIA A10), exposing a `/generate_json` endpoint for concurrent multi-agent queries.

---

## Experimental Results (SAR-RARP50-SAC Benchmark)

Evaluated across 15 consultant-level surgical videos (6,000–10,000 annotated frames each, 20 collaborative action categories across 8 tools):

| Architecture | Backbone | Overall Action Accuracy |
| :--- | :--- | :---: |
| Single-Agent Baseline (`single_agent/`) | Qwen2.5-VL-7B | 33.62% |
| Multi-Agent w/o CoT (`multiple_agent/`) | Qwen2.5-VL-7B | 48.08% |
| **Multi-Agent w/ CoT (`multiple_agent/`)** | **Qwen2.5-VL-7B** | **55.44%** |

---

## Repository Structure

```text
.
├── multiple_agent/
│   ├── api_server_json_base64.py   # FastAPI + Qwen2.5-VL-7B multimodal inference server
│   ├── tool_agent.py               # Instrument-specific Tool Agent (standard)
│   ├── tool_agent_cot.py           # Instrument-specific Tool Agent (CoT variant)
│   ├── master_agent.py             # Master Arbitrator Agent (without CoT)
│   ├── master_agent_cot.py         # Master Arbitrator Agent (two-phase Zero-shot CoT)
│   ├── summarization_test.py       # Historical action timeline JSON generator
│   ├── single_test.py              # Single-video end-to-end multi-agent runner
│   ├── batch_test.py               # Multi-video batch inference orchestrator
│   └── metric.py                   # Per-tool and master-level accuracy evaluation
├── single_agent/
│   ├── single_agent.py             # Monolithic single-agent VLM baseline
│   └── single_test_single_agent.py # Single-agent batch runner
├── requirements.txt
└── README.md
```

> **Note on Dataset**: Clinical surgical video frames and the `SAR-RARP50-SAC` Excel annotations are excluded from this repository in accordance with clinical data governance and original SAR-RARP50 licensing.

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the Local / Cloud FastAPI VLM Server
```bash
export MODEL_PATH="Qwen/Qwen2.5-VL-7B-Instruct"  # or local checkpoint directory
python multiple_agent/api_server_json_base64.py
```

### 3. Run Multi-Agent Inference & Evaluation
```bash
export DATASET_ROOT="./data/dataset"
export VIDEO_BASE64_PATH="./data/video_base64"
export VLM_API_URL="http://localhost:8000/generate_json"

python multiple_agent/batch_test.py
python multiple_agent/metric.py
```

### 4. Run Single-Agent Baseline (Optional)
```bash
export DASHSCOPE_API_KEY="<your-api-key>"
export VIDEO_BASE64_PATH="./data/video_base64"
python single_agent/single_test_single_agent.py
```

---

## Citation

```bibtex
@article{xu2025surgical,
  title   = {Surgical Action Collaboration Through Multimodal Large Language Model-Driven Surgical Tool Dialogue in Robotic Assisted Surgery},
  author  = {Xu, Mengya and Xie, Xinrui and Ren, Hongliang},
  journal = {Procedia Computer Science},
  volume  = {271},
  pages   = {336--342},
  year    = {2025},
  publisher = {Elsevier}
}
```
