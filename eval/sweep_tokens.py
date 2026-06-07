#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sweep_tokens.py — VLM 속도-정확도 trade-off 곡선용 max_tokens 스윕.

vlm_latency_profiler.py 와 같은 측정 방식(encode/decode 분리, GPU-sync)을 쓰되,
한 이미지를 여러 max_tokens 캡으로 추론해 곡선의 점들을 만든다.

효율: 이미지당 encode_image 는 1회만 하고 모든 캡이 공유(encode 는 캡 무관 상수).
      각 캡은 query(decode)만 다시 돈다.

출력 (캡마다 별도 폴더 = '한 세팅 = 한 점' 규약):
  outputs/token_sweep/run_<ts>/<prompt>/cap_<NN>/latency_profile.csv
  → 그대로 tradeoff_eval/plot_pareto.py 에 글롭으로 넘기면 곡선이 됨:
      python3 plot_pareto.py '.../run_<ts>/baseline/cap_*/latency_profile.csv'

정확도는 greedy라 결정적 → REPEAT_PER_CAP=1 로 충분(속도 p95 는 클래스×이미지 분포로 확보).
"""

import csv
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import torch
import numpy as np
from PIL import Image as PILImage
from transformers import AutoModelForCausalLM


# ============================================================
# CONFIG
# ============================================================
MODEL_NAME = "vikhyatk/moondream2"
REVISION = "2025-01-09"
INPUT_SIZE = 384

# 스윕할 캡들: 무릎 구간(2~24) 촘촘히 + plateau 확인용 30,50
CAPS = list(range(2, 25)) + [30, 50]

# 프롬프트 집합 (곡선 = 프롬프트마다 하나). 곡선을 '위/아래'로 옮기는 손잡이.
PROMPTS = {
    # 자유 문장 → 정확하나 김 (기존 운영 prompt 계열)
    "baseline": "Describe the road scene ahead in one short sentence.",
    # 라벨 강제 → 빠르나 헛소리↑ (정답 단어를 앞에 박게 유도)
    "strict": ("What is the single most important thing on the road ahead? "
               "Answer with one word: cone, obstacle, or clear."),
}

CLASS_FOLDERS = ["cone", "obstacle", "crosswalk"]
SAMPLES_PER_CLASS = None          # None=전체
REPEAT_PER_CAP = 1                # 정확도 결정적 → 1. 속도 분포는 이미지들로 확보
WARMUP_COUNT = 3
SYNC_CUDA = True

# ── 환경변수 오버라이드 (스모크/부분실행용) ──
#   SWEEP_SAMPLES=1  : 클래스당 이미지 수
#   SWEEP_CAPS=2,8,16: 캡 목록
#   SWEEP_PROMPTS=baseline : 프롬프트 부분집합(쉼표구분)
if os.environ.get("SWEEP_SAMPLES"):
    SAMPLES_PER_CLASS = int(os.environ["SWEEP_SAMPLES"])
if os.environ.get("SWEEP_CAPS"):
    CAPS = [int(x) for x in os.environ["SWEEP_CAPS"].split(",")]
if os.environ.get("SWEEP_PROMPTS"):
    _keep = os.environ["SWEEP_PROMPTS"].split(",")
    PROMPTS = {k: v for k, v in PROMPTS.items() if k in _keep}


# ============================================================
# PATHS
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRAMES_DIR = PROJECT_ROOT / "frames"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "token_sweep"


def cuda_sync():
    if SYNC_CUDA and torch.cuda.is_available():
        torch.cuda.synchronize()


def read_image_cv2_safe(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)   # 한글경로 대응
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"cv2.imdecode failed: {path}")
    return bgr


def preprocess_image(path: Path):
    bgr = read_image_cv2_safe(path)
    if INPUT_SIZE > 0:
        bgr = cv2.resize(bgr, (INPUT_SIZE, INPUT_SIZE))
    return PILImage.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def load_model():
    kwargs = {"trust_remote_code": True, "revision": REVISION}
    if torch.cuda.is_available():
        kwargs["device_map"] = {"": "cuda"}
        kwargs["torch_dtype"] = torch.float16
    print(f"[Init] {MODEL_NAME} rev={REVISION} cuda={torch.cuda.is_available()}")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **kwargs)
    model.eval()
    return model


def load_tokenizer(model):
    tok = getattr(model, "tokenizer", None)
    if tok is not None:
        return tok
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(MODEL_NAME, revision=REVISION,
                                             trust_remote_code=True)
    except Exception:
        return None


def count_tokens(tok, text):
    if tok is None:
        return len(text.split())
    try:
        return len(tok.encode(text))
    except Exception:
        return len(text.split())


def list_images(folder: Path):
    files = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
        files.extend(folder.glob(ext))
    return sorted(files)


def warmup(model, prompt):
    if WARMUP_COUNT <= 0:
        return
    dummy = PILImage.new("RGB", (INPUT_SIZE, INPUT_SIZE), (128, 128, 128))
    for _ in range(WARMUP_COUNT):
        cuda_sync()
        with torch.inference_mode():
            enc = model.encode_image(dummy)
            model.query(enc, prompt, settings={"max_tokens": max(CAPS)})
        cuda_sync()


def measure(model, tok, encoded, prompt, cap, encode_ms):
    """이미 encode 된 입력으로 cap 만큼 decode. encode_ms 는 공유값."""
    cuda_sync()
    t0 = time.perf_counter()
    with torch.inference_mode():
        result = model.query(encoded, prompt, settings={"max_tokens": cap})
    cuda_sync()
    decode_ms = (time.perf_counter() - t0) * 1000.0
    ans = result["answer"].strip()
    return {
        "encode_ms": round(encode_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "total_inference_ms": round(encode_ms + decode_ms, 2),
        "num_tokens": count_tokens(tok, ans),
        "answer": ans,
    }


FIELDS = ["class_name", "image", "repeat_idx", "encode_ms", "decode_ms",
          "total_inference_ms", "num_tokens", "answer", "prompt",
          "max_tokens", "input_size", "model", "revision", "gpu"]


def main():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = OUTPUT_ROOT / f"run_{ts}"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    images = {c: list_images(FRAMES_DIR / c) for c in CLASS_FOLDERS}
    if SAMPLES_PER_CLASS:
        images = {c: v[:SAMPLES_PER_CLASS] for c, v in images.items()}
    n_img = sum(len(v) for v in images.values())
    print(f"[Plan] prompts={list(PROMPTS)} caps={CAPS}")
    print(f"[Plan] images={n_img} → 추론 {len(PROMPTS)*len(CAPS)*n_img*REPEAT_PER_CAP}회")

    model = load_model()
    tok = load_tokenizer(model)

    for pname, prompt in PROMPTS.items():
        print(f"\n########## prompt='{pname}' ##########")
        warmup(model, prompt)

        # 캡별 행 버퍼
        rows_by_cap = {cap: [] for cap in CAPS}

        for cls, files in images.items():
            for path in files:
                pil = preprocess_image(path)

                # encode 1회 (캡 공유)
                cuda_sync()
                te = time.perf_counter()
                with torch.inference_mode():
                    encoded = model.encode_image(pil)
                cuda_sync()
                encode_ms = (time.perf_counter() - te) * 1000.0

                for cap in CAPS:
                    for rep in range(REPEAT_PER_CAP):
                        m = measure(model, tok, encoded, prompt, cap, encode_ms)
                        rows_by_cap[cap].append({
                            "class_name": cls, "image": path.name, "repeat_idx": rep,
                            "prompt": prompt, "max_tokens": cap, "input_size": INPUT_SIZE,
                            "model": MODEL_NAME, "revision": REVISION, "gpu": gpu, **m,
                        })
                print(f"  [{pname}] {cls}/{path.name} done ({len(CAPS)} caps)")

        # 캡마다 별도 CSV (한 세팅 = 한 점)
        for cap in CAPS:
            d = out_root / pname / f"cap_{cap:02d}"
            d.mkdir(parents=True, exist_ok=True)
            with open(d / "latency_profile.csv", "w", newline="",
                      encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows_by_cap[cap])
        print(f"  [{pname}] saved → {out_root / pname}")

    print(f"\n[Done] {out_root}")
    print("곡선 그리기:")
    for pname in PROMPTS:
        print(f"  python3 plot_pareto.py '{out_root / pname}/cap_*/latency_profile.csv'")


if __name__ == "__main__":
    main()
