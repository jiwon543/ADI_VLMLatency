#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
vlm_latency_profiler.py

Moondream2 추론 latency를 encode / decode 구간으로 분리 측정.

목적:
  1. encode_time이 이미지 내용과 무관하게 일정한지 확인 (ViT 구조 검증)
  2. decode_time이 생성 토큰 수에 비례하는지 확인 (bimodal 원인 규명)

주의:
  - 이 스크립트는 latency 측정 전용. attention hook 없음.
  - attention 시각화 스크립트(SDPA hook 사용)와 절대 혼용 금지.
  - encode/decode 분리 측정을 위해 각 구간 끝에 cuda_sync() 호출.
"""

import csv
import math
import random
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import torch
import numpy as np
from PIL import Image as PILImage
from transformers import AutoModelForCausalLM


# ============================================================
# CONFIG — 여기만 수정
# ============================================================
MODEL_NAME = "vikhyatk/moondream2"
REVISION = "2025-01-09"

INPUT_SIZE = 384

# ROS logger와 동일하게 맞출 것 (비교하려면)
MAX_TOKENS = 50

# decode 변동을 재현하려면 서술형 prompt가 적합.
# "Answer only one word"류는 항상 1토큰이라 변동이 안 보임.
PROMPT = "Describe the road scene ahead in one short sentence."

# warmup: 첫 호출 CUDA 커널 컴파일/캐시 효과 제거
WARMUP_COUNT = 3

# 각 이미지를 몇 번 반복 측정할지 (같은 입력의 측정 분산 확인용)
REPEAT_PER_IMAGE = 5

# 클래스별 샘플 수 (None이면 폴더 내 전체 이미지 사용)
SAMPLES_PER_CLASS = None
RANDOM_SEED = 42

CLASS_FOLDERS = ["cone", "crosswalk", "obstacle"]

# encode/decode 분리 측정엔 필수
SYNC_CUDA = True


# ============================================================
# PATH
# 현재 파일 위치: ADI_VLMLatency/eval/vlm_latency_profiler.py
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[1]

FRAMES_DIR = PROJECT_ROOT / "frames"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "latency_profile"


# ============================================================
# Utils
# ============================================================
def cuda_sync():
    if SYNC_CUDA and torch.cuda.is_available():
        torch.cuda.synchronize()


def read_image_cv2_safe(path: Path):
    """Windows 한글 경로 대응."""
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if bgr is None:
        raise RuntimeError(f"cv2.imdecode failed: {path}")

    return bgr


def preprocess_image(path: Path, input_size: int):
    """이미지 로드 + resize. decode/resize 시간도 측정."""
    t0 = time.perf_counter()

    bgr = read_image_cv2_safe(path)

    if input_size > 0:
        bgr = cv2.resize(bgr, (input_size, input_size))

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil_img = PILImage.fromarray(rgb)

    t1 = time.perf_counter()
    decode_resize_ms = (t1 - t0) * 1000.0

    return pil_img, decode_resize_ms


def load_model():
    kwargs = {"trust_remote_code": True, "revision": REVISION}

    if torch.cuda.is_available():
        kwargs["device_map"] = {"": "cuda"}
        kwargs["torch_dtype"] = torch.float16

    print("========== Loading Moondream2 ==========")
    print(f"  model    : {MODEL_NAME}")
    print(f"  revision : {REVISION}")

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **kwargs)
    model.eval()

    try:
        p = next(model.parameters())
        print(f"  dtype    : {p.dtype}")
        print(f"  device   : {p.device}")
    except Exception:
        pass

    return model


def load_tokenizer(model):
    """
    생성 토큰 수 카운팅용 tokenizer 확보.
    1) model.tokenizer 시도
    2) AutoTokenizer 시도
    3) 실패 시 None (단어 수로 근사)
    """
    tok = getattr(model, "tokenizer", None)
    if tok is not None:
        print("  tokenizer: model.tokenizer 사용")
        return tok

    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            MODEL_NAME, revision=REVISION, trust_remote_code=True,
        )
        print("  tokenizer: AutoTokenizer 로드")
        return tok
    except Exception as e:
        print(f"  [WARN] tokenizer 로드 실패, 단어 수로 근사: {e}")
        return None


def count_tokens(tokenizer, text: str) -> int:
    if tokenizer is None:
        return len(text.split())
    try:
        return len(tokenizer.encode(text))
    except Exception:
        return len(text.split())


def warmup(model):
    if WARMUP_COUNT <= 0:
        return

    dummy = PILImage.new("RGB", (INPUT_SIZE, INPUT_SIZE), (128, 128, 128))
    settings = {"max_tokens": MAX_TOKENS, "variant": None}

    print(f"\n========== Warmup ({WARMUP_COUNT}) ==========")
    for i in range(WARMUP_COUNT):
        cuda_sync()
        with torch.inference_mode():
            enc = model.encode_image(dummy)
            _ = model.query(enc, PROMPT, settings=settings)
        cuda_sync()
        print(f"  warmup {i + 1}/{WARMUP_COUNT} done")


def list_images(folder: Path):
    files = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
        files.extend(folder.glob(ext))
    return sorted(files)


def sample_images(frames_dir: Path):
    random.seed(RANDOM_SEED)
    selected = {}

    for cls in CLASS_FOLDERS:
        folder = frames_dir / cls
        images = list_images(folder)

        if not images:
            print(f"  [WARN] no images in {folder}")
            selected[cls] = []
            continue

        if SAMPLES_PER_CLASS is None:
            selected[cls] = images
        else:
            k = min(SAMPLES_PER_CLASS, len(images))
            selected[cls] = random.sample(images, k)

    return selected


# ============================================================
# 측정
# ============================================================
def measure_once(model, tokenizer, pil_img):
    """
    한 이미지에 대해 encode / decode 분리 측정.

    Returns:
        dict with encode_ms, decode_ms, answer, num_tokens
    """
    settings = {"max_tokens": MAX_TOKENS, "variant": None}

    # ── encode ──
    cuda_sync()
    t_enc_0 = time.perf_counter()
    with torch.inference_mode():
        encoded = model.encode_image(pil_img)
    cuda_sync()  # encode가 GPU에서 끝날 때까지 대기
    t_enc_1 = time.perf_counter()

    # ── decode (query) ──
    t_dec_0 = time.perf_counter()
    with torch.inference_mode():
        result = model.query(encoded, PROMPT, settings=settings)
    cuda_sync()
    t_dec_1 = time.perf_counter()

    encode_ms = (t_enc_1 - t_enc_0) * 1000.0
    decode_ms = (t_dec_1 - t_dec_0) * 1000.0

    answer = result["answer"].strip()
    num_tokens = count_tokens(tokenizer, answer)

    return {
        "encode_ms": encode_ms,
        "decode_ms": decode_ms,
        "answer": answer,
        "num_tokens": num_tokens,
    }


def profile_image(model, tokenizer, image_path, class_name):
    """한 이미지를 REPEAT_PER_IMAGE번 반복 측정."""
    print(f"\n{'=' * 60}")
    print(f"[PROFILE] class={class_name} | image={image_path.name}")

    pil_img, decode_resize_ms = preprocess_image(image_path, INPUT_SIZE)

    rows = []

    for rep in range(REPEAT_PER_IMAGE):
        m = measure_once(model, tokenizer, pil_img)

        total_ms = m["encode_ms"] + m["decode_ms"]

        rows.append({
            "class_name": class_name,
            "image": image_path.name,
            "repeat_idx": rep,
            "decode_resize_ms": round(decode_resize_ms, 2),
            "encode_ms": round(m["encode_ms"], 2),
            "decode_ms": round(m["decode_ms"], 2),
            "total_inference_ms": round(total_ms, 2),
            "num_tokens": m["num_tokens"],
            "answer": m["answer"],
            "prompt": PROMPT,
            "max_tokens": MAX_TOKENS,
            "input_size": INPUT_SIZE,
            "model": MODEL_NAME,
            "revision": REVISION,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        })

        print(f"  rep {rep}: encode={m['encode_ms']:7.1f} | "
              f"decode={m['decode_ms']:7.1f} | "
              f"tokens={m['num_tokens']:2d} | "
              f"ans={m['answer'][:40]}")

    return rows


# ============================================================
# 분석
# ============================================================
def analyze(rows):
    """측정 결과 통계 및 가설 검증."""
    if not rows:
        return

    encode = np.array([r["encode_ms"] for r in rows])
    decode = np.array([r["decode_ms"] for r in rows])
    tokens = np.array([r["num_tokens"] for r in rows])
    total = np.array([r["total_inference_ms"] for r in rows])

    def stats(name, arr):
        cv = (arr.std() / arr.mean() * 100) if arr.mean() > 0 else 0.0
        print(f"  {name:8s}: mean={arr.mean():7.1f}  std={arr.std():6.1f}  "
              f"min={arr.min():7.1f}  max={arr.max():7.1f}  CV={cv:5.1f}%")

    print(f"\n========== Latency Statistics (n={len(rows)}) ==========")
    stats("encode", encode)
    stats("decode", decode)
    stats("total", total)

    print(f"\n========== 가설 검증 ==========")

    # 가설 1: encode는 내용 무관 → CV 작음
    encode_cv = (encode.std() / encode.mean() * 100) if encode.mean() > 0 else 0.0
    print(f"  [가설1] encode time이 내용 무관하게 일정한가?")
    print(f"          encode CV = {encode_cv:.1f}% "
          f"({'YES, 일정함' if encode_cv < 10 else '변동 있음 → 추가 조사 필요'})")

    # 가설 2: decode는 토큰 수에 비례 → 상관계수 높음
    print(f"  [가설2] decode time이 생성 토큰 수에 비례하는가?")
    if len(set(tokens.tolist())) > 1:
        corr = np.corrcoef(decode, tokens)[0, 1]
        print(f"          corr(decode_ms, num_tokens) = {corr:.3f} "
              f"({'YES, 강한 상관' if corr > 0.7 else '약한 상관 → 다른 요인 존재'})")

        # 토큰당 평균 시간
        unique_tokens = sorted(set(tokens.tolist()))
        print(f"          토큰 수별 평균 decode_ms:")
        for t in unique_tokens:
            mask = tokens == t
            print(f"            {t:2d} tokens: {decode[mask].mean():7.1f} ms "
                  f"(n={mask.sum()})")
    else:
        print(f"          토큰 수가 모두 동일({tokens[0]}) → "
              f"변동 확인 불가. prompt를 더 다양한 답이 나오게 바꿔볼 것.")


# ============================================================
# 저장
# ============================================================
def save_csv(rows, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "latency_profile.csv"

    fieldnames = [
        "class_name", "image", "repeat_idx",
        "decode_resize_ms", "encode_ms", "decode_ms", "total_inference_ms",
        "num_tokens", "answer",
        "prompt", "max_tokens", "input_size",
        "model", "revision", "gpu",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return csv_path


# ============================================================
# main
# ============================================================
def main():
    frames_dir = FRAMES_DIR.resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (OUTPUT_ROOT / f"run_{timestamp}").resolve()

    print("========== Environment ==========")
    print(f"  project root  : {PROJECT_ROOT}")
    print(f"  frames dir    : {frames_dir}")
    print(f"  output dir    : {output_dir}")
    print(f"  torch         : {torch.__version__}")
    print(f"  cuda          : {torch.cuda.is_available()}")
    print(f"  gpu           : "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"  input_size    : {INPUT_SIZE}")
    print(f"  max_tokens    : {MAX_TOKENS}")
    print(f"  warmup        : {WARMUP_COUNT}")
    print(f"  repeat/image  : {REPEAT_PER_IMAGE}")
    print(f"  samples/class : {SAMPLES_PER_CLASS}")
    print(f"  sync_cuda     : {SYNC_CUDA}")
    print(f"  prompt        : {PROMPT}")

    selected = sample_images(frames_dir)

    print("\n========== Selected Images ==========")
    for cls, files in selected.items():
        print(f"  [{cls}] {len(files)} images")

    model = load_model()
    tokenizer = load_tokenizer(model)
    warmup(model)

    all_rows = []

    for cls, files in selected.items():
        for path in files:
            rows = profile_image(model, tokenizer, path, cls)
            all_rows.extend(rows)

    if all_rows:
        csv_path = save_csv(all_rows, output_dir)
        analyze(all_rows)
        print(f"\n========== Done ==========")
        print(f"  csv: {csv_path}")
    else:
        print("\n측정된 이미지가 없습니다. frames 폴더 확인.")


if __name__ == "__main__":
    main()