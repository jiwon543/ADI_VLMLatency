import argparse
import csv
import time
from pathlib import Path
from datetime import datetime

import cv2
import torch
import numpy as np
from PIL import Image as PILImage
from transformers import AutoModelForCausalLM


# ============================================================
# 기본 설정: 기존 ROS 코드 조건과 최대한 맞춤
# ============================================================
MODEL_NAME = "vikhyatk/moondream2"
REVISION = "2025-01-09"

INPUT_SIZE = 384
MAX_TOKENS = 10
WARMUP = 3
NUM_RUNS = 10

PROMPT = "Describe the road scene ahead in one short sentence."


# ============================================================
# 경로 설정
# ============================================================
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE_PATH = PROJECT_ROOT / "frames" / "test_02.jpg"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"


def cuda_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def read_image_cv2_safe(path: Path):
    """
    Windows 한글 경로에서도 비교적 안전하게 읽기 위한 방식.
    cv2.imread 대신 np.fromfile + cv2.imdecode 사용.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"\n[ERROR] 이미지 파일이 없음: {path}\n"
            f"해결 방법 1) {PROJECT_ROOT / 'frames'} 폴더 만들고 test.jpg 넣기\n"
            f"해결 방법 2) --image 옵션으로 이미지 경로 직접 지정\n"
        )

    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if bgr is None:
        raise RuntimeError(f"cv2.imdecode failed: {path}")

    return bgr


def load_image_ros_style(path: Path, input_size: int):
    """
    기존 ROS 코드와 동일한 전처리 흐름:
    BGR 이미지 로드 -> 384x384 resize -> RGB 변환 -> PIL 변환

    decode_resize_ms는 참고용이고,
    VLM inference latency에는 포함하지 않음.
    """
    t0 = time.perf_counter()

    bgr = read_image_cv2_safe(path)
    original_bgr = bgr.copy()

    if input_size > 0:
        bgr_model = cv2.resize(bgr, (input_size, input_size))
    else:
        bgr_model = bgr

    rgb = cv2.cvtColor(bgr_model, cv2.COLOR_BGR2RGB)
    pil_img = PILImage.fromarray(rgb)

    t1 = time.perf_counter()
    decode_resize_ms = (t1 - t0) * 1000.0

    return original_bgr, pil_img, decode_resize_ms


def load_model():
    kwargs = {
        "trust_remote_code": True,
        "revision": REVISION,
    }

    if torch.cuda.is_available():
        kwargs["device_map"] = {"": "cuda"}
        kwargs["torch_dtype"] = torch.float16

    print("\n========== Loading Moondream2 ==========")
    print("model   :", MODEL_NAME)
    print("revision:", REVISION)

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, **kwargs)
    model.eval()

    try:
        p = next(model.parameters())
        print("model dtype/device:", p.dtype, p.device)
    except Exception:
        pass

    return model


def run_once(model, pil_img, prompt, settings):
    """
    VLM 추론 시간만 측정:
    encode_image + query
    """
    cuda_sync()

    with torch.inference_mode():
        t0 = time.perf_counter()

        encoded = model.encode_image(pil_img)
        cuda_sync()
        t1 = time.perf_counter()

        result = model.query(encoded, prompt, settings=settings)
        cuda_sync()
        t2 = time.perf_counter()

    encode_ms = (t1 - t0) * 1000.0
    query_ms = (t2 - t1) * 1000.0
    vlm_ms = encode_ms + query_ms

    answer = result["answer"].strip()

    return encode_ms, query_ms, vlm_ms, answer


def save_csv(rows, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"moondream_vlm_latency_{now}.csv"

    fieldnames = [
        "idx",
        "encode_image_ms",
        "query_ms",
        "vlm_inference_ms",
        "answer",
        "model",
        "revision",
        "input_size",
        "max_tokens",
        "prompt",
    ]

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return csv_path


def print_summary(latencies):
    arr = np.array(latencies, dtype=np.float32)

    print("\n========== Summary ==========")
    print(f"count             : {len(arr)}")
    print(f"mean              : {arr.mean():.2f} ms")
    print(f"std               : {arr.std():.2f} ms")
    print(f"min               : {arr.min():.2f} ms")
    print(f"p50               : {np.percentile(arr, 50):.2f} ms")
    print(f"p90               : {np.percentile(arr, 90):.2f} ms")
    print(f"p95               : {np.percentile(arr, 95):.2f} ms")
    print(f"p99               : {np.percentile(arr, 99):.2f} ms")
    print(f"max               : {arr.max():.2f} ms")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image",
        type=str,
        default=str(DEFAULT_IMAGE_PATH),
        help="Input image path. Default: frames/test.jpg",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=NUM_RUNS,
        help="Number of measured inference runs.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=WARMUP,
        help="Number of warm-up runs.",
    )
    parser.add_argument(
        "--input_size",
        type=int,
        default=INPUT_SIZE,
        help="Resize image to input_size x input_size.",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=MAX_TOKENS,
        help="Maximum generated tokens.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="CSV output directory.",
    )

    args = parser.parse_args()

    image_path = Path(args.image).resolve()
    output_dir = Path(args.output_dir).resolve()

    print("========== Environment Check ==========")
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    print("gpu:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    print("image path:", image_path)

    model = load_model()

    _, pil_img, decode_resize_ms = load_image_ros_style(image_path, args.input_size)

    settings = {
        "max_tokens": args.max_tokens,
        "variant": None,
    }

    print("\n========== Image Preprocess ==========")
    print(f"input_size       : {args.input_size} x {args.input_size}")
    print(f"decode_resize_ms : {decode_resize_ms:.2f} ms")
    print("※ decode_resize_ms는 참고용이며 VLM inference latency에 포함하지 않음.")

    print("\n========== Warm-up ==========")
    for i in range(args.warmup):
        encode_ms, query_ms, vlm_ms, answer = run_once(model, pil_img, PROMPT, settings)
        print(
            f"warmup {i + 1:02d}/{args.warmup} | "
            f"encode={encode_ms:.2f} ms | "
            f"query={query_ms:.2f} ms | "
            f"vlm={vlm_ms:.2f} ms | "
            f"answer={answer}"
        )

    print("\n========== Inference Loop ==========")
    rows = []
    latencies = []

    for i in range(args.runs):
        encode_ms, query_ms, vlm_ms, answer = run_once(model, pil_img, PROMPT, settings)

        latencies.append(vlm_ms)

        row = {
            "idx": i + 1,
            "encode_image_ms": encode_ms,
            "query_ms": query_ms,
            "vlm_inference_ms": vlm_ms,
            "answer": answer,
            "model": MODEL_NAME,
            "revision": REVISION,
            "input_size": args.input_size,
            "max_tokens": args.max_tokens,
            "prompt": PROMPT,
        }
        rows.append(row)

        print(
            f"[{i + 1:03d}] "
            f"encode={encode_ms:.2f} ms | "
            f"query={query_ms:.2f} ms | "
            f"vlm={vlm_ms:.2f} ms | "
            f"answer={answer}"
        )

    print_summary(latencies)

    csv_path = save_csv(rows, output_dir)
    print("\n========== Saved ==========")
    print("csv:", csv_path)


if __name__ == "__main__":
    main()