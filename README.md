# ADI\_VLMLatency

`adi_ws`(LIMO 송도 데모)에서 쓰는 경량 VLM **Moondream2**의 **추론 지연시간(latency)** 을
측정하고, max\_tokens 캡에 따른 **지연시간–정확도 trade-off(Pareto) 곡선**을 뽑는 평가 도구.

- encode(이미지 인코딩) / decode(텍스트 생성) 지연시간을 **분리 측정** (GPU-sync 기준).
- 노트북(GPU 1대)에서 `git pull` → 의존성 설치 → 스크립트 실행만으로 결과 재현.
- 측정 대상 모델: `vikhyatk/moondream2` rev `2025-01-09`, FP16, greedy.

> 원본은 PyCharm `Moondream` 프로젝트(측정 스크립트) + `adi_ws/.../tradeoff_eval`(채점/플롯)에
> 흩어져 있던 것을 노트북에서 바로 돌도록 하나로 합친 것.

---

## 1. 설치

GPU(CUDA) 있는 머신 권장. 첫 실행 시 Moondream2 가중치를 HuggingFace에서 자동 다운로드한다(수 GB, 수십 초~수 분).
PyCharm 등 특정 IDE는 필요 없다 — 순수 파이썬 + 터미널로 실행한다.

**우분투 사전 준비** (한 번만):
```bash
sudo apt install python3-venv   # venv 패키지 없을 때
sudo apt install libgl1         # opencv가 libGL 못 찾는다는 에러가 날 때
sudo apt install libvips42      # pyvips(모델 이미지 크롭) 의존성
```

```bash
git clone https://github.com/jiwon543/ADI_VLMLatency.git
cd ADI_VLMLatency

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install einops              # transformers가 동적으로 요구하는 패키지 (requirements에 미포함)
```

> `requirements.txt`의 `torch`는 CPU 빌드가 깔릴 수 있다. CUDA GPU를 쓰려면
> [pytorch.org](https://pytorch.org/get-started/locally/)의 CUDA 빌드 명령으로 `torch`를 먼저 설치할 것.
> GPU 미사용 시에도 동작하지만(CPU), 지연시간 수치는 데모 환경과 무관해진다.

확인:
```bash
python3 -c "import torch; print('cuda:', torch.cuda.is_available())"
```

---

## 2. 데이터셋 (`frames/`)

rosbag에서 0.5s 간격으로 추출한 전방 카메라 프레임. 클래스별 폴더가 곧 정답 라벨(GT).

| 폴더 | 의미 | 장수 |
|---|---|---|
| `frames/cone/` | 콘 구간 | 30 |
| `frames/crosswalk/` | 횡단보도 구간 | 30 |
| `frames/obstacle/` | 전방 장애물 | 30 |
| `frames/test*.jpg` | 단일 이미지 스모크용 | 3 |

---

## 3. 실행

산출물은 전부 `outputs/`(gitignore) 아래 `run_<timestamp>/` 단위로 쌓인다.

### A. 단일 이미지 지연시간 스모크 (`eval/test_ros_style.py`)
ROS 노드와 동일 전처리(384 resize→RGB→PIL)로 한 장을 반복 추론, encode/query 지연시간 p50~p99 요약.
환경이 제대로 셋업됐는지 가장 빠르게 확인하는 용도.
```bash
python3 eval/test_ros_style.py                 # frames/test_02.jpg 기본
python3 eval/test_ros_style.py --image frames/cone/frame_00088_44.00s.jpg --runs 20
```

### B. encode/decode 분리 지연시간 프로파일 (`eval/vlm_latency_profiler.py`)
클래스 전체를 돌며 **encode**(이미지 무관 상수) vs **decode**(생성 토큰 수에 비례) 지연시간을 분리 측정.
→ `outputs/latency_profile/run_<ts>/latency_profile.csv`
```bash
python3 eval/vlm_latency_profiler.py
```
가설 검증 출력: ① encode 지연시간이 내용 무관하게 일정한가(CV<10%), ② decode 지연시간이 토큰 수에 비례하는가(상관계수).

### C. max\_tokens 스윕 → trade-off 점들 (`eval/sweep_tokens.py`)
한 이미지를 여러 max\_tokens 캡으로 추론해 곡선의 점들을 만든다(encode는 1회만, 캡 공유).
프롬프트 2종(`baseline` 자유서술 / `strict` 라벨강제) 비교.
→ `outputs/token_sweep/run_<ts>/<prompt>/cap_<NN>/latency_profile.csv`
```bash
python3 eval/sweep_tokens.py

# 부분 실행(스모크): 클래스당 2장, 캡 3개, baseline만
SWEEP_SAMPLES=2 SWEEP_CAPS=2,8,16 SWEEP_PROMPTS=baseline python3 eval/sweep_tokens.py
```

### D. Pareto 곡선 PNG (`eval/plot_pareto.py`)
CSV(들)을 읽어 각 CSV를 곡선의 한 점으로 채점(`score_profile`+`metrics`)하고
`x=L_p95(ms), y=Acc_bal(%)` Pareto 곡선을 그린다. ASCII 산점도는 항상, PNG는 matplotlib 있으면.
→ `eval/results/curve_points.csv`, `eval/results/pareto.png`
```bash
cd eval

# C(스윕)의 baseline 곡선
python3 plot_pareto.py ../outputs/token_sweep/run_*/baseline/cap_*/latency_profile.csv

# B(프로파일) 결과들로 점 찍기
python3 plot_pareto.py ../outputs/latency_profile/run_*/latency_profile.csv

python3 plot_pareto.py --tbudget 800 <csv...>   # T_budget(ms) 세로선 추가
```
> `plot_pareto.py`는 같은 폴더의 `metrics.py`/`score_profile.py`를 import하므로 `eval/`에서 실행할 것.

### 전체 파이프라인 한 번에 (Pareto까지)
```bash
python3 eval/sweep_tokens.py
cd eval && python3 plot_pareto.py ../outputs/token_sweep/run_*/baseline/cap_*/latency_profile.csv
# → eval/results/pareto.png
```

> **모델 다운로드가 멈추는 경우:** HuggingFace의 xet 전송 프로토콜이 간헐적으로 멈출 수 있다.
> 이 경우 프로세스를 종료하고 환경변수를 추가해 재실행한다.
> ```bash
> HF_HUB_DISABLE_XET_DOWNLOAD=1 python3 eval/sweep_tokens.py
> ```

---

## 4. 지표 정의 (`eval/metrics.py`)

- **지연시간 축** — `L_p95`(주 지표), mean, max. encode/decode 분리값 포함.
- **정확도 축** — 3클래스(cone/obstacle/crosswalk). VLM 원문을 `vlm_node.py`와 동일한 키워드 파서로
  미션→클래스 매핑 후 채점. `normal_drive`(fallback)는 어떤 GT와도 안 맞는 별도 라벨(오답 처리).
  - `Acc_bal`(주 지표): 클래스별 recall 평균(클래스 불균형 보정).
  - `Acc_w`: 안전 가중(obstacle 3 / cone 2 / crosswalk 1) recall.

> `metrics.py`의 `MISSION_RULES`는 `adi_ws/src/moondream/src/vlm_node.py`의 파서를 미러링한 것.
> 운영 파서를 바꾸면 여기도 맞춰야 수치가 유효하다.

---

## 5. 파일 지도

```
eval/test_ros_style.py        단일 이미지 지연시간 스모크
eval/vlm_latency_profiler.py  encode/decode 분리 지연시간 프로파일 → latency_profile.csv
eval/sweep_tokens.py          max_tokens 스윕 → cap별 CSV
eval/score_profile.py         CSV 1개 → 곡선 점 1개 (채점)
eval/metrics.py               정확도/지연시간 지표 (vlm_node 파서 미러)
eval/plot_pareto.py           점들 → curve_points.csv + pareto.png
frames/                       평가 데이터셋 (cone/crosswalk/obstacle)
outputs/                      런타임 산출물 (gitignore)
```
