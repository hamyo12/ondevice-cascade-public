# 해상 영상의 효율적 의미 판단을 위한 경량 탐지기–VLM Cascade

선박(USV)에 단 카메라 영상에서 경량 탐지기가 매 프레임 물체를 찾는다. 탐지기가 이름을 못 붙이거나 확신하지 못한 물체만 잘라 소형 VLM에 의미를 묻는다. 모든 처리는 Raspberry Pi 5(8 GB, CPU만) 한 대에서 돈다.

- 과목: 온디바이스 AI (E1518-001), 팀 7 (AIV)
- 최종 구성: 탐지기 YOLO11n 3클래스(선박 · 어망부표 · 기타 물체) INT8(검출 헤드 FP32), VLM Qwen3.5-2B Q8_0(llama.cpp), crop 224², VLM 호출 분당 2회 이하

## 처리 흐름

```
4K 프레임 ─ ① 수평선 검출 ─ ② 수평선 따라 640² 입력 8장 ─ ③ YOLO11n INT8 ─ ④ 좌표 합치기 ─ ⑤ 추적
                                                                                    │
            탐지기가 판정한 트랙(선박 · 어망부표, conf ≥ 0.25) → 그 자리에서 끝      │
            기타 물체 · 불확실 트랙(2프레임 이상) ──────────────────────────────────┘
                 ─ ⑥ 우선순위 큐 ─ ⑦ 분당 2회 · 트랙당 1회 ─ ⑧ crop 224² ─ ⑨ VLM Q8_0 범주 판단 ─ ⑩ 규칙표로 위험 등급
```

## 주요 결과 (Raspberry Pi 5, 2026-11-07–08 측정)

| 항목 | 최적화 전 | 최적화 후 | 기준 | 판정 |
|---|---|---|---|---|
| 탐지기 타일 지연 p50 | FP32 186 ms | INT8 113 ms (1.65배) | ≥ 1.5배 | 충족 |
| 탐지기 타일 mAP50 (서버) | 0.528 | 0.521 (−0.7 pt) | 하락 ≤ 1 pt | 충족 |
| 4K 프레임 처리 (수평선 포함) | FP32 0.63 FPS | 0.96 FPS | ≥ 1 FPS | 미달 |
| VLM 범주 정확도 (서버, 2,881장) | BF16 0.619 | Q8_0 0.614 (−0.5 pt) | 하락 ≤ 3 pt | 충족 |
| VLM 호출 시간 T (탐지기 동시) | F16 21.8 s | Q8_0 14.9–16.7 s | ≤ 30 s | 충족 |
| Pi 답 = 서버 답 (302장) | — | Q8_0 95.0% [92.0, 97.0] | ≥ 95% | 경계 |
| 메모리 합계 최대 | 4,968 MB | 3,734 MB (−25%) | ≤ 6,144 MB | 충족 |
| 실시간 Cascade (MODS 978프레임) | — | 1.9회/분, 판단 지연 p95 35.0 s | p95 ≤ 60 s | 충족 |
| VLM이 필요한 지속 트랙 중 판단받은 비율 | 10.3% | 13.1% | — | 분당 2회 예산의 한계 |

Pi는 저전압 스로틀 상태(`throttled=0x50005`)에서 측정했다. 같은 세션 안의 전후 비교는 유효하지만 절대 지연은 정상 전원보다 길 수 있다.

## 폴더

| 폴더 | 내용 |
|---|---|
| `ondevice_kit/scripts/` | 번호가 실행 순서다. 10–13 데이터 분할 · 타일 · crop, 20–26 탐지기 학습 · INT8 내보내기 · 평가, 30–37 VLM 모델 · 질의 · 채점 · 호출 조건 재생, 40–47 Pi 측정 · 실시간 Cascade(E4) · 큐 재생, 50 MODS 변환. 공용 모듈 `common.py`(타일 배치), `framedet.py`(입력 8장 → 원본 좌표), `horizon_rt.py`(실행용 수평선) |
| `ondevice_kit/configs/` | `data.yaml`(분할 · 클래스 · 타일 · crop), `train.yaml`(학습 · INT8), `vlm.yaml`(질의문 · 요청 설정), `e4.yaml`(실시간 Cascade: 추적 · 큐 · 예산), `risk_rules.yaml`(위험 등급 규칙) |
| `ondevice_kit/env/` | 서버 환경(`setup_env.sh`, `requirements.txt`), Pi 환경(`setup_pi.sh`, `requirements_pi.txt`, `pi_prepare_run.sh`), llama.cpp 빌드(`build_llamacpp.sh`), Pi에서 VLM 모델 만들기(`pi_models_from_hf.sh`), 파일 옮기기(`pi_sync.sh`), 실제 쓴 판과 모델 해시(`versions_server_1101.txt`, `model_hashes_1101.txt`) |
| `ondevice_kit/splits/` | 장면 단위 train/val/test 분할 목록(`frames.csv`). seed 0으로 다시 만들면 같아야 한다 |
| `ondevice_kit/data/` | `horizons/` 프레임별 수평선 추정값(gzip), `mods/sequences.csv` E4에 쓴 MODS 구간 목록 |
| `ondevice_kit/outputs/` | `vlm_models/models_record.txt` VLM 원본 · 변환 모델의 sha256, `train/` 학습 설정 · 에폭별 기록 · 곡선, `eval/` 탐지기 평가 json · 곡선, `e3/` 호출 조건 재생 결과, `queue_replay/` 큐 진입 조건 재생 결과 |
| `ondevice_kit/analysis/` | 날짜별 결정 · 결과 분석 README, 분석 스크립트, 그래프. 위 결과표의 근거다. 데이터 이미지를 잘라 붙인 그림은 빠져 있어 README 의 일부 그림 링크는 열리지 않는다 |
| `ondevice_kit/logs_pi/` | Raspberry Pi 5 측정 원본(10/31 – 11/07): 요약 json, llama-server 로그, 호출 · 탐지 기록, 메모리 표본(`mem_*.jsonl.gz`, 0.1 s 간격) |
| `ondevice_kit/pi_runs/` | Pi 측정에 실제로 쓴 명령 파일(아래 "Pi 5 측정") |
| `ondevice_kit/tests/` | `mock_llama_server.py`(VLM 없이 흐름 점검), `test_horizon_rt.py` |
| `env_data/` | AI-Hub 원본을 `{env}/{category}/images · labels` 구조로 정리하는 스크립트와 설명. 데이터는 없다 |

## 저장소에 없는 것

- **데이터:** AI-Hub 해상 객체 이미지와 MODS는 각 배포처의 이용 조건에 따라 직접 받아야 한다. 이미지, 라벨, 라벨에서 만든 crop 목록과 정답표는 넣지 않았다.
- **모델 파일:** 탐지기 가중치(`*.pt`, `*.onnx`)와 VLM GGUF는 넣지 않았다. VLM은 Hugging Face `unsloth/Qwen3.5-2B-GGUF`의 BF16 · mmproj F16에서 `scripts/30_vlm_models.sh`로 F16 · Q8_0 · Q4_K_M을 만든다. 해시는 `outputs/vlm_models/models_record.txt`와 대조한다.
- **데이터에 가까운 결과:** 데이터 이미지를 자른 그림(갤러리 · 학습 batch), AI-Hub · MODS 정답이 프레임 · 물체 단위로 든 표(프레임별 탐지 결과, crop별 답안 · 정답표)는 넣지 않았다.
- **보고서 · 발표 · 조사 문서:** 코드 주석과 `analysis/` README 의 일부는 이 문서들(`온디바이스AI_…md`)을 가리킨다. 결정의 이유를 적은 기록이며 실행에는 필요 없다.
- 결과 파일 안의 서버 · Pi 경로는 키트 기준 상대경로, `<JH>/`(키트의 상위 폴더), `~/`(Pi 홈)로 바꿔 두었다.

## 의존성

| 어디 | 무엇 | 판 |
|---|---|---|
| 서버 (학습 · 평가) | Python · PyTorch | Python 3.11, torch 2.12.1 + CUDA 12.6 |
| | 패키지 | `ondevice_kit/env/requirements.txt`(ultralytics 8.4.115, onnxruntime 1.31.1, numpy 1.26.4, pandas 2.3.3 등). numpy 2로 올리면 pandas가 깨진다 |
| 서버 (VLM) | llama.cpp | 커밋 `620d2225c`, `bash env/build_llamacpp.sh 620d2225c ~/llama.cpp cuda` |
| Pi 5 | OS | Raspberry Pi OS Lite 64-bit (Debian 13 Trixie) |
| | Python | 3.13 venv, `env/requirements_pi.txt`(onnxruntime 1.31.1, numpy 2) |
| | llama.cpp | 같은 커밋 CPU 빌드, `bash env/setup_pi.sh 620d2225c` |

## 다시 돌리기

명령은 `ondevice_kit/`에서 실행한다. `configs/data.yaml`의 `env_data`(기본 `../env_data`)가 정리한 AI-Hub 데이터를 가리켜야 한다.

```bash
# 환경
bash env/setup_env.sh ondevice cu126 && conda activate ondevice

# 데이터 · 학습 · INT8
python scripts/10_make_split.py                 # → splits/frames.csv (저장소 판과 같아야 한다)
python scripts/11_build_yolo_tiles.py --splits splits/frames.csv --out datasets/ship3o_mix --sets train,val,test --jobs 32
python scripts/12_make_vlm_crops.py --splits splits/frames.csv --out vlm_eval   # 정답 crop 2,881장
python scripts/20_train_yolo.py --data datasets/ship3o_mix/dataset.yaml --models yolo11n.pt
W=outputs/train/ship3o_mix_yolo11n/weights
python scripts/21_export_onnx.py --weights $W/best.pt --dataset datasets/ship3o_mix --exclude-head --tag _xhead
python scripts/23_eval_map.py --weights $W/best.pt --data datasets/ship3o_mix/dataset.yaml --split test

# VLM 모델 · 정확도
LLAMA_DIR=~/llama.cpp HF_REPO=unsloth/Qwen3.5-2B-GGUF BF16_FILE=Qwen3.5-2B-BF16.gguf MMPROJ_FILE=mmproj-F16.gguf \
  bash scripts/30_vlm_models.sh                 # BF16 → F16 · Q8_0 · Q4_K_M
LLAMA_DIR=~/llama.cpp IMG_MIN=49 IMG_MAX=196 bash scripts/31_run_server.sh BF16 &
python scripts/32_vlm_run.py --crops vlm_eval/crops.csv --out vlm_eval/out_bf16_T3_224.jsonl --text T3 --img-size 224 --model-tag bf16
python scripts/33_vlm_score.py --crops vlm_eval/crops.csv --runs vlm_eval/out_bf16_T3_224.jsonl

# 호출 조건 재생 (E3)
D=outputs/det/ship3o_mix_yolo11n_test.csv.gz; C=vlm_cand/ship3o_mix_yolo11n_test
python scripts/24_detect_frames.py --weights $W/best.pt --sets test --out $D
python scripts/26_make_cand_crops.py --det $D --out $C --conf-min 0.05
python scripts/32_vlm_run.py --crops $C/crops.csv --out $C/out_bf16_T3_224.jsonl --text T3 --img-size 224 --model-tag bf16 --no-situation
python scripts/34_trigger_sim.py --cands $C --runs $C/out_bf16_T3_224.jsonl --out outputs/e3/ship3o_mix_yolo11n_test_bf16_T3_224
```

각 스크립트의 인자는 `python scripts/<번호>_*.py --help`와 파일 머리 주석에 있다.

## Pi 5 측정

```bash
bash env/setup_pi.sh 620d2225c                  # venv · llama.cpp CPU 빌드 · 환경 기록
LLAMA_DIR=~/llama.cpp bash env/pi_models_from_hf.sh   # HF 원본에서 서버와 같은 F16 · Q8_0 · Q4_K_M 생성(outputs/vlm_models/models_record.txt 로 해시 대조)
bash env/pi_prepare_run.sh --report             # 전원 · 온도 · governor 상태 기록 (sudo 있으면 고정)
LLAMA_DIR=~/llama.cpp bash scripts/43_pi_baseline.sh <탐지기.onnx> <crops.csv> <4K 프레임 폴더> 50 jeongja1   # 탐지기 · VLM 지연 · 메모리
python scripts/50_mods_convert.py --mods <MODS 폴더> --pack mods_e4.zip   # 서버에서 E4 입력 묶음
LLAMA_DIR=~/llama.cpp bash scripts/46_e4_pi.sh <탐지기_int8.onnx> ~/mods_e4 <4K 프레임 폴더>     # 실시간 Cascade
python scripts/45_e4_score.py logs/e4/<태그>
```

`pi_runs/`의 명령 파일은 위 단계를 실제 측정 순서대로 묶은 것이다. 웹 터미널만 되는 Pi에서 `tmux` 안에 `bash ~/pi_next_<날짜>.txt` 한 줄로 돌렸다. 파일과 측정 내용은 다음과 같다.

- `pi_next_1107.txt`: 채택 큐 설정의 재현성 측정
- `pi_next_power.txt`: 전원 정상화 뒤의 지연 재측정

두 파일 모두 `~/ondevice_kit`와 입력 묶음이 홈에 있다고 가정한다.

## 데이터

- **AI-Hub 해상 객체 이미지(선박 탑재 4K):** 정자항1 · 대천항2는 장면 단위로 7:1:2 분할하고, 여수항5 · 제주항1은 학습에만 쓴다. 여수항7 · 8은 처음 보는 항구 평가에 쓴다.
- **MODS (USV, Bovcon et al., 2021):** Pi 실시간 Cascade(E4)의 입력이다. 클래스 대응표는 `configs/e4.yaml`의 `mods_class_map`에 있다.
