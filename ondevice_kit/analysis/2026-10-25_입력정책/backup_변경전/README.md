# ondevice_kit — 온디바이스 Cascade 실험의 서버 작업 묶음

- 작성: 2026-10-20
- 기준 문서: `../온디바이스AI_실험계획_개선안.md`(이하 개선안), `../온디바이스AI_탐지대상_정의.md`
- 목적: 이 머신(데이터 보유)에서 데이터를 만들고, 다른 서버(GPU)에서 **탐지기 학습·내보내기**와 **VLM 정확도 평가**를 같은 설정으로 돌린다. Pi 5 지연 측정은 이 묶음 밖이다.

## 무엇이 어디서 도나

| 단계 | 스크립트 | 어디서 | 산출물 |
|---|---|---|---|
| 1. 분할 | `scripts/10_make_split.py` | 데이터 있는 머신 | `splits/frames.csv` |
| 2. 탐지기 타일 | `scripts/11_build_yolo_tiles.py` | 데이터 있는 머신(또는 env_data를 옮긴 서버) | `datasets/<class_mode>/` |
| 3. VLM crop | `scripts/12_make_vlm_crops.py` | 데이터 있는 머신 | `vlm_eval/crops/`, `crops.csv` |
| 4. 묶기·전송 | `scripts/13_pack.sh` | 데이터 있는 머신 → 서버 | 4 GB 조각 tar + `SHA256SUMS` |
| 5. 환경 | `env/setup_env.sh`, `env/build_llamacpp.sh` | 서버 | conda 환경, llama.cpp 빌드 |
| 6. 학습 | `scripts/20_train_yolo.py` | 서버 GPU | `outputs/train/<이름>/weights/best.pt` |
| 7. 내보내기 | `scripts/21_export_onnx.py` | 서버 | `best.onnx`(FP32), `best_int8.onnx` |
| 8. 크기별 평가 | `scripts/22_eval_sizes.py` | 서버 | 높이 구간별 recall, 오검출 수 |
| 9. VLM 모델 | `scripts/30_vlm_models.sh` | 서버 | BF16·F16·Q8_0·Q4_K_M GGUF, mmproj F16, 해시 기록 |
| 10. VLM 서버 | `scripts/31_run_server.sh` | 서버 GPU | `llama-server`(고정 설정) |
| 11. VLM 질의 | `scripts/32_vlm_run.py` | 서버 | `vlm_eval/out_*.jsonl` |
| 12. VLM 채점 | `scripts/33_vlm_score.py` | 어디서나 | 범주 정확도, 판단 불가율, 혼동표, 답 변경률 |

## 폴더

```
ondevice_kit/
├─ README.md
├─ env/            requirements.txt · setup_env.sh · build_llamacpp.sh
├─ configs/        data.yaml(분할·클래스·타일·crop) · train.yaml · vlm.yaml(질의문) · risk_rules.yaml
├─ scripts/        위 표의 스크립트 + common.py
├─ data/horizons/  환경별 자동 검출 수평선(aa_roi 결과, gzip). 타일·배경 crop 위치에 쓴다
└─ outputs/        학습·모델·기록 (실행하면 생긴다)
```

`splits/`, `datasets/`, `vlm_eval/`는 실행하면 생기는 폴더다. 서버로는 `ondevice_kit/` 전체와, 4단계에서 묶은 데이터 조각을 옮긴다.

## 순서

```bash
# --- 데이터 있는 머신 ---
cd ondevice_kit
python scripts/10_make_split.py                              # configs/data.yaml 의 env_data 를 읽는다
python scripts/11_build_yolo_tiles.py --splits splits/frames.csv --out datasets/ship1 --sets train,val,test --jobs 16
python scripts/11_build_yolo_tiles.py --splits splits/frames.csv --out datasets/ship1_other --sets other --jobs 16   # 다른 항구(선택)
python scripts/12_make_vlm_crops.py --splits splits/frames.csv --out vlm_eval --sets test,other
bash scripts/13_pack.sh datasets/ship1 transfer/   # vlm_eval 도 같은 식으로

# --- 서버 ---
bash env/setup_env.sh ondevice cu121 && conda activate ondevice
(cd transfer && sha256sum -c SHA256SUMS) && cat transfer/ship1.tar.part-* | tar -xf - -C datasets/
# dataset.yaml 의 path 를 서버 경로로 고친다(만든 머신의 절대 경로가 적혀 있다)
python scripts/20_train_yolo.py --data datasets/ship1/dataset.yaml
python scripts/21_export_onnx.py --weights outputs/train/ship1_yolo11n/weights/best.pt --calib-dir datasets/ship1/images/train
python scripts/22_eval_sizes.py --dataset datasets/ship1 --split test --weights outputs/train/ship1_yolo11n/weights/best.pt

bash env/build_llamacpp.sh <팀이 정한 커밋> ~/llama.cpp cuda
LLAMA_DIR=~/llama.cpp HF_REPO=<저장소> BF16_FILE=<파일> MMPROJ_FILE=<파일> bash scripts/30_vlm_models.sh
LLAMA_DIR=~/llama.cpp bash scripts/31_run_server.sh BF16 &       # 정확도 기준(개선안 2.2)
python scripts/32_vlm_run.py --crops vlm_eval/crops.csv --out vlm_eval/out_bf16_T1.jsonl --text T1 --model-tag bf16
python scripts/32_vlm_run.py --crops vlm_eval/crops.csv --out vlm_eval/out_bf16_T0.jsonl --text T0 --model-tag bf16
python scripts/32_vlm_run.py --crops vlm_eval/crops.csv --out vlm_eval/out_bf16_T1_shuf1.jsonl --text T1 --shuffle 1 --model-tag bf16
python scripts/33_vlm_score.py --crops vlm_eval/crops.csv --runs vlm_eval/out_bf16_T1.jsonl vlm_eval/out_bf16_T1_shuf1.jsonl
# Q8_0·Q4_K_M 은 서버를 그 형식으로 다시 띄워 같은 명령을 돌리고, 채점에서 BF16 을 첫 파일로 두면 답 변경률이 나온다
```

## 데이터 구성 (2026-10-20 실행 기준)

- **분할**(`10_make_split.py`): 정자항1 BOX 28,885장을 클립 단위로 나누고, 날짜별로 층화했다. 클립 누수는 0이다.

| split | 프레임 | 클립 | 선박 박스 |
|---|---|---|---|
| train | 20,177 | 357 | 26,077 |
| val | 2,986 | 51 | 3,896 |
| test | 5,722 | 101 | 7,001 |
| other (여수항7·8, 대천항2) | 33,094 | 1,507 | 44,374 |

- **클래스**: `configs/data.yaml`의 `class_mode` 하나로 바꾼다.
  - `ship1`: 선박
  - `ship2`: 선박·어망부표
  - `ship3`: 선박·어망부표·등대
  - 개선안 2.1과 탐지대상 정의안의 후보이고, 1주차 파일럿으로 정한다. 학습 클래스가 아닌 객체는 라벨에서 빠져 배경이 된다(미지 객체).
- **타일**: 수평선을 따라 640 타일 6장과 전체 축소 1장(640×360)이다.
  - 객체 없는 밴드 타일은 학습·검증에서 20%만 남기고, 테스트·다른 항구는 모두 남긴다.
  - 예상 용량(시험 생성분의 타일당 크기 기준): train 약 6.5 GB, val 0.7 GB, test 3.9 GB, other 12.7 GB
- **VLM crop**: 정답 박스를 클래스 × 높이 구간(≤16, 16–32, 32–64, 64–128, >128 px)마다 최대 150개, 배경 300개 둔다.
  - crop 한 변은 박스 긴 변의 3배(하한 64 px)이고, 448×448로 맞춘다. 프롬프트의 `{h}`·`{k}`는 `crops.csv`의 `h_px`·`k`다.

## 이 머신에서 확인한 것

| 항목 | 결과 |
|---|---|
| 분할 | 위 표. 클립 누수 0 |
| 타일 생성 | split마다 40프레임으로 시험. 라벨 박스가 그림과 맞는다. 밴드 타일 안 객체 중심의 세로 위치는 5–95% 구간이 타일 높이의 0.31–0.56이다 |
| VLM crop | 674개 시험 생성. 작은 선박은 가운데에서 확대되고, 가로로 긴 기타부유물은 축소된다 |
| VLM 질의·채점 | 가짜 서버(무작위 답)로 1차·2차 질의, 이어서 하기, 선택지 섞기, 채점·답 변경률까지 끝까지 돌았다 |
| 크기별 평가 | 정답을 예측으로 넣는 점검(`--oracle`)에서 recall 1.0, 오검출 0 |
| 묶기·풀기 | `13_pack.sh` → `sha256sum -c` → 풀기 확인 |
| **확인하지 못한 것** | YOLO 학습·ONNX 내보내기·INT8 양자화(이 머신에 ultralytics·onnxruntime 없음), llama.cpp 빌드·실제 VLM 응답, 서버 옵션 이름 |

## 정해야 하는 것·주의

- **팀이 정할 값**
  - `class_mode` (1주차 파일럿)
  - llama.cpp 커밋. Pi 5와 서버가 같아야 한다.
  - VLM GGUF 저장소·파일 이름 (`30_vlm_models.sh`, 확인 필요)
  - 위험 규칙표의 근접 기준값(`configs/risk_rules.yaml`의 자리표시)
- **질의문은 아직 실측하지 않았다.** 개선안 2.2의 제안판이다. 처음에는 BF16으로 판단 불가율, 선택지 순서 효과, 문법 제약 동작부터 본다.
- **llama-server 요청 필드**(`grammar`, `chat_template_kwargs`, `cache_prompt`)와 실행 옵션(`--image-min-tokens`, `--flash-attn off`, `--jinja`)은 커밋에 따라 이름이 다를 수 있다. 첫 실행에서 `--dry-run`과 몇 개 crop으로 확인한다.
- **수평선은 자동 검출이다.** 연안에서는 섬 능선을 따라가고, 광각 가장자리에서 어긋난다. 밴드 타일은 위아래 320 px 여유가 있어 대부분 객체를 담지만, 전체 축소 타일이 놓친 것을 보완한다. `manifest.csv`의 `low_conf`로 저신뢰 프레임을 나눠 볼 수 있다.
- **라벨 누락이 있다.** BOX "객체 0개" 프레임에도 라벨 없는 대형선이 있었고, 배경 crop에도 물체가 섞일 수 있다. 배경 crop은 채점 전에 표본을 육안으로 검수한다.
- **INT8 양자화**는 YOLO 검출 헤드에서 정확도가 크게 떨어질 수 있다. 떨어지면 `--exclude-head`로 헤드를 FP32로 남긴다(노드 이름은 확인 필요).
- `dataset.yaml`의 `path`는 만든 머신의 절대 경로다. 서버에서 고쳐 쓴다.
