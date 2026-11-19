## A. 호출 시간 분해 (2차, 워밍업 2회 제외; 서버 timings 기준)
| 단계 | crop | n | T p50 / p95 s | prompt_ms p50 | prompt tok/s | 토큰(이미지+글) | decode ms/tok | T−prompt−decode p50 s |
|---|---|---|---|---|---|---|---|---|
| F16 단독 | 448² | 18 | 28.0 / 28.4 | 27.5 s | 13.2 | 365 = 196 + 169 | 249 | 0.03 |
| F16+탐지기 | 448² | 18 | 47.6 / 48.7 | 46.4 s | 7.8 | 365 = 196 + 169 | 556 | 0.05 |
| Q8_0+탐지기 | 448² | 18 | 37.7 / 38.3 | 36.9 s | 9.9 | 365 = 196 + 169 | 395 | 0.06 |
| Q4_K_M+탐지기 | 448² | 18 | 36.5 / 37.4 | 35.9 s | 10.1 | 365 = 196 + 169 | 308 | 0.06 |
| F16+탐지기 | 224² | 18 | 22.0 / 22.3 | 21.0 s | 10.4 | 218 = 49 + 169 | 487 | 0.03 |
| Q8_0+탐지기 | 224² | 18 | 16.3 / 16.9 | 15.5 s | 14.0 | 218 = 49 + 169 | 393 | 0.04 |
| Q4_K_M+탐지기 | 224² | 18 | 16.1 / 16.5 | 15.4 s | 14.1 | 218 = 49 + 169 | 279 | 0.04 |

## B. VLM 도는 동안 배경 탐지기(스레드 2, 프레임 반복) 지연 vs 단독(스레드 4)
단독 FP32 프레임 8장: 2차 p50 1723 ms (0.582 FPS), 1차 1576 ms (0.628 FPS)
| VLM 단계 | 배경 탐지기 프레임 p50 / p95 ms | FPS | 처리 프레임 수 | 단독(2차) 대비 |
|---|---|---|---|---|
| F16+탐지기 448² | 3956 / 4590 | 0.248 | 235 | ×2.30 |
| Q8_0+탐지기 448² | 4066 / 4458 | 0.249 | 186 | ×2.36 |
| Q4_K_M+탐지기 448² | 3396 / 4093 | 0.287 | 208 | ×1.97 |
| F16+탐지기 224² | 3158 / 3427 | 0.319 | 139 | ×1.83 |
| Q8_0+탐지기 224² | 3660 / 4066 | 0.276 | 89 | ×2.12 |
| Q4_K_M+탐지기 224² | 2940 / 3215 | 0.343 | 109 | ×1.71 |

## C. 메모리·스왑 (mem_*.jsonl 0.1 s 표본)
| 단계 | 표본 수(시간) | llama-server RSS 최대 | 우리 프로세스 VmSwap 최대 | MemAvailable 최소 | 시스템 스왑 사용 시작→최대 | 주요 폴트 |
|---|---|---|---|---|---|---|
| F16 단독 448² | 5521 (9분) | 5400 MB | 34 MB | 1817 MB | 494 → 566 MB | 3264 |
| F16+탐지기 448² | 9379 (16분) | 5336 MB | 92 MB | 1475 MB | 531 → 542 MB | 9153 |
| Q8_0+탐지기 448² | 7416 (13분) | 4185 MB | 97 MB | 2574 MB | 374 → 496 MB | 695 |
| Q4_K_M+탐지기 448² | 7192 (12분) | 3307 MB | 144 MB | 3464 MB | 399 → 609 MB | 4306 |
| F16+탐지기 224² | 4331 (7분) | 5208 MB | 102 MB | 1604 MB | 412 → 607 MB | 4134 |
| Q8_0+탐지기 224² | 3235 (5분) | 3851 MB | 331 MB | 2738 MB | 445 → 805 MB | 1422 |
| Q4_K_M+탐지기 224² | 3184 (5분) | 3250 MB | 68 MB | 3590 MB | 410 → 523 MB | 2396 |

## D. 서버 로그: 모델 적재 시간, 첫 호출
- F16 단독 448²: 적재(모델+mmproj → 대기) 52.3 s, 첫 요청까지 54.7 s, n_threads 4
- F16+탐지기 448²: 적재(모델+mmproj → 대기) 49.7 s, 첫 요청까지 56.6 s, n_threads 4
- Q8_0+탐지기 448²: 적재(모델+mmproj → 대기) 34.4 s, 첫 요청까지 40.6 s, n_threads 4
- Q4_K_M+탐지기 448²: 적재(모델+mmproj → 대기) 24.3 s, 첫 요청까지 30.2 s, n_threads 4
- F16+탐지기 224²: 적재(모델+mmproj → 대기) 49.7 s, 첫 요청까지 56.6 s, n_threads 4
- Q8_0+탐지기 224²: 적재(모델+mmproj → 대기) 32.8 s, 첫 요청까지 39.4 s, n_threads 4
- Q4_K_M+탐지기 224²: 적재(모델+mmproj → 대기) 18.1 s, 첫 요청까지 24.1 s, n_threads 4

## E. crop별 답 (키), 서버 BF16 답과 비교

### 448² (서버 BF16 448² 답 기준; ✗ = 다름)
| crop | BF16(서버) | F16 | F16+det | Q8_0 | Q4_K_M(Pi빌드) | Q4_K_M(HF, 1차) |
|---|---|---|---|---|---|---|
| b00208 | cannot_tell | cannot_tell | cannot_tell | cannot_tell | cannot_tell | none_water ✗ |
| g00124 | net_float | net_float | net_float | net_float | cannot_tell ✗ | vessel ✗ |
| g00486 | nav_mark | nav_mark | nav_mark | nav_mark | cannot_tell ✗ | none_water ✗ |
| g00885 | animal | animal | animal | animal | animal | animal |
| g01324 | vessel | vessel | vessel | vessel | vessel | vessel |
| g02064 | animal | animal | animal | animal | animal | none_water ✗ |
| b00188 | cannot_tell | cannot_tell | cannot_tell | cannot_tell | cannot_tell | cannot_tell |
| g00175 | vessel | vessel | vessel | vessel | cannot_tell ✗ | vessel |
| g00542 | none_land | none_land | none_land | none_land | cannot_tell ✗ | cannot_tell ✗ |
| g00903 | lighthouse | lighthouse | lighthouse | lighthouse | cannot_tell ✗ | nav_mark ✗ |
| g01477 | vessel | vessel | vessel | vessel | vessel | vessel |
| g02186 | vessel | vessel | vessel | vessel | cannot_tell ✗ | vessel |
| b00012 | cannot_tell | cannot_tell | cannot_tell | cannot_tell | cannot_tell | cannot_tell |
| g00341 | vessel | vessel | vessel | vessel | vessel | vessel |
| g00666 | lighthouse | lighthouse | lighthouse | lighthouse | cannot_tell ✗ | cannot_tell ✗ |
| g01080 | nav_mark | nav_mark | nav_mark | nav_mark | nav_mark | nav_mark |
| g01575 | vessel | vessel | vessel | vessel | vessel | vessel |
| g02350 | net_float | net_float | net_float | net_float | net_float | vessel ✗ |
| b00221 | vessel | vessel | vessel | vessel | cannot_tell ✗ | cannot_tell ✗ |
| g00369 | net_float | net_float | net_float | net_float | none_water ✗ | none_water ✗ |

### 224² (서버 BF16 224² 답 기준; 서버 Q8_0·Q4_K_M 224² 답도 함께)
| crop | BF16(서버) | F16 | Q8_0 | Q4_K_M(Pi빌드) | Q4_K_M(HF, 1차) | Q8_0(서버 CUDA) | Q4_K_M(서버 CUDA) |
|---|---|---|---|---|---|---|---|
| b00208 | cannot_tell | cannot_tell | cannot_tell | cannot_tell | none_water ✗ | cannot_tell | cannot_tell |
| g00124 | cannot_tell | cannot_tell | cannot_tell | cannot_tell | none_water ✗ | cannot_tell | animal ✗ |
| g00486 | nav_mark | nav_mark | nav_mark | cannot_tell ✗ | nav_mark | nav_mark | nav_mark |
| g00885 | net_float | net_float | net_float | cannot_tell ✗ | none_water ✗ | net_float | net_float |
| g01324 | vessel | vessel | vessel | vessel | vessel | vessel | vessel |
| g02064 | cannot_tell | cannot_tell | animal ✗ | animal ✗ | none_water ✗ | cannot_tell | animal ✗ |
| b00188 | cannot_tell | cannot_tell | cannot_tell | cannot_tell | cannot_tell | cannot_tell | cannot_tell |
| g00175 | vessel | vessel | vessel | cannot_tell ✗ | vessel | vessel | vessel |
| g00542 | none_land | none_land | none_land | cannot_tell ✗ | vessel ✗ | none_land | none_land |
| g00903 | lighthouse | lighthouse | lighthouse | lighthouse | nav_mark ✗ | lighthouse | lighthouse |
| g01477 | vessel | vessel | vessel | vessel | vessel | vessel | vessel |
| g02186 | net_float | net_float | net_float | cannot_tell ✗ | vessel ✗ | net_float | vessel ✗ |
| b00012 | vessel | vessel | vessel | cannot_tell ✗ | vessel | vessel | cannot_tell ✗ |
| g00341 | vessel | vessel | vessel | vessel | vessel | vessel | vessel |
| g00666 | lighthouse | lighthouse | lighthouse | cannot_tell ✗ | nav_mark ✗ | nav_mark ✗ | lighthouse |
| g01080 | nav_mark | nav_mark | nav_mark | nav_mark | nav_mark | nav_mark | nav_mark |
| g01575 | vessel | vessel | vessel | vessel | vessel | vessel | vessel |
| g02350 | net_float | net_float | net_float | cannot_tell ✗ | vessel ✗ | net_float | net_float |
| b00221 | vessel | vessel | vessel | cannot_tell ✗ | vessel | vessel | cannot_tell ✗ |
| g00369 | net_float | net_float | net_float | cannot_tell ✗ | none_water ✗ | net_float | net_float |

일치 요약 448²: F16 20/20, F16+det 20/20, Q8_0 20/20, Q4_K_M(Pi빌드) 11/20, Q4_K_M(HF) 10/20
일치 요약 224²: F16 20/20, Q8_0 19/20, Q4_K_M(Pi빌드) 9/20, Q4_K_M(HF) 10/20, 서버 Q8_0 19/20, 서버 Q4_K_M 15/20
Q4_K_M 끼리(224²): Pi빌드 vs HF 6/20, Pi빌드 vs 서버CUDA 11/20, HF vs 서버CUDA 9/20

## F. 연기 시험 0.58 s 건
- b00208: none_water elapsed 20.911 s, prompt_n 361, cache_n 0, prompt_ms 20741
- g00124: vessel elapsed 0.579 s, prompt_n 4, cache_n 361, prompt_ms 257
  1차 43(HF Q4_K_M 448², 전부 계산)의 g00124 답: vessel, b00208: none_water

## G. 상태 기록
- run_state_1031_140441.txt: governor ondemand, throttled 0x50000, 1500012800 Hz, temp 48.8'C, 스왑 사용 0 MB, load 0.13 0.19 0.19  
- run_state_1031_172157.txt: governor ondemand, throttled 0x50000, 1900012928 Hz, temp 47.2'C, 스왑 사용 462 MB, load 1.93 1.82 0.97  
