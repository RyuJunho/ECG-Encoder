# vblab 요청 (10-05): 백본 × train 입력 추론

## 목적
새 헤드(조건부 U-Net) 학습용으로, 공개 가중치 백본들을 **train split 입력**에 돌린 출력이 필요합니다.
test split 은 건드리지 않습니다(이미 받은 test 예측은 그대로 사용).

## 입력 목록
`train_lists/<스타일>.txt` 8개 — 줄마다 `입력 경로,GT 경로` (HVR_SSLE 폴더 기준 상대 경로). 입력 경로만 쓰면 됩니다.

| 스타일 | 입력 수 |
|---|---|
| MSEC | 5,045 |
| LCDP | 296 |
| LOLv1 | 114 |
| LOLv2-Real | 164 |
| LOLv2-Syn | 265 |
| LSRW-Huawei | 636 |
| LSRW-Nikon | 827 |
| SICE-v2 | 312 |
| 합계 | 7,659 |

서버의 데이터 폴더 위치가 다르면 경로 앞부분만 바꿔 주세요. 파일명과 하위 폴더 구조는 로컬과 같습니다.

## 모델 (8개, 우선순위 순)
1. FECNet_LOL
2. FECNet_MSEC
3. FECNet_SICE
4. Exposure-slot_MSEC_L3
5. Exposure-slot_SICE_L3
6. Exposure-slot_LCDP_L3
7. NeRCo_LOL
8. NeRCo_LSRW

- 체크포인트는 지금까지 test 예측에 쓴 것과 **같은 파일**(MANIFEST 의 checkpoint·sha256 과 일치).
- 모델마다 8개 스타일 입력 7,659장 전부(그 모델이 학습한 데이터셋 포함).
- HDF-EC 계열은 제외. 아래 모델은 평가 전용(학습에 안 씀)이라 이번 요청에 없음:
  LightenDiffusion, FECNet_FiveK, Exposure-slot_*_L2, Exposure_Correction, BL, LACT.

## 실행 규칙
- benchmark_exp 의 각 모델 `agent/` 러너 사용, upstream 모델 코드는 수정하지 않음 (AGENTS.md).
- 저장 형식은 test 예측과 동일: **입력 파일명·확장자 그대로**(JPG 입력은 러너 기본 JPEG 품질, PNG 입력은 PNG), 원본 해상도.
- 출력 경로: `exp_result/<모델>/train30/<입력 상대 경로>`
  예: `exp_result/FECNet_LOL/train30/Benchmark/MSEC/train/INPUT_IMAGES/a0001-jmac_DSC1459_0.jpg`
  (하위 폴더를 그대로 두어 파일명 충돌 방지)
- 실패한 파일은 건너뛰고 `exp_result/<모델>/train30/_FAILED.txt` 에 경로 기록.

## 전달물 (모델마다)
- `<모델>_train30.zip` : `<모델>/train30/` 폴더 전체
- `<모델>_train30_MANIFEST.csv` : `model,style,n_files,checkpoint,checkpoint_sha256_16`
- `<모델>_train30.md5` : zip 의 md5

scp 는 **파일 하나당 한 줄**로 실행(한 줄에 원격 경로 두 개를 쓰면 두 번째 파일이 누락됨).

## 완료 보고에 포함할 것
- 모델 × 스타일별 저장된 파일 수(목록의 입력 수와 일치하는지), 실패 수
- 모델별 소요 시간
- 러너가 입력 해상도를 바꾸거나(리사이즈·패딩 크롭) 저장 형식이 test 때와 다른 경우 그 내용
