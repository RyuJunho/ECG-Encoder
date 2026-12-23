# vblab 요청 (10-06): 백본 × train 입력 추론 — 나머지 70% (train 100% 완성)

## 목적
1차 요청(10-05, `train30`)으로 받은 train 입력 7,659장에 이어, **train split 의 나머지 입력 전부**에 같은 백본 8개를 돌린 출력이 필요합니다.
두 번을 합치면 데이터셋마다 train split 100% 가 됩니다. test split 은 건드리지 않습니다.

## 입력 목록
`train_lists/<스타일>.txt` 8개 — 줄마다 `입력 경로,GT 경로` (HVR_SSLE 폴더 기준 상대 경로). 입력 경로만 쓰면 됩니다.
1차 목록(train30)과 겹치는 파일은 하나도 없습니다.

| 스타일 | train 전체 | 1차(받음) | **이번 요청** |
|---|---|---|---|
| MSEC | 16,925 | 5,045 | **11,880** |
| LCDP | 1,225 | 296 | **929** |
| LOLv1 | 397 | 114 | **283** |
| LOLv2-Real | 674 | 164 | **510** |
| LOLv2-Syn | 899 | 265 | **634** |
| LSRW-Huawei | 2,449 | 636 | **1,813** |
| LSRW-Nikon | 3,150 | 827 | **2,323** |
| SICE-v2 | 1,024 | 312 | **712** |
| 합계 | 26,743 | 7,659 | **19,084** |

(train 전체 = test GT 와 겹치는 장면·LOLv1 eval15 누수 장면을 뺀 수. 서버 데이터 폴더 위치가 다르면 경로 앞부분만 바꿔 주세요.)

## 모델 (8개, 1차와 같음, 우선순위 순)
1. FECNet_LOL
2. FECNet_MSEC
3. FECNet_SICE
4. Exposure-slot_MSEC_L3
5. Exposure-slot_SICE_L3
6. Exposure-slot_LCDP_L3
7. NeRCo_LOL
8. NeRCo_LSRW

- 체크포인트는 1차·test 예측과 **같은 파일**(MANIFEST 의 checkpoint·sha256 과 일치).
- 모델마다 8개 스타일 입력 19,084장 전부.
- HDF-EC 계열 제외. 평가 전용 모델(LightenDiffusion, FECNet_FiveK, Exposure-slot_*_L2, Exposure_Correction, BL, LACT)은 이번 요청에 없음.

## 실행 규칙 (1차와 같음)
- benchmark_exp 의 각 모델 `agent/` 러너 사용, upstream 모델 코드는 수정하지 않음 (AGENTS.md).
- 저장 형식은 test·1차 예측과 동일: **입력 파일명·확장자 그대로**, 원본 해상도.
- 출력 경로: `exp_result/<모델>/train_rest/<입력 상대 경로>`
  예: `exp_result/FECNet_LOL/train_rest/Benchmark/MSEC/train/INPUT_IMAGES/a0002-...jpg`
- 실패한 파일은 건너뛰고 `exp_result/<모델>/train_rest/_FAILED.txt` 에 경로 기록(없으면 `# no failures`).
- 1차 결과(`train30`) 폴더는 건드리지 않음.

## 전달물 (모델마다)
- `<모델>_train_rest.zip` : `<모델>/train_rest/` 폴더 전체 (모델당 약 4 GB 예상)
- `<모델>_train_rest_MANIFEST.csv` : `model,style,n_files,checkpoint,checkpoint_sha256_16`
- `<모델>_train_rest.md5` : zip 의 md5
- 모델 하나가 끝날 때마다 바로 묶어 두면 순서대로 받겠습니다.

scp 는 **파일 하나당 한 줄**로 실행(한 줄에 원격 경로 두 개를 쓰면 두 번째 파일이 누락됨).

## 완료 보고에 포함할 것
- 모델 × 스타일별 저장된 파일 수(목록의 입력 수와 일치하는지), 실패 수
- 모델별 소요 시간
- 러너가 입력 해상도를 바꾸거나 저장 형식이 1차와 다른 경우 그 내용
