# ECG-Encoder
Few-shot dataset bias encoding and output adaptation for cross-dataset exposure correction.

석사학위논문 "노출 보정 데이터셋의 편향에 따른 크로스 데이터셋 성능 비교 분석"의 학습·추론 코드 백업 (비공개). 가중치와 이미지 데이터는 들어 있지 않다.

정답 이미지 몇 장 → **ECG 인코더** → 데이터셋의 정답 편향 벡터(128차원) → 고정한 사전학습 노출 보정 모델의 출력을 **어댑터**가 보정한다.

- ECG 인코더: SigLIP 2(고정) 특징 → self-attention → 128차원 벡터
- 어댑터: U-Net 2.23M, FiLM 조건, 150,000 스텝 학습

## 폴더
| 폴더 | 내용 |
|---|---|
| `Dataset_Encoder/` | 데이터셋 구성, 학습, 추론, 채점 코드. 자세한 설명은 [Dataset_Encoder/README.md](Dataset_Encoder/README.md) |
| `benchmark_exp/` | 사전학습 노출 보정 모델 8종의 코드와 추론 실행기(`agent/run_infer.py`), 채점 함수(`metrics_eval/`) |
| `envs/` | 두 conda 환경의 패키지 목록 |

## 필요한 가중치 (저장소에 없음)
아래 위치에 파일을 두어야 추론할 수 있다. ECG 인코더와 어댑터는 `queues/train.sh` 로 다시 학습할 수도 있다.

| 가중치 | 위치 |
|---|---|
| ECG 인코더 (최종) | `Dataset_Encoder/runs_dsenc/_syn_1006/none/encoder.pt` |
| 어댑터 (최종, 150k) | `Dataset_Encoder/runs_unet_pilot_syn_none_deep2m_full150k/unet_all.pt` |
| FECNet (LOL, MSEC, SICE) | `benchmark_exp/FECNet/FastFourier*/pretrain/` |
| NeRCo (LOL, LSRW) | `benchmark_exp/NeRCo/saves/` |
| Exposure-slot level 3 (MSEC, SICE, LCDP) | `benchmark_exp/Exposure-slot/ckpt/` |
| LightenDiffusion | `benchmark_exp/LightenDiffusion/ckpt/` |
| Exposure_Correction | `benchmark_exp/Exposure_Correction-pytorch/snapshots/` |
| Retinexformer (LOLv1) | `benchmark_exp/Retinexformer/pretrained_weights/` |
| Diff-Retinex-Plus (LOLv2-syn) | `benchmark_exp/Diff-Retinex-Plus/pretrained_weights/` |
| Zero-DCE++ | `benchmark_exp/Zero-DCE_extension/Zero-DCE++/snapshots_Zero_DCE++/` |

SigLIP 2 특징 캐시 `Dataset_Encoder/cache/dsenc/_syn_1006/feats_{syn,test}.npy`(1.5GB)도 저장소에 없다. 인코더 학습과 8개 데이터셋 채점에 필요하며, `syn_encoder.py cache` 로 만든다(몇 시간).

처음 실행할 때 인터넷에서 받는 것: SigLIP 2(`google/siglip2-base-patch16-224`), CLIP RN50(NeRCo), LPIPS AlexNet(채점).

## 포함하지 않은 것
- 데이터셋(`Benchmark/`): LOLv1, LOL-v2, LSRW, MSEC, LCDP, SICE, SID, PPR10K 를 따로 받아야 한다.
- 사전학습 모델의 추론 결과(`Benchmark/preds/exp_result/`): `queues/infer.sh` 로 만든다. 어댑터 학습과 채점에 필요하다.
- 논문 그림·표 생성 코드와 소거 실험 가중치

## 준비
1. 저장소를 받고, 위 표의 위치에 가중치를 둔다.
2. 환경 두 개를 만든다. PyTorch 는 cu121 판이다.
   - `DINO`(Python 3.10): `envs/requirements_DINO.txt`. 인코더·어댑터·채점, NeRCo, Retinexformer, Diff-Retinex-Plus
   - `exposure_slot`(Python 3.10): `envs/requirements_exposure_slot.txt`. FECNet, Exposure-slot, LightenDiffusion, Exposure_Correction, Zero-DCE++
3. `Benchmark/` 를 저장소 바로 아래에 두거나, 다른 곳에 있으면 그 상위 폴더를 `HVR_ROOT` 로 지정한다.
4. 파이썬 위치가 `~/miniconda3/envs/` 가 아니면 `PY`, `PYE` 로 지정한다.

## 실행 (Git Bash)
```bash
cd Dataset_Encoder
export HVR_ROOT=D:/data            # D:/data/Benchmark 가 있을 때만
DRY=1 bash queues/infer.sh         # 사전학습 모델 추론: 할 일만 확인
bash queues/infer.sh               # 사전학습 모델 추론
bash queues/train.sh               # 특징 캐시 → 인코더 → 어댑터 (결과가 있으면 건너뜀)
bash queues/eval.sh                # 8개 데이터셋, SID, PPR10K 채점
```
`Dataset_Encoder/results/reference/` 의 csv 가 논문 최종 결과다. 새로 채점한 `results/csv/` 와 비교한다.

## 외부 코드
`benchmark_exp/` 의 모델 코드와 가중치는 각 원저자의 것이다. 공개하거나 다시 배포하기 전에 모델별 README 와 라이선스를 확인한다.
