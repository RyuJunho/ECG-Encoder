# Dataset_Encoder

정답 몇 장 → 데이터셋 특징 벡터 → 동결 사전학습 모델 출력 뒤 공용 어댑터. 10-19 에 HVR-Unet 과 HVR-SSLE 에서 필요한 것만 옮겨 왔다.

## 위치 규칙
- 스크립트는 이 폴더 바로 아래에 평평하게 둔다. 대부분 `HU = 스크립트 폴더`, `ROOT = 부모(저장소 폴더, HVR_ROOT 로 변경 가능)` 로 `Benchmark/`, `benchmark_exp/metrics_eval` 을 찾는다. `src/` 같은 하위 폴더로 옮기면 깨진다.
- 경로는 `de_paths.py` 한 곳에서 관리한다(`python de_paths.py` 로 필수 파일 점검).
- LOLv1 원본은 `../Benchmark/LOLv1`. 목록·meta json·encoder.pt·`Benchmark/preds/*/{train30,train_rest}/HVR-SSLE` 폴더 이름에 남은 `HVR-SSLE/dataset/LOLv1/...` 은 **논리 키**라서 고치지 않는다. 파일을 열 때만 `P.data_path()` 로 바꾼다.
- 파이썬: `~/miniconda3/envs/DINO/python.exe` (transformers 4.57.6 유지). SigLIP2 가중치는 `~/.cache` 의 HF 캐시.
- wandb: 키를 코드에 두지 않는다. 로그가 필요하면 `WANDB_API_KEY` 환경 변수나 `wandb login` 을 쓰고 `UNET_WANDB=1` 로 켠다. 점검 실행에는 `WANDB_MODE=disabled`.

## 파이프라인 (12-22 정리: 데이터셋·학습·추론만 남김)
| 단계 | 코드 | 결과 |
|---|---|---|
| 1. 데이터셋 | `build_sicev2.py` → `build_sicev2_v3.py`, `build_sid.py` → `build_sid_train_all.py`, `build_ppr10k.py` | `../Benchmark/SICEv2`, `../Benchmark/NEW1024/{SID,PPR10K-a,b,c}` |
| 2. 정답 목록 | `dsenc_index.py` | `cache/dsenc/_sicev2_1002/{index,meta_train,meta_test}.json` |
| 3. 학습 목록 | `make_vblab_train_lists.py` → `make_vblab_rest_lists.py` | `vblab_request_1005`(train 30%), `vblab_request_1006`(나머지, `train_rank.csv`) |
| 4. 사전학습 모델 추론 | `stage_inputs.py` → `queues/infer.sh` | `../Benchmark/preds/exp_result/<모델>/` |
| 5. 학습 | `queues/train.sh` = `syn_encoder.py cache` → `syn_encoder.py train none` → `unet_pilot.py train` | `runs_dsenc/_syn_1006/none/encoder.pt`, `runs_unet_pilot_syn_none_deep2m_full150k/unet_all.pt` |
| 6. 추론·채점 | `queues/eval.sh` = `bench_full_adaptor.py`(8개 데이터셋) → `sid_kshot.py`(SID, PPR10K) | `results/csv/bench_full_adaptor*_k8.csv`, `sid_kshot*_k8.csv` |

공용 모듈: `de_paths.py` 경로, `data_pairs.py` 학습·평가 쌍과 모델 목록, `image_io.py` 이미지 읽기, `dsenc_extract.py` SigLIP 2 특징, `dsenc_train.py` 인코더 구조, `synth_bias.py` 합성 톤 변환, `bench_metrics.py` 채점, `fb_infer.py` 이미지 한 장 추론(CPU 가능), `wandb_util.py`.

주의
- `queues/infer.sh` 는 없는 출력만 새로 만든다. 먼저 `DRY=1` 로 할 일을 확인한다. NeRCo 의 train_rest, 논문에 안 쓴 평가 조합은 일부러 뺐다(출력이 생기면 학습 데이터나 표 평균이 바뀜).
- `dsenc_index.py` 는 목록이 있으면 건너뛴다. 지우고 다시 만들면 SICE-v2 512장의 고정 순위가 달라져(10-12 해상도 변경) 학습 목록이 논문과 달라진다.

## 폴더
| 폴더 | 내용 |
|---|---|
| `runs_dsenc/_syn_1006/none/encoder.pt` | 최종 데이터셋 인코더 (`P.ENC_FINAL`). 저장소에는 없음 |
| `runs_unet_pilot_syn_none_deep2m_full150k/unet_all.pt` | 최종 어댑터 (UNetDeep 2.23M, 150k, train 100%) — 스크립트 기본값 `P.ADP_FINAL_DIR`. 저장소에는 없음 |
| `cache/dsenc/_syn_1006` | 인코더용 SigLIP2 특징 캐시(`feats_syn/test.npy` 1.5GB)와 목록(json). npy 는 저장소에 없고 `syn_encoder.py cache` 로 만든다(몇 시간) |
| `cache/dsenc/_sicev2_1002` | index/meta json (캐시 재생성·누수 필터용) |
| `runs_zsteer` | 채점 원자료(.pt)가 저장되는 곳 |
| `vblab_request_1005`, `_1006` | 어댑터 학습 목록(train30, train_rest) |
| `results/csv` | 채점 결과가 저장되는 곳. `results/reference` = 논문 최종 결과(비교용) |
| `queues/` | `infer.sh`, `train.sh`, `eval.sh`(공통 설정 `_env.sh`), 세션과 떼어 실행하는 `launch_detached.py` |
| `_pylib/` | rawpy(SID 변환), basicsr142(Diff-Retinex++), nerco |
| `_stage_test/`, `_stage_train30/`, `_stage_train_rest/` | 추론 입력의 하드 링크 모음. 저장소에는 없고 `stage_inputs.py` 가 만든다 |

## 자주 쓰는 실행
- 필수 파일 점검: `python de_paths.py`
- 추론 할 일 확인: `DRY=1 bash queues/infer.sh`
- 8개 데이터셋 빠른 점검(2장씩): `BENCH_SMOKE=1 python bench_full_adaptor.py`
- SID K 곡선: `KSHOT_KS=4,8,16,32,64,128,161 KSHOT_TAG=_SID_curve python sid_kshot.py`
