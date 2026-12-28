# ECG-Encoder

> **Master's thesis, Pusan National University (Feb. 2027)** — *Comparative Analysis of Cross-Dataset Performance Depending on Bias in Exposure Correction Datasets* (노출 보정 데이터셋의 편향에 따른 크로스 데이터셋 성능 비교 분석)

Training and inference code of the bias correction framework: the **ECG Encoder** and the **adaptor**. Weights and image data are not included in this repository.

## Abstract
Exposure correction is the task of correcting images captured too dark or too bright to an appropriate brightness and color, and its models are mainly trained on pairs of input and ground-truth images. However, since there is no single correct answer for an image with appropriate brightness, the criteria for constructing ground truths differ from dataset to dataset, and an exposure correction model trained on one dataset shows a significant performance degradation on other datasets (cross-dataset performance degradation). Based on the well-known finding of previous studies that each dataset has its own bias, this study proposes a bias correction framework that measures the ground-truth bias of exposure correction datasets and applies it to exposure correction models. The framework consists of the Exposure Correction Ground Truth Encoder (ECG Encoder), which summarizes a small set of ground-truth images into a ground-truth bias vector, and an adaptor that corrects the outputs of frozen public pretrained models conditioned on this vector. The ECG Encoder can distinguish datasets by their ground-truth bias instead of the scene content of the ground-truth images. In cross-dataset combinations, the same adaptor is applied with and without the vector, and the two cases are compared to measure the effect of the ground-truth bias information. Evaluated on the eight datasets used for training, the ECG Encoder distinguished the datasets with an average accuracy of 94% using only eight ground-truth images. In 55 cross-dataset combinations, providing the ground-truth bias vector brought the outputs closer to the ground-truth bias of the target dataset than not providing it. The ground-truth bias vector similarity between the outputs and the test set ground truths increased from 0.43 to 0.61, and the average PSNR also improved by 0.56 dB. In 20 combinations of the external datasets PPR10K and SID and five unseen pretrained models, the similarity and PSNR also improved in all combinations without retraining, and the average PSNR improved by 1.4 dB on PPR10K and 1.5 dB on SID. These results show that the ground-truth bias of datasets is one of the causes of cross-dataset performance degradation.

## Architecture
![Overall structure of the bias correction framework](img/architecture.png)

Overall structure of the bias correction framework (Figure 3 of the thesis). (a) The ECG Encoder consists of a frozen feature extractor and a trainable set encoder. It is trained so that ground-truth sets drawn from the same ground-truth group are close and sets from different groups are far apart. (b) The adaptor is trained to correct the output of an exposure correction model, conditioned on the ground-truth bias vector obtained from the ground-truth group of the same dataset as the input. The ECG Encoder and the exposure correction model are frozen. (c) The bias correction framework makes a ground-truth bias vector from a few training-set ground truths of the target dataset, and the adaptor corrects the output of the exposure correction model conditioned on it.

- **ECG Encoder** (`models/encoder.py`): features of blocks 3, 6, 9 and 12 of a frozen SigLIP 2 (`models/siglip_features.py`) → 2 transformer blocks over the set of images → 128-dim vector.
- **Adaptor** (`models/adaptor.py`): U-Net with FiLM conditioning, residual output initialized to zero, trained for 150,000 steps on the outputs of 8 frozen pretrained models.

## Repository Layout
| Path | Contents |
|---|---|
| `train_encoder.py`, `train_adaptor.py` | Training of the ECG Encoder and the adaptor |
| `eval_benchmark.py`, `eval_unseen.py` | Scoring on the 8 training datasets / on SID and PPR10K |
| `infer_image.py` | Correct images with a ground-truth bias vector |
| `models/` | ECG Encoder, adaptor, SigLIP 2 feature extractor |
| `dataset/` | Dataset construction (`build_*.py`), input–GT pairs, ground-truth index, synthetic tone transforms, train lists (`train_lists/`) |
| `utils/` | Paths (`paths.py`), image I/O, metrics, wandb helper |
| `scripts/` | Job scripts: `infer_baselines.sh`, `train.sh`, `eval.sh` |
| `checkpoint/` | Weights go here (not included). `adaptor/val_curve_all.csv` is the training curve of the final adaptor |
| `cache/` | Ground-truth index and feature metadata (json). Feature arrays (`.npy`) are not included |
| `results/reference/` | Final results of the thesis (csv), to compare with newly scored `results/csv/` |
| `benchmark_exp/` | Code of the 8 pretrained exposure correction models with runners (`agent/run_infer.py`) and the scoring functions (`metrics_eval/`) |
| `third_party/` | rawpy (SID conversion), basicsr 1.4.2 (Diff-Retinex++), NeRCo dependencies |

## Requirements
- CUDA 12.1 + PyTorch (cu121 builds), Python 3.10. Two conda environments are used.
- `DINO` — encoder, adaptor, scoring, NeRCo, Retinexformer, Diff-Retinex-Plus:
  ```bash
  pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
  ```
- `exposure_slot` — FECNet, Exposure-slot, LightenDiffusion, Exposure_Correction, Zero-DCE++:
  ```bash
  pip install --no-cache-dir -r requirements_baselines.txt --extra-index-url https://download.pytorch.org/whl/cu121
  ```
- If the interpreters are not under `~/miniconda3/envs/`, set `PY` (DINO) and `PYE` (exposure_slot).
- wandb is off unless `UNET_WANDB=1`. Put the key in `.env` (see `.env.example`) or run `wandb login`. Keys are never stored in code.

## Data Layout
Datasets are placed under `Benchmark/` in the repository folder. If they are elsewhere, set `HVR_ROOT` to the folder that contains `Benchmark/`.
- LOLv1: `Benchmark/LOLv1/{our485,eval15}/{low,high}`
- LOLv2: `Benchmark/LOL-v2/{Real_captured,Synthetic}/{Train,Test}/{Low,Normal}`
- LSRW: `Benchmark/LSRW/{Training data,Eval}/{Huawei,Nikon}/{low,high}`
- MSEC: `Benchmark/MSEC/train/{INPUT_IMAGES,GT_IMAGES}`, `Benchmark/MSEC/testing/{INPUT_IMAGES,expert_c_testing_set}`
- LCDP: `Benchmark/LCDP/{input,gt,test-input,test-gt}`
- SICE-v2: `Benchmark/SICE_raw` → `python dataset/build_sicev2.py`, then `python dataset/build_sicev2_v3.py` → `Benchmark/SICEv2/{train,test}/{low,over,gt}`
- SID: `Benchmark/Sony2025.zip` → `python dataset/build_sid.py`, then `python dataset/build_sid_train_all.py` → `Benchmark/NEW1024/SID`
- PPR10K: `Benchmark/PPR10K/{source,target_a,target_b,target_c}.zip` → `python dataset/build_ppr10k.py` → `Benchmark/NEW1024/PPR10K-{a,b,c}`
- Outputs of the pretrained models: `Benchmark/preds/exp_result/<model>/` (made by `scripts/infer_baselines.sh`)

All paths are defined in `utils/paths.py`. Check the required files with `python utils/paths.py`.

## Checkpoints
Not included. Place the files below, or train the first two with `scripts/train.sh`.

| Weights | Location |
|---|---|
| ECG Encoder (final) | `checkpoint/encoder/none/encoder.pt` |
| Adaptor (final, 150k steps) | `checkpoint/adaptor/unet_all.pt` |
| FECNet (LOL, MSEC, SICE) | `benchmark_exp/FECNet/FastFourier*/pretrain/` |
| NeRCo (LOL, LSRW) | `benchmark_exp/NeRCo/saves/` |
| Exposure-slot level 3 (MSEC, SICE, LCDP) | `benchmark_exp/Exposure-slot/ckpt/` |
| LightenDiffusion | `benchmark_exp/LightenDiffusion/ckpt/` |
| Exposure_Correction | `benchmark_exp/Exposure_Correction-pytorch/snapshots/` |
| Retinexformer (LOLv1) | `benchmark_exp/Retinexformer/pretrained_weights/` |
| Diff-Retinex-Plus (LOLv2-syn) | `benchmark_exp/Diff-Retinex-Plus/pretrained_weights/` |
| Zero-DCE++ | `benchmark_exp/Zero-DCE_extension/Zero-DCE++/snapshots_Zero_DCE++/` |

The SigLIP 2 feature cache `cache/encoder_feats/feats_{syn,test}.npy` (1.5 GB) is also not included. It is needed for encoder training and for scoring on the 8 datasets, and is built by `python train_encoder.py cache` (a few hours).

Downloaded on first use: SigLIP 2 (`google/siglip2-base-patch16-224`), CLIP RN50 (NeRCo), LPIPS AlexNet (scoring).

## Pretrained Model Inference
The adaptor is trained and scored on the outputs of the pretrained models, so these are produced first (Git Bash).
```bash
DRY=1 bash scripts/infer_baselines.sh    # only list what is missing
bash scripts/infer_baselines.sh          # 13 models: test sets, train sets (8 training models), SID and PPR10K (5 evaluation-only models)
```
- Only missing outputs are produced. Options: `SETS="test train30 train_rest ext"`, `ONLY=<folder>`, `PRED_OUT=<other location>`.
- NeRCo outputs on `train_rest` and test combinations not used in the thesis are left out on purpose. Adding them changes the training data or the table averages.

## Training
```bash
bash scripts/train.sh     # feature cache → ECG Encoder → adaptor (a step is skipped if its result exists)
```
or step by step:
```bash
python train_encoder.py cache          # cache/encoder_feats/
python train_encoder.py train none     # checkpoint/encoder/none/encoder.pt
python train_adaptor.py train          # checkpoint/adaptor/unet_all.pt
```
- Defaults are the final settings of the thesis. Adaptor options: `UNET_TAG` (output folder suffix), `UNET_STEPS`, `UNET_VAL_EVERY`, `UNET_STOP` / `UNET_RESUME` (stop and resume), `UNET_WANDB=1`.
- To train again, rename the existing result folder first.
- Train lists: `dataset/train_lists/train30` (30% of each train split), `train_rest` (the rest) and `train_rank.csv` (fixed ranks; the top 3% is held out for the training curve). The test splits are never used for training.

## Evaluation
```bash
bash scripts/eval.sh      # 8 datasets → SID → PPR10K a, b, c
```
or:
```bash
python eval_benchmark.py                                             # 8 datasets, K = 8
KSHOT_SET=SID python eval_unseen.py                                  # SID, K = 8, 3 random draws
KSHOT_SET=PPR10K-b KSHOT_PRED_SET=PPR10K-a python eval_unseen.py     # PPR10K-b (inputs are shared with PPR10K-a)
```
- Quick check: `BENCH_SMOKE=1 python eval_benchmark.py` (2 images per dataset), `KSHOT_SMOKE=1 python eval_unseen.py` (3 images).
- K curve on SID: `KSHOT_KS=4,8,16,32,64,128,161 KSHOT_TAG=_SID_curve python eval_unseen.py`
- Scoring follows `benchmark_exp/metrics_eval` (skimage PSNR/SSIM, LPIPS AlexNet). Outputs are stored in the file format of the input before scoring (JPEG q75 for MSEC, LSRW and SICE).

## Inference
Correct the outputs of a pretrained model with the ground-truth bias vector of a target dataset.
```bash
python infer_image.py \
  --input_path path/to/img_or_dir \
  --gt_dir path/to/target_dataset_gt \
  --output_dir results/out \
  --device auto
```
- `--gt_dir`: K ground-truth images (`--k`, default 8; `--seed`) are drawn from the folder and encoded by the ECG Encoder. Needs a GPU.
- `--dataset <name>`: one of the 8 training datasets. Uses the cached features of its train ground truths. Works on CPU.
- With neither option, the zero vector is used (no bias information).
- The correction is computed at a long side of 640 px and added to the image at its original size.

## Outputs
- Training: `checkpoint/encoder/<fold>/encoder.pt`, `checkpoint/adaptor<UNET_TAG>/{unet_all.pt, unet_all_step*.pt, val_curve_all.csv}`.
- Evaluation: `results/csv/eval_benchmark*_k8.csv`, `results/csv/eval_unseen*_k8.csv`; per-image scores in `results/raw/`.
- Inference: saved to `--output_dir` with the original file names.

## Notes
- `HVR-SSLE/dataset/LOLv1/...` strings in the lists, json files and `encoder.pt`, and the `Benchmark/preds/*/{train30,train_rest}/HVR-SSLE` folder names are **logical keys**. Do not rename them. They are converted to real paths only when a file is opened (`utils.paths.data_path`).
- `dataset/gt_index.py` skips if `cache/gt_index/index.json` exists. Deleting and rebuilding it changes the fixed ranks of 512 SICE-v2 images, so the train lists would differ from the thesis.
- Scripts in `dataset/` are run as `python dataset/<name>.py`, e.g. `python dataset/stage_inputs.py`.

## Troubleshooting
- SigLIP 2 not found: `models/siglip_features.py` sets `HF_HUB_OFFLINE=1` by default. Run once with `HF_HUB_OFFLINE=0` to download it.
- wandb 401: leave `UNET_WANDB` unset, or set a valid key in `.env`. Use `WANDB_MODE=disabled` for check runs.
- Data path errors: run `python utils/paths.py` and check `HVR_ROOT`.

## Third-Party Code
The model code and weights under `benchmark_exp/` belong to their original authors. Check each model's README and license before publishing or redistributing.

## Citation
```bibtex
@mastersthesis{ryu2027ecgencoder,
  author = {Ryu, Junho},
  title  = {Comparative Analysis of Cross-Dataset Performance Depending on Bias in Exposure Correction Datasets},
  school = {Pusan National University},
  year   = {2027},
  month  = feb
}
```
