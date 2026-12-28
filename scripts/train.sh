#!/usr/bin/env bash
# ECG 인코더 → 어댑터 학습 (논문 최종 설정 = 스크립트 기본값). 결과 파일이 이미 있으면 그 단계는 건너뜀
# 새로 학습하려면 기존 폴더 이름을 먼저 바꿀 것. wandb 로그는 UNET_WANDB=1 (WANDB_API_KEY 또는 wandb login 필요)
. "$(dirname "$0")/_env.sh"
cd "$REPO"
step "1. 인코더 특징 캐시"
[ -f cache/encoder_feats/feats_syn.npy ] && echo "  이미 있음" || "$PY" -W ignore train_encoder.py cache 2>&1 | quiet
[ -f cache/encoder_feats/feats_syn.npy ] || fail cache
step "2. 인코더 학습"
[ -f checkpoint/encoder/none/encoder.pt ] && echo "  이미 있음" || "$PY" -W ignore train_encoder.py train none 2>&1 | quiet
[ -f checkpoint/encoder/none/encoder.pt ] || fail encoder
step "3. 어댑터 학습 (150,000 스텝)"
"$PY" -W ignore train_adaptor.py train 2>&1 | quiet
[ -f checkpoint/adaptor/unet_all.pt ] || fail adaptor
step "학습 끝"
