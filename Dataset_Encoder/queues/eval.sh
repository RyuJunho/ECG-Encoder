#!/usr/bin/env bash
# 최종 인코더·어댑터 추론과 채점: 8개 데이터셋 → SID → PPR10K a·b·c. 결과 = results/csv/{bench_full_adaptor*_k8,sid_kshot*_k8}.csv
. "$(dirname "$0")/_env.sh"
export WANDB_MODE=disabled BENCH_WORKERS="${BENCH_WORKERS:-8}"
cd "$H"
step "1. 8개 데이터셋"; "$PY" -W ignore bench_full_adaptor.py 2>&1 | quiet
step "2. SID"; KSHOT_SET=SID "$PY" -W ignore sid_kshot.py 2>&1 | quiet
for ex in a b c; do step "3. PPR10K-$ex"; KSHOT_SET=PPR10K-$ex KSHOT_PRED_SET=PPR10K-a "$PY" -W ignore sid_kshot.py 2>&1 | quiet; done
step "평가 끝"
