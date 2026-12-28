#!/usr/bin/env bash
# 최종 인코더·어댑터 추론과 채점: 8개 데이터셋 → SID → PPR10K a·b·c. 결과 = results/csv/{eval_benchmark*_k8,eval_unseen*_k8}.csv
. "$(dirname "$0")/_env.sh"
export WANDB_MODE=disabled BENCH_WORKERS="${BENCH_WORKERS:-8}"
cd "$REPO"
step "1. 8개 데이터셋"; "$PY" -W ignore eval_benchmark.py 2>&1 | quiet
step "2. SID"; KSHOT_SET=SID "$PY" -W ignore eval_unseen.py 2>&1 | quiet
for ex in a b c; do step "3. PPR10K-$ex"; KSHOT_SET=PPR10K-$ex KSHOT_PRED_SET=PPR10K-a "$PY" -W ignore eval_unseen.py 2>&1 | quiet; done
step "평가 끝"
