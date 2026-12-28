# 공통 설정 (infer_baselines.sh, train.sh, eval.sh 가 읽음)
export PATH=/usr/bin:/mingw64/bin:/bin:$PATH
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && { pwd -W 2>/dev/null || pwd; })"   # 저장소 위치 (Windows 는 C:/ 형식)
R="${HVR_ROOT:-$REPO}"                                                # Benchmark/ 가 있는 폴더. 다른 곳이면 HVR_ROOT 로 지정
export HVR_ROOT="$R"; BX="$REPO/benchmark_exp"; TP="$REPO/third_party"; ST="$REPO/cache/stage"; NW="$R/Benchmark/NEW1024"
[ -f "$REPO/.env" ] && { set -a; . "$REPO/.env"; set +a; }                # wandb 설정 (.env.example 참고)
PR="${PRED_OUT:-$R/Benchmark/preds/exp_result}"                       # PRED_OUT 을 주면 다른 곳에 저장(점검용)
PY="${PY:-$HOME/miniconda3/envs/DINO/python.exe}"; PYE="${PYE:-$HOME/miniconda3/envs/exposure_slot/python.exe}"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
step() { echo "== [$(date '+%m-%d %H:%M')] $*"; }
fail() { echo "!! 실패: $*"; exit 1; }
quiet() { grep -v -E "hf_[A-Za-z0-9]{20,}|wandb_v1|[0-9a-f]{40}|scaled_dot|pydantic|[Ww]arn"; }
