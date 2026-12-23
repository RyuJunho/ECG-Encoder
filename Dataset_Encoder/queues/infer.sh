#!/usr/bin/env bash
# 사전학습 모델 추론. 이미 다 있는 폴더는 건너뜀
# 사용: infer.sh [모델 ...]   (생략하면 13개 전부)
#   학습용 8개 모델: 8개 데이터셋 test, train30, train_rest (NeRCo 2개는 train_rest 제외 — 최종 어댑터가 NeRCo 출력은 train 30% 만 씀)
#   평가 전용 5개 모델: test 는 논문에 쓴 조합만(tests), SID, PPR10K-a (PPR10K-b·c 는 입력이 같아 a 의 출력을 씀)
# 환경 변수: SETS="test train30 train_rest ext" 중 일부만, ONLY=<폴더 이름> 한 폴더만, PRED_OUT=<다른 저장 위치>, DRY=1 추론 없이 할 일만 출력
. "$(dirname "$0")/_env.sh"
export WANDB_MODE=disabled
SETS="${SETS:-test train30 train_rest ext}"; ONLY="${ONLY:-}"
TRAIN8="FECNet_LOL FECNet_MSEC FECNet_SICE NeRCo_LOL NeRCo_LSRW Exposure-slot_MSEC_L3 Exposure-slot_SICE_L3 Exposure-slot_LCDP_L3"
EVAL5="LightenDiffusion Exposure_Correction Retinexformer_LOLv1 Diff-Retinex-Plus_LOLv2-syn Zero-DCE_extension"

setup() {  # 모델 → src(benchmark_exp 폴더), py, pp(PYTHONPATH), args
  py=$PYE; pp=""; args=""; tests="*"
  case $1 in
    FECNet_LOL)  src=FECNet; args="--variant FastFourierLOL";;
    FECNet_MSEC) src=FECNet; args="--variant FastFourierMSEC";;
    FECNet_SICE) src=FECNet; args="--variant FastFourierSICE";;
    Exposure-slot_*_L3) src=Exposure-slot; d=${1#Exposure-slot_}; args="--dataset ${d%_L3} --level 3";;
    NeRCo_*) src=NeRCo; py=$PY; pp="$H/_pylib/nerco"; args="--weights_tag ${1#NeRCo_}";;
    LightenDiffusion) src=$1; tests="LOL* LSRW* LCDP MSEC*";;
    Zero-DCE_extension) src=$1; tests="";;
    Exposure_Correction) src=Exposure_Correction-pytorch; tests="LCDP MSEC* SICEv2*";;
    Retinexformer_LOLv1) src=Retinexformer; py=$PY; args="--variant LOLv1"; tests="LOL* LSRW*";;
    Diff-Retinex-Plus_LOLv2-syn) src=Diff-Retinex-Plus; py=$PY; pp="$H/_pylib/basicsr142"; args="--variant LOLv2-syn"; tests="LOL* LSRW*";;
    *) fail "모르는 모델 $1";;
  esac
}
run() {  # 입력 폴더, 출력 폴더, 표시 이름
  [ -n "$ONLY" ] && [ "$3" != "$ONLY" ] && return
  local nin; nin=$(ls "$1" | wc -l); [ "$nin" -gt 0 ] || fail "입력 없음 $1"
  [ "$(ls "$2" 2>/dev/null | wc -l)" -ge "$nin" ] && { echo "  $3 이미 있음"; return; }
  [ -n "${DRY:-}" ] && { echo "  $3 추론 필요 ($nin장)"; return; }
  (cd "$BX/$src" && PYTHONPATH="$pp" "$py" agent/run_infer.py --input_dir "$1" --out_dir "$2" --device cuda $args 2>&1 | grep -E "Error|Traceback|out of memory" | head -3)
  echo "  [$(date '+%H:%M')] $3 → $(ls "$2" 2>/dev/null | wc -l)/$nin"
}
in8() { case " $TRAIN8 " in *" $1 "*) return 0;; *) return 1;; esac; }
use() { local t; set -f; for t in $tests; do case $1 in $t) set +f; return 0;; esac; done; set +f; return 1; }
staged() {  # 모음 이름, 출력 폴더
  while IFS= read -r d; do [ -n "$d" ] && { [ "$1" != test ] || use "$d"; } && run "$H/_stage_$1/$d" "$2/$d" "$d"; done < <(tr -d '\r' < "$H/_stage_$1/dirs.txt")
}
[ $# -gt 0 ] || set -- $TRAIN8 $EVAL5
for s in $SETS; do [ "$s" = ext ] || [ -f "$H/_stage_$s/dirs.txt" ] || (cd "$H" && "$PY" stage_inputs.py $s) || fail "stage $s"; done
for k in "$@"; do
  setup "$k"; step "추론 $k"
  for s in $SETS; do
    case $s in
      test) staged test "$PR/$k";;
      ext) in8 "$k" || for t in SID PPR10K-a; do run "$NW/$t/test/input" "$PR/$k/$t" "$t"; done;;
      train30) in8 "$k" && staged train30 "$PR/$k/train30";;
      train_rest) in8 "$k" && [ "$src" != NeRCo ] && staged train_rest "$PR/$k/train_rest";;
      *) fail "모르는 SETS $s";;
    esac
  done
done
step "추론 끝"
