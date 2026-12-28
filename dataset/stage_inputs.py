"""사전학습 모델 추론에 넣을 입력을 폴더별로 모음 (하드 링크라 디스크를 더 쓰지 않음)

  cache/stage/test/<출력 폴더 이름>/          8개 데이터셋 test 입력
  cache/stage/train30/<입력 상대 경로>        학습 목록 dataset/train_lists/train30
  cache/stage/train_rest/<입력 상대 경로>     학습 목록 dataset/train_lists/train_rest
각 폴더의 dirs.txt = 추론 단위 폴더 목록 (scripts/infer_baselines.sh 가 읽음)
사용: python dataset/stage_inputs.py [test] [train30] [train_rest]   (생략하면 셋 다)
"""
import collections
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 저장소 폴더
from dataset import pairs as D                                            # noqa: E402
from utils import paths as P                                              # noqa: E402


def jobs(kind):
    """→ [(원본 경로, 모음 폴더 안 상대 경로)]"""
    if kind == 'test':
        return [(it['inp'], D.pred_tag(it) + '/' + os.path.basename(it['inp'])) for it in D.eval_items()]
    d = P.LISTS[kind]
    xs = [ln.split(',')[0].strip() for f in sorted(os.listdir(d)) for ln in open(os.path.join(d, f), encoding='utf-8') if ln.strip()]
    return [(P.data_path(x), x) for x in xs]


def stage(kind, out=P.STAGE):
    st, n = os.path.join(out, kind), collections.Counter()
    for src, rel in jobs(kind):
        dst = os.path.join(st, rel)
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        n[os.path.dirname(rel)] += 1
    with open(os.path.join(st, 'dirs.txt'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write(''.join(d + '\n' for d in sorted(n)))
    print(f'{kind}: 폴더 {len(n)}개, 입력 {sum(n.values())}장 → {st}')


if __name__ == '__main__':
    for k in sys.argv[1:] or ('test', 'train30', 'train_rest'):
        stage(k)
