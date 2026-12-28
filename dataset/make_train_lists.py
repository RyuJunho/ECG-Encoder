"""어댑터 1차 학습 목록: 데이터셋마다 train 의 30% 이하 (test 미사용, LOLv1 eval15 와 같은 장면 제외)

출력: dataset/train_lists/train30/<데이터셋>.txt — 줄마다 "입력 경로,정답 경로" (HVR_SSLE 기준 논리 키)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 저장소 폴더
from dataset import pairs as D                                            # noqa: E402
from utils import paths as P                                              # noqa: E402

OUT = P.LISTS['train30']


def main():
    os.makedirs(OUT, exist_ok=True)
    by = D.by_dataset(D.fewshot_pairs()[0])
    for n, d in by.items():
        v = sorted(d)
        D.write_list(os.path.join(OUT, f'{n}.txt'), v)
        print(f'{n:12s} {len(v):5d}  예: {v[0][0]}')
    print('합계', sum(len(d) for d in by.values()))


if __name__ == '__main__':
    main()
