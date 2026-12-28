"""SID train long GT 161장 전부 (10-13, few-shot K 곡선용): Benchmark/NEW1024/SID/train/gt_all/<long 이름>.png
현상은 build_sid.develop 와 같음(camwb, no_auto_bright, 16bit, half_size, 긴 변 1024). 이미 있는 train/gt 64장은 복사.
"""
import os
import shutil
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 저장소 폴더
from dataset import build_sid as B                                        # noqa: E402

z = zipfile.ZipFile(B.ZIP)
strip = lambda p: p[2:] if p.startswith('./') else p
tr_long = sorted({strip(l.split()[1]) for l in z.read('Sony_train_list.txt').decode().strip().splitlines()})
d = os.path.join(B.OUT, 'train', 'gt_all')
os.makedirs(d, exist_ok=True)
fail = []
for i, l in enumerate(tr_long):
    stem = os.path.splitext(os.path.basename(l))[0] + '.png'
    p, old = os.path.join(d, stem), os.path.join(B.OUT, 'train', 'gt', stem)
    if os.path.exists(p):
        continue
    try:
        shutil.copy2(old, p) if os.path.exists(old) else B.develop(z, l, True).save(p)
    except Exception as e:                                                 # noqa: BLE001
        fail.append((l, repr(e)))
    if (i + 1) % 20 == 0:
        print(f'  {i + 1}/{len(tr_long)}', flush=True)
print('train long', len(tr_long), '저장', len(os.listdir(d)), '실패', len(fail), fail[:3])
