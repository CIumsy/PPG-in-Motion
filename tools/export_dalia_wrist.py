"""Save only the wrist data from each PPG-DaLiA subject into a small .npz file.

The full .pkl files hold chest signals too (over 1 GB each). The wrist part
(PPG, accelerometer, heart-rate labels, activity) is a few MB per subject,
which makes testing new heart-rate methods much faster.

    py tools\\export_dalia_wrist.py
"""
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import dalia_motion as dm  # noqa: E402

src = os.path.join(ROOT, "data", "dalia")
dst = os.path.join(ROOT, "data", "dalia_wrist")
os.makedirs(dst, exist_ok=True)

for path in dm.subject_files(src):
    name = os.path.splitext(os.path.basename(path))[0]
    bvp, acc, label, act = dm.load_subject(path)
    out = os.path.join(dst, name + ".npz")
    np.savez_compressed(out, bvp=bvp.astype(np.float32), acc=acc.astype(np.float32),
                        label=label.astype(np.float32), activity=act.astype(np.int16))
    print(f"{name}: {os.path.getsize(out) / 1e6:.1f} MB")
print("Done:", dst)
