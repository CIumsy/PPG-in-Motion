"""
Heart rate from wrist PPG during daily activities (PPG-DaLiA).

PPG-DaLiA: 15 people wearing a wrist PPG + accelerometer (Empatica E4) for about
2.5 hours each while sitting, climbing stairs, playing table soccer, cycling,
driving, eating, walking and working. Reference heart rate comes from a chest
ECG, given for 8 s windows every 2 s.

Four methods are compared on every window (an ablation):
  beat detection         time-domain pulse peaks (the BIDMC method)
  spectral peak          strongest PPG frequency
  spectral + tracking    stay close to the previous heart rate
  spectral + acc + tracking   also ignore PPG peaks that match movement peaks
  fused                  spectrum guided by beat detection, accelerometer and tracking

The fused method's settings were chosen on subjects S1-S7; the "held-out" rows
use only S8-S15, which played no part in choosing them.

Run:
    python dalia_motion.py --zip path\\to\\data.zip   (first time: extracts the .pkl files)
    python dalia_motion.py                            (afterwards)
    python dalia_motion.py --data-dir data\\dalia_wrist  (small wrist-only .npz files, faster)
Results go to results/dalia/.
"""

import argparse
import glob
import os
import pickle
import shutil
import tempfile
import zipfile

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import motion_hr as mh  # noqa: E402
import ppg_vitals as pv  # noqa: E402

FS_PPG = 64
FS_ACC = 32
FS_ACT = 4
WIN_S = 8
STEP_S = 2
ACC_LSB_PER_G = 64.0  # raw Empatica E4 units are 1/64 g (the DaLiA .pkl files are already in g)

ACTIVITIES = {0: "transition", 1: "sitting", 2: "stairs", 3: "table soccer", 4: "cycling",
              5: "driving", 6: "lunch", 7: "walking", 8: "working"}

METHODS = {
    "hr_beats": "Beat detection",
    "hr_plain": "Spectral peak",
    "hr_track": "Spectral + tracking",
    "hr_full": "Spectral + accelerometer + tracking",
    "hr_fused": "Fused (beats + spectral + accelerometer + tracking)",
}
TUNING_SUBJECTS = {f"S{k}" for k in range(1, 8)}  # used to choose the fused settings


# ---------------- data ----------------
def extract_pkls(zip_path, out_dir):
    """Pull the per-subject .pkl files out of the dataset zip (handles a zip inside a zip)."""
    os.makedirs(out_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            base = os.path.basename(name)
            if name.lower().endswith(".pkl") and base.upper().startswith("S"):
                target = os.path.join(out_dir, base)
                if not os.path.exists(target):
                    print(f"  extracting {base}")
                    with z.open(name) as src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
            elif name.lower().endswith(".zip") and "_E4" not in base and "RespiBAN" not in base:
                tmp = os.path.join(tempfile.gettempdir(), "dalia_inner_" + base)
                with z.open(name) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                try:
                    extract_pkls(tmp, out_dir)
                finally:
                    os.remove(tmp)


def subject_files(data_dir):
    files = glob.glob(os.path.join(data_dir, "S*.pkl")) or glob.glob(os.path.join(data_dir, "S*.npz"))
    return sorted(files, key=lambda p: int("".join(ch for ch in os.path.basename(p) if ch.isdigit()) or 0))


def acc_in_g(acc):
    """Return acceleration in g. Gravity alone is 1 g, or 64 in raw E4 units."""
    gravity = np.median(np.linalg.norm(acc, axis=1))
    return acc / ACC_LSB_PER_G if gravity > 8 else acc


def load_subject(path):
    if path.endswith(".npz"):
        d = np.load(path)
        return d["bvp"].astype(float), acc_in_g(d["acc"].astype(float)), d["label"].astype(float), d["activity"]
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    wrist = d["signal"]["wrist"]
    bvp = np.asarray(wrist["BVP"], float).ravel()
    acc = acc_in_g(np.asarray(wrist["ACC"], float).reshape(-1, 3))
    label = np.asarray(d["label"], float).ravel()
    act = np.asarray(d["activity"]).ravel()
    return bvp, acc, label, act


# ---------------- analysis ----------------
def analyse_subject(path):
    name = os.path.splitext(os.path.basename(path))[0]
    bvp, acc, label, act = load_subject(path)

    ppg_bp = mh.bandpass(bvp, FS_PPG)
    acc_bp = mh.bandpass(acc, FS_ACC)
    _, _, beat_pk, _ = pv.detect_ppg_beats(bvp, FS_PPG)
    beat_t = beat_pk / FS_PPG

    trackers = {
        "hr_track": mh.HRTracker(use_acc=False, use_tracking=True),
        "hr_full": mh.HRTracker(use_acc=True, use_tracking=True),
    }
    fused = mh.FusedTracker()
    n_ppg, n_acc = WIN_S * FS_PPG, WIN_S * FS_ACC
    rows = []
    for i, ref in enumerate(label):
        a0, b0 = i * STEP_S * FS_PPG, i * STEP_S * FS_ACC
        if a0 + n_ppg > len(ppg_bp) or b0 + n_acc > len(acc_bp):
            break
        ppg_w = ppg_bp[a0:a0 + n_ppg]
        acc_w = acc_bp[b0:b0 + n_acc]
        t0 = i * STEP_S
        acts = act[i * STEP_S * FS_ACT:(i * STEP_S + WIN_S) * FS_ACT]
        hr_beats = pv.rate_from_intervals(beat_t[(beat_t >= t0) & (beat_t < t0 + WIN_S)])
        row = {
            "subject": name,
            "window": i,
            "t_start_s": t0,
            "activity": ACTIVITIES.get(int(np.bincount(acts.astype(int)).argmax()) if len(acts) else 0, "?"),
            "motion_g": mh.motion_rms(acc_w),
            "ref_hr": ref,
            "hr_beats": hr_beats,
            "hr_plain": mh.plain_peak_hr(ppg_w, FS_PPG),
            "hr_track": trackers["hr_track"].update(ppg_w, FS_PPG),
            "hr_full": trackers["hr_full"].update(ppg_w, FS_PPG, acc_w, FS_ACC),
            "hr_fused": fused.update(ppg_w, FS_PPG, acc_w, FS_ACC, hr_beats),
        }
        rows.append(row)
    return rows


def mae_table(df, by=None):
    out = []
    groups = [("all", df)] if by is None else list(df.groupby(by))
    for g, sub in groups:
        row = {"group": g, "windows": len(sub)}
        for m, label in METHODS.items():
            err = (sub[m] - sub["ref_hr"]).abs()
            row[label] = float(err.mean())
        out.append(row)
    return pd.DataFrame(out)


# ---------------- plots ----------------
def plot_by_activity(table, out):
    t = table[table["group"] != "transition"].sort_values("Spectral peak")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(y - 0.2, t["Spectral peak"], height=0.4, color=pv.COLOR_2, label="Spectral peak")
    ax.barh(y + 0.2, t[METHODS["hr_fused"]], height=0.4, color=pv.COLOR, label=METHODS["hr_fused"])
    ax.set_yticks(y, t["group"])
    ax.set_xlabel("Mean absolute error (bpm)")
    ax.set_title("Wrist PPG heart rate error by activity (PPG-DaLiA)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "hr_error_by_activity.png"), dpi=150)
    plt.close(fig)


def plot_example(df, out, subject=None):
    subject = subject or df["subject"].iloc[0]
    s = df[df["subject"] == subject]
    t = s["t_start_s"] / 60.0
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, s["hr_plain"], ".", ms=2, color=pv.COLOR_2, label="Spectral peak")
    ax.plot(t, s["hr_fused"], "-", lw=1, color=pv.COLOR, label=METHODS["hr_fused"])
    ax.plot(t, s["ref_hr"], "-", lw=1, color="#C53030", label="ECG reference")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Heart rate (bpm)")
    ax.set_title(f"{subject}: heart rate through daily activities")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "hr_example_subject.png"), dpi=150)
    plt.close(fig)


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", default=None, help="path to the PPG-DaLiA data.zip (first run only)")
    ap.add_argument("--data-dir", default=os.path.join("data", "dalia"))
    ap.add_argument("--out", default=os.path.join("results", "dalia"))
    ap.add_argument("--subjects", type=int, default=15, help="how many subjects to use")
    args = ap.parse_args()

    if args.zip:
        print(f"Extracting subject files from {args.zip} (one time only)...")
        extract_pkls(args.zip, args.data_dir)
    files = subject_files(args.data_dir)[:args.subjects]
    if not files:
        raise SystemExit(f"No S*.pkl or S*.npz files in {args.data_dir}. Run with --zip path\\to\\data.zip first.")
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for f in files:
        rows += analyse_subject(f)
        print(f"{os.path.basename(f)} done")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "windows.csv"), index=False)

    overall = mae_table(df)
    moving = mae_table(df[df["motion_g"] > mh.MOTION_RMS_G]).assign(group="while moving")
    still = mae_table(df[df["motion_g"] <= mh.MOTION_RMS_G]).assign(group="while still")
    held = df[~df["subject"].isin(TUNING_SUBJECTS)]
    parts = [overall, still, moving]
    if len(held) and len(held) < len(df):
        parts += [mae_table(held).assign(group="held-out S8-S15"),
                  mae_table(held[held["motion_g"] > mh.MOTION_RMS_G]).assign(group="held-out, moving")]
    summary = pd.concat(parts, ignore_index=True)
    by_act = mae_table(df, by="activity")
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    by_act.to_csv(os.path.join(args.out, "by_activity.csv"), index=False)

    pd.set_option("display.width", 160)
    print("\nHEART RATE MAE (bpm) vs ECG")
    print(summary.round(2).to_string(index=False))
    print("\nBY ACTIVITY")
    print(by_act.round(2).to_string(index=False))

    plot_by_activity(by_act, args.out)
    plot_example(df, args.out)
    print(f"\nSaved tables and plots to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
