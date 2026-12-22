"""
Live motion test: MAX30102 + MPU6050 on XIAO nRF52840 (firmware/ppg_imu_stream).

Guides you through: keep still, move your hand, keep still. Then compares
heart rate methods during the movement:
  beat detection, spectral peak, spectral + tracking,
  spectral + accelerometer + tracking (motion_hr.py)

There is no ECG here, so the reference is approximate: heart rate measured
during the still parts (when PPG is clean), joined by a straight line across
the moving part. Heart rate can rise a little while moving, so small errors
are expected even for a perfect method.

Setup: tape the MAX30102 to your fingertip and the MPU6050 to the back of the
same finger or hand, so both move together.

Run:
    python motion_live.py --port COM7
    python motion_live.py --from-csv results\\motion\\raw_XXXX.csv   (re-analyse)
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import motion_hr as mh  # noqa: E402
import ppg_live as pl  # noqa: E402
import ppg_vitals as pv  # noqa: E402

WIN_S, STEP_S = 8, 2
METHODS = {
    "hr_beats": "Beat detection",
    "hr_plain": "Spectral peak",
    "hr_track": "Spectral + tracking",
    "hr_full": "Spectral + accelerometer + tracking",
    "hr_fused": "Fused",
}


def phase_plan(still_s, move_s):
    return [("keep still", still_s),
            ("move your hand: wave it up and down, about 2 times a second", move_s),
            ("keep still", still_s)]


def analyse(ir, acc_raw, fs, plan):
    ppg = -ir  # flip so pulse peaks point up
    ppg_bp = mh.bandpass(ppg, fs)
    acc_g = acc_raw / pl.ACC_LSB_PER_G
    acc_bp = mh.bandpass(acc_g, fs)
    _, _, peaks, _ = pv.detect_ppg_beats(ppg, fs)
    tb = peaks / fs

    bounds = np.cumsum([d for _, d in plan])
    n = int(WIN_S * fs)
    trackers = {"hr_track": mh.HRTracker(use_acc=False), "hr_full": mh.HRTracker(use_acc=True)}
    fused = mh.FusedTracker()
    rows = []
    i = 0
    while i * STEP_S * fs + n <= len(ppg_bp):
        a = int(i * STEP_S * fs)
        t0 = i * STEP_S
        mid = t0 + WIN_S / 2
        k = min(int(np.searchsorted(bounds, mid, side="right")), len(plan) - 1)
        ppg_w, acc_w = ppg_bp[a:a + n], acc_bp[a:a + n]
        hr_beats = pv.rate_from_intervals(tb[(tb >= t0) & (tb < t0 + WIN_S)])
        rows.append({
            "t_start_s": t0,
            "t_mid_s": mid,
            "phase": "move" if k == 1 else "still",
            "motion_g": mh.motion_rms(acc_w),
            "hr_beats": hr_beats,
            "hr_plain": mh.plain_peak_hr(ppg_w, fs),
            "hr_track": trackers["hr_track"].update(ppg_w, fs),
            "hr_full": trackers["hr_full"].update(ppg_w, fs, acc_w, fs),
            "hr_fused": fused.update(ppg_w, fs, acc_w, fs, hr_beats),
        })
        i += 1
    df = pd.DataFrame(rows)

    # Approximate reference: beat-detected heart rate from windows that lie fully
    # inside a still phase and show little movement, joined across the move.
    move_start, move_end = bounds[0], bounds[1]
    fully_still = ((df["t_start_s"] + WIN_S <= move_start) | (df["t_start_s"] >= move_end)) & \
                  (df["motion_g"] <= mh.MOTION_RMS_G)
    ref_pts = df[fully_still & df["hr_beats"].notna()]
    if len(ref_pts) >= 2:
        df["ref_hr"] = np.interp(df["t_mid_s"], ref_pts["t_mid_s"], ref_pts["hr_beats"])
    else:
        df["ref_hr"] = np.nan
    df["ref_from_still"] = fully_still
    return df, acc_g


def summarise(df):
    out = []
    for name, sub in (("still", df[df["ref_from_still"]]), ("move", df[df["phase"] == "move"])):
        row = {"part": name, "windows": len(sub), "motion_g": sub["motion_g"].mean()}
        for m, label in METHODS.items():
            row[label] = float((sub[m] - sub["ref_hr"]).abs().mean())
        out.append(row)
    return pd.DataFrame(out)


def plot(df, acc_g, fs, plan, out_png):
    bounds = np.cumsum([d for _, d in plan])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    for ax in (ax1, ax2):
        ax.axvspan(bounds[0], bounds[1], color="#EDF2F7")
        ax.spines[["top", "right"]].set_visible(False)
    ax1.plot(df["t_mid_s"], df["ref_hr"], "--", color="#C53030", lw=1, label="Reference (from still parts)")
    ax1.plot(df["t_mid_s"], df["hr_plain"], "o", ms=3, color=pv.COLOR_2, label="Spectral peak")
    ax1.plot(df["t_mid_s"], df["hr_full"], "-o", ms=3, lw=1.2, color=pv.COLOR,
             label="Spectral + accelerometer + tracking")
    ax1.set_ylabel("Heart rate (bpm)")
    ax1.legend(frameon=False, fontsize=8, loc="upper left")
    ax1.set_title("Live MAX30102 + MPU6050 on XIAO nRF52840: heart rate while still and moving (shaded)")
    t = np.arange(len(acc_g)) / fs
    mag = np.linalg.norm(acc_g, axis=1)
    ax2.plot(t, mag, color=pv.COLOR_2, lw=0.6)
    ax2.set_ylabel("Acceleration (g)")
    ax2.set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=None)
    ap.add_argument("--still", type=float, default=24, help="seconds still, before and after")
    ap.add_argument("--move", type=float, default=24, help="seconds moving")
    ap.add_argument("--out", default=os.path.join("results", "motion"))
    ap.add_argument("--from-csv", default=None)
    args = ap.parse_args()

    plan = phase_plan(args.still, args.move)
    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    if args.from_csv:
        _, ir, acc = pl.load_raw(args.from_csv)
        stamp = os.path.splitext(os.path.basename(args.from_csv))[0].replace("raw_", "")
    else:
        red, ir, acc = pl.record(pl.pick_port(args.port), 0, phases=plan)
        pl.save_raw(os.path.join(args.out, f"raw_{stamp}.csv"), red, ir, acc)
    if acc is None:
        raise SystemExit("No accelerometer data. Flash firmware/ppg_imu_stream and check the MPU6050 wiring.")
    if np.median(ir) < pl.NO_FINGER_IR:
        print("Warning: IR level is low. Is your finger on the sensor?")

    df, acc_g = analyse(ir, acc, pl.FS, plan)
    df.to_csv(os.path.join(args.out, f"windows_{stamp}.csv"), index=False)
    summary = summarise(df)
    summary.to_csv(os.path.join(args.out, f"summary_{stamp}.csv"), index=False)

    pd.set_option("display.width", 160)
    print("\nPer 8 s window (every 2 s):")
    print(df[["t_start_s", "phase", "motion_g", "ref_hr"] + list(METHODS)].round(1).to_string(index=False))
    print("\nMean absolute error vs approximate reference (bpm):")
    print(summary.round(2).to_string(index=False))
    png = os.path.join(args.out, f"motion_{stamp}.png")
    plot(df, acc_g, pl.FS, plan, png)
    print(f"Saved plot: {os.path.abspath(png)}")


if __name__ == "__main__":
    main()
