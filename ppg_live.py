"""
Live PPG from a MAX30102 (XIAO nRF52840 running firmware/ppg_stream or
firmware/ppg_imu_stream, which also sends MPU6050 acceleration).

Records your finger for a set time, then runs the same heart rate and
breathing rate pipeline used on BIDMC (ppg_vitals.py).

Run:
    python ppg_live.py                     # auto-picks the serial port, 64 s
    python ppg_live.py --port COM5 --seconds 96 --paced 12

--paced N: breathe in time with a steady pace of N breaths/min (for example
a metronome or a breathing app) and the script uses N as the reference.

Keep your finger still and resting lightly on the sensor. Pressing too hard
flattens the pulse.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import serial  # noqa: E402
from serial.tools import list_ports  # noqa: E402

import ppg_vitals as pv  # noqa: E402

FS = 100.0  # samples per second sent by the firmware
NO_FINGER_IR = 50000  # IR below this usually means no finger on the sensor
ACC_LSB_PER_G = 8192.0  # MPU6050 at +/-4 g


def pick_port(port):
    if port:
        return port
    ports = list(list_ports.comports())
    if len(ports) == 1:
        return ports[0].device
    names = ", ".join(p.device for p in ports) or "none"
    raise SystemExit(f"Pick the port with --port. Ports found: {names}")


def record(port, seconds, paced=None, phases=None):
    """Record red, IR (and acceleration if the firmware sends it).

    paced:  breathing pace for BREATHE IN / breathe out prompts.
    phases: list of (instruction, seconds) shown in turn, e.g. keep still / move.
    Returns red, ir, acc (acc is None if no accelerometer data came in).
    """
    if phases:
        seconds = sum(d for _, d in phases)
    n_needed = int(seconds * FS)
    red, ir, acc = [], [], []
    with serial.Serial(port, 115200, timeout=1) as ser:
        time.sleep(1.0)
        print(f"Recording {seconds:.0f} s from {port}. Keep your finger on the sensor.")
        if paced:
            print(f"Breathe with the prompts: {paced:g} breaths/min "
                  f"({30.0 / paced:.1f} s in, {30.0 / paced:.1f} s out).")
        for k in (3, 2, 1):
            print(f"  starting in {k}...")
            time.sleep(1.0)
        ser.reset_input_buffer()
        t_start = time.time()
        last_print = 0
        half_breath = 30.0 / paced if paced else None
        phase = -1
        bounds = np.cumsum([d for _, d in phases]) if phases else None
        step_idx, last_count = -1, None
        while len(ir) < n_needed:
            line = ser.readline().decode(errors="ignore").strip()
            if not line or line.startswith("#"):
                if line:
                    print(line)
                continue
            parts = line.split(",")
            if len(parts) not in (2, 5):
                continue
            try:
                vals = [int(x) for x in parts]
            except ValueError:
                continue
            r, i = vals[0], vals[1]
            red.append(r)
            ir.append(i)
            if len(vals) == 5:
                acc.append(vals[2:])
            elapsed = len(ir) / FS  # time from the sample count, so prompts match the data
            if phases:
                k = min(int(np.searchsorted(bounds, elapsed, side="right")), len(phases) - 1)
                if k != step_idx:
                    step_idx = k
                    print(f"\n=== {phases[k][0].upper()} for {phases[k][1]:.0f} s ===")
                left = int(np.ceil(bounds[k] - elapsed))
                if left != last_count and left % 5 == 0 and left > 0:
                    last_count = left
                    print(f"    {left} s")
            if half_breath:
                new_phase = int(elapsed // half_breath) % 2
                if new_phase != phase:
                    phase = new_phase
                    left = seconds - elapsed
                    word = ">>> BREATHE IN" if phase == 0 else "<<< breathe out"
                    print(f"{word:<18} {left:5.0f} s left")
            sec = int(elapsed)
            if sec != last_print and sec % 8 == 0:
                last_print = sec
                if i < NO_FINGER_IR:
                    print(f"  {sec:3d} s  IR={i}  (no finger?)")
                elif not half_breath and not phases:
                    print(f"  {sec:3d} s  IR={i}")
        took = time.time() - t_start
    print(f"Got {len(ir)} samples in {took:.1f} s ({len(ir) / took:.1f} Hz)")
    acc_arr = np.array(acc, float) if len(acc) == len(ir) and len(acc) > 0 else None
    if acc and acc_arr is None:
        print("Warning: accelerometer data was incomplete and is ignored.")
    return np.array(red, float), np.array(ir, float), acc_arr


def save_raw(path, red, ir, acc):
    cols = {"red": red, "ir": ir}
    if acc is not None:
        cols.update({"ax": acc[:, 0], "ay": acc[:, 1], "az": acc[:, 2]})
    pd.DataFrame(cols).to_csv(path, index=False)


def load_raw(path):
    raw = pd.read_csv(path)
    acc = raw[["ax", "ay", "az"]].values.astype(float) if {"ax", "ay", "az"} <= set(raw.columns) else None
    return raw["red"].values.astype(float), raw["ir"].values.astype(float), acc


def analyse(ir, fs):
    # Reflected light drops when blood volume rises, so flip the signal
    # to match the usual PPG shape (pulse peaks point up).
    ppg = -ir
    ppg_bp, ppg_lp, peaks, troughs = pv.detect_ppg_beats(ppg, fs)
    tp = peaks / fs
    riiv = ppg_lp[peaks]
    riav = ppg_lp[peaks] - ppg_lp[troughs]
    rifv_t, rifv = tp[1:], np.diff(tp)

    rows = []
    dur = len(ppg) / fs
    t0 = 0.0
    while t0 + pv.WIN_S <= dur + 1e-9:
        t1 = t0 + pv.WIN_S
        m = (tp >= t0) & (tp < t1)
        row = {
            "t_start_s": t0,
            "hr": pv.rate_from_intervals(tp[m]),
            "sqi": pv.ppg_sqi(ppg_bp, peaks[m], fs),
        }
        q3 = [pv.beat_series_rate(tp, riiv, t0, t1, with_quality=True),
              pv.beat_series_rate(tp, riav, t0, t1, with_quality=True),
              pv.beat_series_rate(rifv_t, rifv, t0, t1, with_quality=True)]
        row["rr_baseline"], row["rr_amplitude"], row["rr_beat_timing"] = (r for r, _ in q3)
        row["rr_fused"], row["rr_fused_agree"] = pv.fuse(
            [row["rr_baseline"], row["rr_amplitude"], row["rr_beat_timing"]])
        row["rr_cleanest"], row["q_cleanest"] = pv.pick_cleanest(q3)
        row["cleanest_from"] = ["baseline", "amplitude", "beat_timing"][
            int(np.argmax([q if np.isfinite(r) else -1 for r, q in q3]))]
        rows.append(row)
        t0 += pv.STEP_S
    return ppg_bp, ppg_lp, peaks, troughs, pd.DataFrame(rows)


def plot(ppg_lp, peaks, troughs, fs, table, out_png, paced):
    t = np.arange(len(ppg_lp)) / fs
    tp = peaks / fs
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(t, ppg_lp, color=pv.COLOR, lw=0.8)
    axes[0].plot(tp, ppg_lp[peaks], "o", ms=2.5, color="#C53030")
    axes[0].set_ylabel("PPG (IR)")
    axes[1].plot(tp, ppg_lp[peaks], "-", color=pv.COLOR, lw=1)
    axes[1].set_ylabel("Baseline")
    axes[2].plot(tp, ppg_lp[peaks] - ppg_lp[troughs], "-", color=pv.COLOR, lw=1)
    axes[2].set_ylabel("Amplitude")
    axes[3].plot(tp[1:], 60.0 / np.diff(tp), "-", color=pv.COLOR, lw=1)
    axes[3].set_ylabel("Heart rate\n(bpm)")
    axes[3].set_xlabel("Time (s)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    hr = table["hr"].median()
    rr = table["rr_cleanest"].median()
    title = f"Live MAX30102 on XIAO nRF52840: heart rate {hr:.0f} bpm, breathing {rr:.1f} breaths/min"
    if paced:
        title += f" (paced at {paced})"
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=None)
    ap.add_argument("--seconds", type=float, default=64)
    ap.add_argument("--paced", type=float, default=None, help="your paced breathing rate (breaths/min)")
    ap.add_argument("--out", default=os.path.join("results", "live"))
    ap.add_argument("--from-csv", default=None, help="re-analyse a saved recording instead of recording")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    if args.from_csv:
        red, ir, _ = load_raw(args.from_csv)
        stamp = os.path.splitext(os.path.basename(args.from_csv))[0].replace("raw_", "")
    else:
        red, ir, acc = record(pick_port(args.port), args.seconds, args.paced)
        save_raw(os.path.join(args.out, f"raw_{stamp}.csv"), red, ir, acc)

    if np.median(ir) < NO_FINGER_IR:
        print("Warning: IR level is low. Is your finger on the sensor?")

    _, ppg_lp, peaks, troughs, table = analyse(ir, FS)
    if args.paced:
        table["paced_rr"] = args.paced
        table["rr_error"] = table["rr_cleanest"] - args.paced
    table.to_csv(os.path.join(args.out, f"windows_{stamp}.csv"), index=False)

    print("\nPer 32 s window:")
    print(table.round(2).to_string(index=False))
    print(f"\nHeart rate: {table['hr'].median():.1f} bpm")
    print(f"Breathing rate (cleanest peak): {table['rr_cleanest'].median():.1f} breaths/min")
    if args.paced:
        print(f"Paced breathing: {args.paced} breaths/min, mean error "
              f"{table['rr_error'].abs().mean():.2f} breaths/min")

    png = os.path.join(args.out, f"live_{stamp}.png")
    plot(ppg_lp, peaks, troughs, FS, table, png, args.paced)
    print(f"Saved plot: {os.path.abspath(png)}")


if __name__ == "__main__":
    main()
