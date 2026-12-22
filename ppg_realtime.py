"""
Real-time heart rate and breathing rate from the MAX30102 (+ optional MPU6050).

Prints a new reading every 2 s while you wear the sensor:
  heart rate     from the last 8 s, fused method (beats + spectrum + accelerometer + tracking)
  breathing rate from the last 32 s, cleanest of the three PPG breathing signals,
                 shown only when the beats look clean enough to trust
  motion         how much the hand is moving (g), if the MPU6050 is connected

Run:
    python ppg_realtime.py --port COM7
    python ppg_realtime.py --replay results/motion/raw_20261221_233804.csv   (replay a saved recording)
Readings are also saved to results/realtime/.
"""

import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

import motion_hr as mh
import ppg_live as pl
import ppg_vitals as pv

FS = pl.FS
UPDATE_S = 2        # new reading every 2 s
HR_WIN_S = 8        # heart rate window, same as the PPG-DaLiA benchmark
RR_WIN_S = pv.WIN_S  # breathing window (32 s), same as the BIDMC benchmark
BUFFER_S = RR_WIN_S + 4


# ---------------- sources ----------------
def serial_source(port):
    """Yield (red, ir, acc or None) for every sample from the board."""
    import serial
    with serial.Serial(port, 115200, timeout=1) as ser:
        time.sleep(1.0)
        ser.reset_input_buffer()
        while True:
            line = ser.readline().decode(errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) not in (2, 5):
                continue
            try:
                vals = [int(x) for x in parts]
            except ValueError:
                continue
            yield vals[0], vals[1], (vals[2:] if len(vals) == 5 else None)


def replay_source(path, speed):
    """Yield samples from a saved recording. speed 1 = real time, 0 = as fast as possible."""
    red, ir, acc = pl.load_raw(path)
    t0 = time.time()
    for k in range(len(ir)):
        if speed > 0:
            wait = t0 + k / (FS * speed) - time.time()
            if wait > 0:
                time.sleep(wait)
        yield red[k], ir[k], (acc[k] if acc is not None else None)


# ---------------- one reading ----------------
class Realtime:
    def __init__(self):
        self.ir, self.acc = [], []
        self.fused = mh.FusedTracker()
        self.n_seen = 0

    def add(self, ir, acc):
        self.ir.append(ir)
        self.acc.append(acc)
        self.n_seen += 1
        keep = int(BUFFER_S * FS)
        if len(self.ir) > keep:
            del self.ir[:len(self.ir) - keep]
            del self.acc[:len(self.acc) - keep]

    def reading(self):
        t_now = self.n_seen / FS
        ir = np.array(self.ir, float)
        out = {"t_s": t_now, "hr": np.nan, "rr": np.nan, "rr_sure": False, "motion_g": np.nan,
               "quality": np.nan, "status": ""}
        if np.median(ir[-int(FS):]) < pl.NO_FINGER_IR:
            out["status"] = "no finger"
            self.fused = mh.FusedTracker()
            return out
        n_hr = int(HR_WIN_S * FS)
        if len(ir) < n_hr:
            out["status"] = "warming up"
            return out

        ppg = -ir  # pulse peaks point up
        ppg_bp, ppg_lp, peaks, troughs = pv.detect_ppg_beats(ppg, FS)
        tp = peaks / FS
        t_end = len(ppg) / FS

        acc_w = None
        if all(a is not None for a in self.acc[-n_hr:]):
            acc_g = np.array(self.acc, float) / pl.ACC_LSB_PER_G
            acc_w = mh.bandpass(acc_g, FS)[-n_hr:]
            out["motion_g"] = mh.motion_rms(acc_w)

        m = tp >= t_end - HR_WIN_S
        beat_hr = pv.rate_from_intervals(tp[m])
        ppg_w = mh.bandpass(ppg, FS)[-n_hr:]
        out["hr"] = self.fused.update(ppg_w, FS, acc_w, FS, beat_hr)
        out["quality"] = pv.ppg_sqi(ppg_bp, peaks[m], FS)

        # Breathing needs 32 s of clean beats
        if t_end >= RR_WIN_S:
            t0 = t_end - RR_WIN_S
            mw = tp >= t0
            sqi = pv.ppg_sqi(ppg_bp, peaks[mw], FS)
            moving = False
            if all(a is not None for a in self.acc[-int(RR_WIN_S * FS):]):
                acc_rr = mh.bandpass(np.array(self.acc, float) / pl.ACC_LSB_PER_G, FS)[-int(RR_WIN_S * FS):]
                moving = mh.motion_rms(acc_rr) > mh.MOTION_RMS_G
            if sqi >= pv.SQI_MIN and not moving:
                riiv = ppg_lp[peaks]
                riav = ppg_lp[peaks] - ppg_lp[troughs]
                q3 = [pv.beat_series_rate(tp, riiv, t0, t_end, with_quality=True),
                      pv.beat_series_rate(tp, riav, t0, t_end, with_quality=True),
                      pv.beat_series_rate(tp[1:], np.diff(tp), t0, t_end, with_quality=True)]
                out["rr"], _ = pv.pick_cleanest(q3)
                _, agree = pv.fuse([r for r, _ in q3])
                out["rr_sure"] = bool(np.isfinite(agree))
            else:
                out["status"] = "movement in last 32 s, breathing paused" if moving else "signal noisy, breathing paused"
        else:
            out["status"] = f"breathing in {RR_WIN_S - t_end:.0f} s"
        return out


def fmt(r):
    t = f"{int(r['t_s'] // 60)}:{int(r['t_s'] % 60):02d}"
    hr = f"{r['hr']:5.0f} bpm" if np.isfinite(r["hr"]) else "    -- bpm"
    if np.isfinite(r["rr"]):
        rr = f"{r['rr']:5.1f} /min" + (" (sure)" if r["rr_sure"] else "       ")
    else:
        rr = "   -- /min       "
    mot = f"  motion {r['motion_g']:.2f} g" if np.isfinite(r["motion_g"]) else ""
    st = f"  [{r['status']}]" if r["status"] else ""
    return f"{t}  HR {hr}   breathing {rr}{mot}{st}"


def run(source, out_csv=None, quiet=False):
    rt = Realtime()
    rows = []
    step = int(UPDATE_S * FS)
    try:
        for _, ir, acc in source:
            rt.add(ir, acc)
            if rt.n_seen % step == 0:
                r = rt.reading()
                rows.append(r)
                if not quiet:
                    print(fmt(r), flush=True)
    except KeyboardInterrupt:
        pass
    df = pd.DataFrame(rows)
    if out_csv and len(df):
        df.to_csv(out_csv, index=False)
        print(f"\nSaved readings to {os.path.abspath(out_csv)}")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default=None)
    ap.add_argument("--replay", default=None, help="saved raw_*.csv to replay instead of the sensor")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed (0 = as fast as possible)")
    ap.add_argument("--out", default=os.path.join("results", "realtime"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.replay:
        source = replay_source(args.replay, args.speed)
        print(f"Replaying {args.replay}")
    else:
        port = pl.pick_port(args.port)
        source = serial_source(port)
        print(f"Reading from {port}. Put your finger on the sensor. Ctrl+C to stop.")
    run(source, os.path.join(args.out, f"realtime_{stamp}.csv"), args.quiet)


if __name__ == "__main__":
    sys.exit(main())
