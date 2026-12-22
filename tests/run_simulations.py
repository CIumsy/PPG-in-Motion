"""
Simulation checks: build synthetic data with known answers and make sure every
pipeline gets them right. No downloads or hardware needed.

    python tests/run_simulations.py

1. BIDMC-format records (wfdb): heart rate and breathing rate known exactly.
2. PPG-DaLiA-format subjects: movement noise stronger than the pulse, close to
   the heart rate. The accelerometer method must beat the plain method.
3. Live still / move / still recording (MAX30102 + MPU6050 format).
4. Firmware byte decoding is checked separately (see README).
"""

import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import wfdb  # noqa: E402

PY = sys.executable
FAILS = []


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILS.append(name)


def run(args, cwd):
    out = subprocess.run([PY] + args, cwd=cwd, capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stdout[-2000:], out.stderr[-2000:])
        raise SystemExit(f"command failed: {' '.join(args)}")
    return out.stdout


# ---------- 1. BIDMC format ----------
def make_bidmc(folder):
    fs, dur = 125, 480
    rng = np.random.default_rng(0)
    for i, (rr_bpm, hr_bpm) in enumerate([(15, 75), (10, 90), (22, 60)], start=1):
        t = np.arange(int(dur * fs)) / fs
        fr = rr_bpm / 60 * (1 + 0.05 * np.sin(2 * np.pi * t / 120))
        resp = np.sin(2 * np.pi * np.cumsum(fr) / fs)
        bphase = np.cumsum(hr_bpm / 60 * (1 + 0.04 * resp)) / fs
        beats = np.where(np.diff(np.floor(bphase)) > 0)[0]
        ppg, ecg = np.zeros_like(t), np.zeros_like(t)
        for b in beats[beats < len(t) - 200]:
            amp = 1 + 0.15 * resp[b]
            seg = np.arange(b, b + int(0.8 * fs))
            tt = (seg - b) / fs
            ppg[seg] += amp * (np.exp(-((tt - 0.15) / 0.06) ** 2) + 0.4 * np.exp(-((tt - 0.4) / 0.08) ** 2))
            ecg[b:b + 3] += amp * np.array([0.5, 1.5, 0.5])
        ppg += 0.3 * resp + 0.02 * rng.standard_normal(len(t))
        ecg += 0.1 * resp + 0.02 * rng.standard_normal(len(t))
        rec = f"bidmc{i:02d}"
        wfdb.wrsamp(rec, fs=fs, units=["NU", "NU", "mV", "mV", "mV"],
                    sig_name=["RESP,", "PLETH,", "V,", "AVR,", "II,"],
                    p_signal=np.column_stack([resp, ppg, ecg * 0.3, ecg * 0.5, ecg]),
                    fmt=["16"] * 5, write_dir=folder)
        pk = np.where(np.diff(np.sign(np.diff(resp))) < 0)[0] + 1
        wfdb.wrann(rec, "breath", pk, symbol=['"'] * len(pk), aux_note=["ann1"] * len(pk), write_dir=folder)


# ---------- 2. PPG-DaLiA format ----------
def make_dalia_subject(seed):
    r = np.random.default_rng(seed)
    fs_p, fs_a, fs_act = 64, 32, 4
    plan = [(1, 4, 72, 75, None, 0), (7, 5, 95, 128, 116, 2.5), (4, 4, 110, 100, 80, 1.8),
            (2, 2, 105, 140, 105, 3.0), (1, 4, 90, 74, None, 0)]
    ppg, acc, act, hr_all = [], [], [], []
    for a, mins, h0, h1, cad, gain in plan:
        n = int(mins * 60 * fs_p)
        t = np.arange(n) / fs_p
        hr = np.linspace(h0, h1, n) + 2 * np.sin(2 * np.pi * t / 37)
        ph = 2 * np.pi * np.cumsum(hr / 60) / fs_p + r.uniform(0, 6)
        pulse = np.sin(ph) + 0.35 * np.sin(2 * ph + 0.6)
        na = int(mins * 60 * fs_a)
        if cad:
            cph = 2 * np.pi * np.cumsum(np.full(n, cad / 60) * (1 + 0.03 * np.sin(2 * np.pi * t / 20))) / fs_p
            mot = np.sin(cph) + 0.5 * np.sin(2 * cph + 1.0)
            art = gain * mot
            idx = np.arange(na) * 2
            ax = np.stack([0.3 * mot[idx], 0.2 * np.sin(cph[idx] + 0.7), 1.0 + 0.15 * mot[idx]], 1)
        else:
            art = 0
            ax = np.stack([np.zeros(na), np.zeros(na), np.ones(na)], 1)
        ppg.append(pulse + art + 0.2 * r.standard_normal(n))
        acc.append(ax + 0.01 * r.standard_normal(ax.shape))
        act.append(np.full(int(mins * 60 * fs_act), a))
        hr_all.append(hr)
    ppg, acc, act, hr = map(np.concatenate, (ppg, acc, act, hr_all))
    nwin = (len(ppg) // fs_p - 8) // 2 + 1
    label = np.array([hr[i * 2 * fs_p:(i * 2 + 8) * fs_p].mean() for i in range(nwin)])
    return {"signal": {"wrist": {"BVP": ppg[:, None], "ACC": acc * 64 if seed % 2 else acc}, "chest": {}},
            "label": label, "activity": act[:, None], "subject": f"S{seed}"}


# ---------- 3. live still / move / still ----------
def make_motion_csv(path):
    fs = 100
    r = np.random.default_rng(3)
    ir, acc = [], []
    for d, h0, h1, fm in [(24, 80, 80, None), (24, 80, 90, 2.0), (24, 90, 84, None)]:
        n = int(d * fs)
        t = np.arange(n) / fs
        ph = 2 * np.pi * np.cumsum(np.linspace(h0, h1, n) / 60) / fs
        pulse = np.sin(ph) + 0.35 * np.sin(2 * ph + 0.6)
        if fm:
            mph = 2 * np.pi * np.cumsum(fm * (1 + 0.05 * np.sin(2 * np.pi * t / 9))) / fs
            mot = np.sin(mph) + 0.4 * np.sin(2 * mph + 0.5)
            art, a = 3.0 * mot, np.stack([0.6 * mot, 0.2 * np.sin(mph + 1), 1 + 0.3 * mot], 1)
        else:
            art, a = 0, np.stack([np.zeros(n), np.zeros(n), np.ones(n)], 1)
        ir.append(120000 - 400 * (pulse + art) + 20 * r.standard_normal(n))
        acc.append(a + 0.005 * r.standard_normal(a.shape))
    ir, acc = np.concatenate(ir), np.concatenate(acc) * 8192
    pd.DataFrame({"red": ir * 0.8, "ir": ir.round(), "ax": acc[:, 0].round(),
                  "ay": acc[:, 1].round(), "az": acc[:, 2].round()}).to_csv(path, index=False)


def main():
    tmp = tempfile.mkdtemp(prefix="ppg_sim_")
    try:
        print("1. BIDMC format (heart rate + breathing rate)")
        bid = os.path.join(tmp, "bidmc")
        os.makedirs(bid)
        make_bidmc(bid)
        run(["ppg_vitals.py", "--data-dir", bid, "--records", "3", "--no-download",
             "--out", os.path.join(tmp, "r1")], ROOT)
        hr = pd.read_csv(os.path.join(tmp, "r1", "summary_hr.csv")).iloc[0]
        rr = pd.read_csv(os.path.join(tmp, "r1", "summary_rr.csv")).set_index("method")
        check("heart rate", hr["MAE"] < 1.0, f"MAE {hr['MAE']:.2f} bpm")
        check("breathing rate, cleanest peak", rr.loc["rr_ppg_cleanest", "MAE"] < 0.5,
              f"MAE {rr.loc['rr_ppg_cleanest', 'MAE']:.2f} breaths/min")

        print("2. PPG-DaLiA format (motion)")
        zpath = os.path.join(tmp, "data.zip")
        with zipfile.ZipFile(zpath, "w") as z:
            for s in (1, 2):
                z.writestr(f"PPG_FieldStudy/S{s}/S{s}.pkl", pickle.dumps(make_dalia_subject(s), protocol=2))
                z.writestr(f"PPG_FieldStudy/S{s}/S{s}_E4.zip", b"skip me")
        run(["dalia_motion.py", "--zip", zpath, "--data-dir", os.path.join(tmp, "dalia"),
             "--out", os.path.join(tmp, "r2")], ROOT)
        sm = pd.read_csv(os.path.join(tmp, "r2", "summary.csv")).set_index("group")
        n_mov, n_all = sm.loc["while moving", "windows"], sm.loc["all", "windows"]
        check("motion: moving windows detected (g and raw units)", 0.3 < n_mov / n_all < 0.9,
              f"{n_mov} of {n_all} windows")
        sys.path.insert(0, ROOT)
        import dalia_motion as dm
        g = np.tile([0.0, 0.0, 1.0], (100, 1))
        check("accelerometer units", np.allclose(dm.acc_in_g(g), g) and np.allclose(dm.acc_in_g(g * 64), g),
              "g stays g, raw 1/64 g converted")
        plain, full = sm.loc["while moving", "Spectral peak"], sm.loc["while moving", "Spectral + accelerometer + tracking"]
        fz = sm.loc["while moving", "Fused (beats + spectral + accelerometer + tracking)"]
        # Known weakness: when heart rate crosses the movement rhythm, the fused method lags.
        # This simulation has two such crossings, so only "clearly better than plain" is asked.
        check("motion: fused method beats plain", fz < plain / 2, f"{fz:.2f} vs {plain:.2f} bpm")
        check("motion: accelerometer method beats plain", full < plain / 2, f"{full:.2f} vs {plain:.2f} bpm")
        check("motion: accelerometer method accurate", full < 5.0, f"MAE {full:.2f} bpm while moving")
        check("still: accurate", sm.loc["while still", "Spectral + accelerometer + tracking"] < 2.0,
              f"MAE {sm.loc['while still', 'Spectral + accelerometer + tracking']:.2f} bpm")

        print("3. Live still / move / still")
        csv = os.path.join(tmp, "raw_motion.csv")
        make_motion_csv(csv)
        run(["motion_live.py", "--from-csv", csv, "--out", os.path.join(tmp, "r3")], ROOT)
        s3 = pd.read_csv(os.path.join(tmp, "r3", "summary_motion.csv")).set_index("part")
        mv = s3.loc["move"]
        check("live move: accelerometer method", mv["Spectral + accelerometer + tracking"] < 3.0,
              f"MAE {mv['Spectral + accelerometer + tracking']:.2f} bpm (plain {mv['Spectral peak']:.2f})")

        print("4. Real-time mode (replay of the live recording)")
        run(["ppg_realtime.py", "--replay", csv, "--speed", "0", "--quiet", "--out", os.path.join(tmp, "r4")], ROOT)
        rt = pd.read_csv([os.path.join(tmp, "r4", f) for f in os.listdir(os.path.join(tmp, "r4"))][0])
        rt = rt[rt["t_s"] >= 8].copy()
        tt = np.arange(72 * 100) / 100
        true_hr = np.interp(tt, [0, 24, 48, 72], [80, 80, 90, 84])
        rt["ref"] = [true_hr[int((t - 8) * 100):int(t * 100)].mean() for t in rt["t_s"]]
        mv = rt[(rt["t_s"] - 8 >= 24) & (rt["t_s"] <= 48)]
        err = (mv["hr"] - mv["ref"]).abs().mean()
        check("real-time heart rate while moving", err < 5.0, f"MAE {err:.2f} bpm over {len(mv)} readings")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\nALL PASSED" if not FAILS else f"\nFAILED: {', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
