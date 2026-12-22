"""
PPG in Motion: heart rate and breathing rate at rest (BIDMC)

Heart rate and breathing rate from fingertip PPG, checked against reference
measurements on the BIDMC dataset (53 recordings, 8 minutes each, 125 Hz):
  - heart rate reference: R-peaks detected in ECG lead II
  - breathing rate reference: breaths marked by hand (annotator 1)

Breathing rate is estimated from three ways breathing changes the PPG:
  RIIV  baseline (intensity) of each pulse
  RIAV  amplitude of each pulse (peak minus preceding trough)
  RIFV  timing between beats (respiratory sinus arrhythmia)
The three are fused into one estimate. For comparison, the same is done on
ECG (R-peak amplitude and R-R intervals).

Run:
    python ppg_vitals.py
The first run downloads BIDMC from PhysioNet into data/bidmc.
Results (CSV tables and plots) go to results/.
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy import signal
from scipy.interpolate import interp1d

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import wfdb  # noqa: E402

warnings.filterwarnings("ignore", category=DeprecationWarning)

# ---------------- settings ----------------
DB = "bidmc"
N_RECORDS = 53
WIN_S = 32          # analysis window length (s)
STEP_S = 16         # window step (s), 50% overlap
SERIES_FS = 4.0     # resample rate for beat-to-beat series (Hz)
RR_BAND = (0.1, 0.7)  # breathing band: 6 to 42 breaths/min
SQI_MIN = 0.90      # PPG beat-template correlation needed to trust a window
FUSE_MAX_RANGE = 4.0  # fused breathing rate is used only if all estimates are within this of each other (breaths/min)
SERIES_HP = 0.08    # high-pass on beat series (Hz) to remove slow drift, e.g. finger pressure changes
PEAK_HALF_WIDTH = 0.05  # Hz around the spectral peak counted as "peak power" for quality


# ---------------- data ----------------
def download(data_dir, n_records):
    """Download the BIDMC files we need (signals + breath annotations)."""
    os.makedirs(data_dir, exist_ok=True)
    missing = []
    for i in range(1, n_records + 1):
        rec = f"bidmc{i:02d}"
        for ext in (".hea", ".dat", ".breath"):
            if not os.path.exists(os.path.join(data_dir, rec + ext)):
                missing.append(rec + ext)
    if missing:
        print(f"Downloading {len(missing)} files from PhysioNet (one time only)...")
        wfdb.dl_files(DB, data_dir, missing, keep_subdirs=False)


def fill_nans(x):
    """Replace missing samples by linear interpolation."""
    x = np.asarray(x, dtype=float)
    if np.isnan(x).any():
        idx = np.arange(len(x))
        good = ~np.isnan(x)
        x = np.interp(idx, idx[good], x[good])
    return x


def load_record(data_dir, rec):
    """Return fs, ppg, ecg, resp signals and breath annotation times (s)."""
    path = os.path.join(data_dir, rec)
    r = wfdb.rdrecord(path)
    names = [n.strip().strip(",").strip().upper() for n in r.sig_name]
    sig = {n: fill_nans(r.p_signal[:, k]) for k, n in enumerate(names)}
    fs = float(r.fs)

    ann = wfdb.rdann(path, "breath")
    samples = np.asarray(ann.sample)
    aux = [str(a).strip().lower() for a in (ann.aux_note or [])]
    if len(aux) == len(samples) and "ann1" in aux:
        samples = samples[np.array([a == "ann1" for a in aux])]
    breaths_t = np.sort(samples) / fs

    ecg = sig.get("II", sig.get("V", sig.get("AVR")))
    return fs, sig["PLETH"], ecg, sig.get("RESP"), breaths_t


# ---------------- filters ----------------
def bandpass(x, fs, lo, hi, order=3):
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def lowpass(x, fs, hi, order=3):
    sos = signal.butter(order, hi, btype="lowpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


# ---------------- beat detection ----------------
def detect_ppg_beats(ppg, fs):
    """Pulse peaks on the band-passed PPG, plus the trough before each peak.

    Returns band-passed PPG, low-passed PPG (keeps the breathing baseline),
    peak indices and trough indices.
    """
    ppg_bp = bandpass(ppg, fs, 0.5, 8.0)
    ppg_lp = lowpass(ppg, fs, 8.0)

    # Amplitude threshold from local spread, so slow amplitude changes don't break it
    spread = pd.Series(np.abs(ppg_bp)).rolling(int(10 * fs), center=True, min_periods=1).median().values
    cand, _ = signal.find_peaks(ppg_bp, distance=int(0.33 * fs))  # max 180 bpm
    cand = cand[ppg_bp[cand] > 0.5 * spread[cand]]

    peaks, troughs = [], []
    for j, p in enumerate(cand):
        start = cand[j - 1] if j > 0 else max(0, p - int(1.5 * fs))
        if p - start < 3:
            continue
        troughs.append(start + int(np.argmin(ppg_lp[start:p])))
        peaks.append(p)
    return ppg_bp, ppg_lp, np.array(peaks), np.array(troughs)


def detect_r_peaks(ecg, fs):
    """R-peaks with a Pan-Tompkins style detector (band-pass, derivative, square, integrate)."""
    ecg_bp = bandpass(ecg, fs, 5.0, 20.0)
    energy = np.gradient(ecg_bp) ** 2
    w = int(0.15 * fs)
    integ = np.convolve(energy, np.ones(w) / w, mode="same")
    thr = 0.3 * np.percentile(integ, 99)
    cand, _ = signal.find_peaks(integ, distance=int(0.3 * fs), height=thr)

    # Move each detection to the largest deflection nearby, using the dominant polarity
    polarity = 1.0 if np.percentile(ecg_bp, 99.5) >= -np.percentile(ecg_bp, 0.5) else -1.0
    h = int(0.12 * fs)
    r = []
    for c in cand:
        lo, hi = max(0, c - h), min(len(ecg_bp), c + h)
        r.append(lo + int(np.argmax(polarity * ecg_bp[lo:hi])))
    r = np.unique(r)
    return ecg_bp, polarity, r


# ---------------- helpers ----------------
def rate_from_intervals(times):
    """Rate per minute from event times (median interval)."""
    if len(times) < 3:
        return np.nan
    d = np.diff(times)
    d = d[(d > 0.25) & (d < 20)]
    return 60.0 / np.median(d) if len(d) else np.nan


def clean_beat_values(t, v, med_k=4.0):
    """Drop beat values that are far from the median (missed or extra beats)."""
    v = np.asarray(v, float)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) + 1e-12
    keep = np.abs(v - med) < med_k * 1.4826 * mad
    return t[keep], v[keep]


def beat_series_rate(t_beats, values, t0, t1, with_quality=False):
    """Breathing rate from one beat-by-beat series inside [t0, t1).

    The series is resampled to an even 4 Hz grid, detrended, and the strongest
    frequency in the breathing band is taken.
    """
    m = (t_beats >= t0 - 2) & (t_beats <= t1 + 2)
    tb, v = t_beats[m], values[m]
    if len(tb) < 8:
        return (np.nan, 0.0) if with_quality else np.nan
    tb, v = clean_beat_values(tb, v)
    if len(tb) < 8:
        return (np.nan, 0.0) if with_quality else np.nan
    grid = np.arange(t0, t1, 1.0 / SERIES_FS)
    y = interp1d(tb, v, bounds_error=False, fill_value=(v[0], v[-1]))(grid)
    y = signal.detrend(y)
    # Remove slow drift (sensor pressure, posture) that would otherwise leak
    # into the bottom of the breathing band and look like very slow breathing
    sos = signal.butter(2, SERIES_HP, btype="highpass", fs=SERIES_FS, output="sos")
    y = signal.sosfiltfilt(sos, y)
    y = y * np.hanning(len(y))
    n = 8 * len(y)  # zero-padding for a finer frequency grid
    spec = np.abs(np.fft.rfft(y, n)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / SERIES_FS)
    band = (freqs >= RR_BAND[0]) & (freqs <= RR_BAND[1])
    if not band.any() or spec[band].max() <= 0:
        return (np.nan, 0.0) if with_quality else np.nan
    f0 = freqs[band][np.argmax(spec[band])]
    if not with_quality:
        return 60.0 * f0
    # Peak quality: share of breathing-band power that sits close to the peak.
    # A clean breathing rhythm gives one sharp peak; drift and noise spread the power.
    near = band & (np.abs(freqs - f0) <= PEAK_HALF_WIDTH)
    return 60.0 * f0, float(spec[near].sum() / spec[band].sum())


def ppg_sqi(ppg_bp, peaks, fs):
    """Signal quality: mean correlation of each beat with the window's average beat."""
    a, b = int(0.3 * fs), int(0.5 * fs)
    beats = [ppg_bp[p - a:p + b] for p in peaks if p - a >= 0 and p + b <= len(ppg_bp)]
    if len(beats) < 4:
        return np.nan
    beats = np.array(beats)
    template = beats.mean(axis=0)
    corr = [np.corrcoef(bt, template)[0, 1] for bt in beats]
    return float(np.nanmean(corr))


def fuse(estimates):
    """Median fusion (always answers) and agreement fusion (answers only if estimates agree)."""
    e = np.array([x for x in estimates if np.isfinite(x)])
    if len(e) == 0:
        return np.nan, np.nan
    median = float(np.median(e))
    agreed = float(np.mean(e)) if (len(e) == len(estimates) and np.ptp(e) <= FUSE_MAX_RANGE) else np.nan
    return median, agreed


def pick_cleanest(estimates_with_quality):
    """Use the estimate whose breathing peak is sharpest (highest quality)."""
    good = [(r, q) for r, q in estimates_with_quality if np.isfinite(r)]
    if not good:
        return np.nan, 0.0
    r, q = max(good, key=lambda x: x[1])
    return float(r), float(q)


# ---------------- per-record analysis ----------------
def analyse_record(data_dir, rec):
    fs, ppg, ecg, resp, breaths_t = load_record(data_dir, rec)
    ppg_bp, ppg_lp, peaks, troughs = detect_ppg_beats(ppg, fs)
    ecg_bp, pol, rpk = detect_r_peaks(ecg, fs)
    ecg_lp = lowpass(ecg, fs, 40.0)

    tp = peaks / fs
    riiv = ppg_lp[peaks]                      # pulse intensity (baseline)
    riav = ppg_lp[peaks] - ppg_lp[troughs]   # pulse amplitude
    rifv_t, rifv = tp[1:], np.diff(tp)        # beat-to-beat interval

    tr = rpk / fs
    ecg_amp = pol * ecg_lp[rpk]               # R-peak amplitude
    rsa_t, rsa = tr[1:], np.diff(tr)          # R-R interval

    rows = []
    dur = len(ppg) / fs
    t0 = 0.0
    while t0 + WIN_S <= dur:
        t1 = t0 + WIN_S
        b = breaths_t[(breaths_t >= t0) & (breaths_t < t1)]
        row = {
            "record": rec,
            "t_start_s": t0,
            "ref_hr": rate_from_intervals(tr[(tr >= t0) & (tr < t1)]),
            "ref_rr": 60.0 / np.mean(np.diff(b)) if len(b) >= 3 else np.nan,
            "ppg_hr": rate_from_intervals(tp[(tp >= t0) & (tp < t1)]),
            "ppg_sqi": ppg_sqi(ppg_bp, peaks[(tp >= t0) & (tp < t1)], fs),
            "rr_ppg_riiv": np.nan,
            "rr_ppg_riav": np.nan,
            "rr_ppg_rifv": np.nan,
            "rr_ecg_amp": beat_series_rate(tr, ecg_amp, t0, t1),
            "rr_ecg_rsa": beat_series_rate(rsa_t, rsa, t0, t1),
        }
        q3 = [beat_series_rate(tp, riiv, t0, t1, with_quality=True),
              beat_series_rate(tp, riav, t0, t1, with_quality=True),
              beat_series_rate(rifv_t, rifv, t0, t1, with_quality=True)]
        (row["rr_ppg_riiv"], row["q_riiv"]), (row["rr_ppg_riav"], row["q_riav"]), \
            (row["rr_ppg_rifv"], row["q_rifv"]) = q3
        row["rr_ppg_fused"], row["rr_ppg_fused_agree"] = fuse(
            [row["rr_ppg_riiv"], row["rr_ppg_riav"], row["rr_ppg_rifv"]])
        row["rr_ppg_cleanest"], row["q_cleanest"] = pick_cleanest(q3)
        row["rr_ecg_fused"], _ = fuse([row["rr_ecg_amp"], row["rr_ecg_rsa"]])
        # Quality gate: only answer when the PPG looks clean AND the three estimates agree
        ok = np.isfinite(row["ppg_sqi"]) and row["ppg_sqi"] >= SQI_MIN
        row["rr_ppg_gated"] = row["rr_ppg_fused_agree"] if ok else np.nan
        rows.append(row)
        t0 += STEP_S
    return rows


# ---------------- scoring ----------------
def score(df, est_col, ref_col, tol):
    sub = df[[ref_col]].copy()
    sub["est"] = df[est_col]
    valid_ref = sub[ref_col].notna()
    sub = sub[valid_ref]
    answered = sub["est"].notna()
    err = (sub["est"] - sub[ref_col])[answered]
    if len(err) == 0:
        return None
    return {
        "method": est_col,
        "windows": int(valid_ref.sum()),
        "coverage_%": 100.0 * answered.mean(),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "bias": float(np.mean(err)),
        "LoA_95": float(1.96 * np.std(err)),
        f"within_{tol}_%": float(100.0 * np.mean(np.abs(err) <= tol)),
    }


LABELS = {
    "rr_ppg_riiv": "PPG baseline",
    "rr_ppg_riav": "PPG amplitude",
    "rr_ppg_rifv": "PPG beat timing",
    "rr_ppg_fused": "PPG fused (median)",
    "rr_ppg_cleanest": "PPG cleanest peak",
    "rr_ppg_gated": "PPG fused + quality gate",
    "rr_ecg_amp": "ECG amplitude",
    "rr_ecg_rsa": "ECG R-R timing",
    "rr_ecg_fused": "ECG fused",
}


# ---------------- plots ----------------
COLOR = "#2B6CB0"
COLOR_2 = "#9AA5B1"


def plot_rr_summary(rr_table, out):
    t = rr_table.set_index("method").loc[[m for m in LABELS if m in set(rr_table["method"])]]
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = [COLOR if m.startswith("rr_ppg") else COLOR_2 for m in t.index]
    bars = ax.barh([LABELS[m] for m in t.index], t["MAE"], color=colors)
    pad = 0.02 * t["MAE"].max()
    for bar, cov in zip(bars, t["coverage_%"]):
        ax.text(bar.get_width() + pad, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.2f}  ({cov:.0f}% of windows)", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute error (breaths/min)")
    ax.set_title("Breathing rate error vs hand-marked breaths (BIDMC, 32 s windows)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, t["MAE"].max() * 1.6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rr_error_by_method.png"), dpi=150)
    plt.close(fig)


def plot_hr_bland_altman(df, out):
    d = df[["ref_hr", "ppg_hr"]].dropna()
    mean = (d["ref_hr"] + d["ppg_hr"]) / 2
    diff = d["ppg_hr"] - d["ref_hr"]
    bias, loa = diff.mean(), 1.96 * diff.std()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(mean, diff, s=6, alpha=0.4, color=COLOR)
    for y, ls in ((bias, "-"), (bias + loa, "--"), (bias - loa, "--")):
        ax.axhline(y, color="#333333", ls=ls, lw=1)
    ax.set_xlabel("Mean of PPG and ECG heart rate (bpm)")
    ax.set_ylabel("PPG minus ECG (bpm)")
    ax.set_title(f"Heart rate agreement: bias {bias:.2f} bpm, 95% limits +/-{loa:.2f} bpm")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "hr_bland_altman.png"), dpi=150)
    plt.close(fig)


def plot_example(data_dir, rec, out, t0=60.0):
    fs, ppg, ecg, resp, breaths_t = load_record(data_dir, rec)
    ppg_bp, ppg_lp, peaks, troughs = detect_ppg_beats(ppg, fs)
    t1 = t0 + WIN_S
    t = np.arange(len(ppg)) / fs
    w = (t >= t0) & (t < t1)
    tp = peaks / fs
    pk = (tp >= t0) & (tp < t1)

    fig, axes = plt.subplots(5, 1, figsize=(9, 8), sharex=True)
    axes[0].plot(t[w], ppg_lp[w], color=COLOR, lw=1)
    axes[0].plot(tp[pk], ppg_lp[peaks[pk]], "o", ms=3, color="#C53030")
    axes[0].set_ylabel("PPG")
    axes[1].plot(tp[pk], ppg_lp[peaks[pk]], "-o", ms=3, color=COLOR)
    axes[1].set_ylabel("Baseline")
    axes[2].plot(tp[pk], (ppg_lp[peaks] - ppg_lp[troughs])[pk], "-o", ms=3, color=COLOR)
    axes[2].set_ylabel("Amplitude")
    ibi_t, ibi = tp[1:], np.diff(tp)
    m = (ibi_t >= t0) & (ibi_t < t1)
    axes[3].plot(ibi_t[m], ibi[m], "-o", ms=3, color=COLOR)
    axes[3].set_ylabel("Beat interval (s)")
    if resp is not None:
        axes[4].plot(t[w], resp[w], color=COLOR_2, lw=1)
    for bt in breaths_t[(breaths_t >= t0) & (breaths_t < t1)]:
        axes[4].axvline(bt, color="#C53030", lw=0.8)
    axes[4].set_ylabel("Reference\nbreathing")
    axes[4].set_xlabel("Time (s)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{rec}: how breathing shows up in the PPG (red lines = hand-marked breaths)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "example_window.png"), dpi=150)
    plt.close(fig)


# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=os.path.join("data", "bidmc"))
    ap.add_argument("--out", default="results")
    ap.add_argument("--records", type=int, default=N_RECORDS, help="how many records to use (1-53)")
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()

    if not args.no_download:
        download(args.data_dir, args.records)
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for i in range(1, args.records + 1):
        rec = f"bidmc{i:02d}"
        try:
            rows += analyse_record(args.data_dir, rec)
            print(f"{rec} done")
        except Exception as exc:  # keep going if one record is broken
            print(f"{rec} skipped: {exc}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "windows.csv"), index=False)

    hr = pd.DataFrame([score(df, "ppg_hr", "ref_hr", 5)])
    rr = pd.DataFrame([s for s in (score(df, m, "ref_rr", 2) for m in LABELS) if s is not None])
    hr.to_csv(os.path.join(args.out, "summary_hr.csv"), index=False)
    rr.to_csv(os.path.join(args.out, "summary_rr.csv"), index=False)

    pd.set_option("display.width", 140)
    print("\nHEART RATE (PPG vs ECG, bpm)")
    print(hr.round(2).to_string(index=False))
    print("\nBREATHING RATE (vs hand-marked breaths, breaths/min)")
    rr_show = rr.copy()
    rr_show["method"] = rr_show["method"].map(LABELS)
    print(rr_show.round(2).to_string(index=False))

    plot_rr_summary(rr, args.out)
    plot_hr_bland_altman(df, args.out)
    try:
        plot_example(args.data_dir, "bidmc01", args.out)
    except Exception as exc:
        print(f"example plot skipped: {exc}")
    print(f"\nSaved tables and plots to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
