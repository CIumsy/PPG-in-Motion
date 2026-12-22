"""
Heart rate from PPG during motion, using an accelerometer as a noise reference.

Movement shakes the sensor against the skin and adds rhythmic noise to the PPG,
often at the step or arm-swing rate. When that noise is stronger than the pulse,
a plain "biggest frequency peak" picks the movement instead of the heart. This
module adds two fixes, which can be switched on separately to compare them:

  1. Accelerometer exclusion: when the accelerometer shows movement, PPG peaks
     that sit at the same frequency as a movement peak are ignored.
  2. Tracking: heart rate changes slowly, so the next estimate is pulled
     towards the previous one instead of jumping to any loud peak.

HRTracker settings were fixed before running on real data. On PPG-DaLiA it did
not beat plain beat detection, so FusedTracker was added: it scores every
frequency in the heart-rate range using the PPG spectrum, the beat-detection
estimate of the same window, the accelerometer spectrum and the previous
estimate together. Its settings were chosen on PPG-DaLiA subjects S1-S7 only
and are reported on S8-S15, which were not used for choosing them.
"""

import numpy as np
from scipy import signal

HR_RANGE_BPM = (40.0, 200.0)   # heart rates considered
NFFT_SEC = 64                  # zero-pad windows to 64 s: about 0.94 bpm frequency resolution
N_CANDIDATES = 5               # PPG spectral peaks considered per window
ACC_PEAKS = 3                  # movement peaks used for exclusion
ACC_PEAK_MIN = 0.2             # a movement peak must have at least this share of the largest one
PPG_PEAK_MIN = 0.02            # PPG peaks smaller than this share of the largest are ignored
EXCLUDE_BPM = 4.0              # a PPG peak this close to a movement peak is treated as movement
MOTION_RMS_G = 0.03            # band-passed acceleration above this (g) counts as "moving"
TRACK_BPM = 12.0               # how far heart rate may plausibly move between 2 s steps
MAX_MISSES = 3                 # after this many windows without a good candidate, start fresh


def bandpass(x, fs, lo=0.5, hi=4.0, order=4):
    """Band-pass along the first axis (pulse and movement band: 30 to 240 per minute)."""
    sos = signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, np.asarray(x, float), axis=0)


def power_spectrum(x, fs):
    """Power spectrum of one window, frequency in beats (or cycles) per minute."""
    x = np.asarray(x, float)
    x = (x - x.mean()) * np.hanning(len(x))
    n = int(NFFT_SEC * fs)
    p = np.abs(np.fft.rfft(x, n)) ** 2
    f_bpm = np.fft.rfftfreq(n, 1.0 / fs) * 60.0
    return f_bpm, p


def acc_spectrum_on(f_bpm, acc_w, fs_acc):
    """Summed power spectrum of the 3 accelerometer axes, put on the PPG frequency grid."""
    total = None
    for k in range(acc_w.shape[1]):
        fa, pa = power_spectrum(acc_w[:, k], fs_acc)
        pa = np.interp(f_bpm, fa, pa, right=0.0)
        total = pa if total is None else total + pa
    return total


def spectral_peaks(f_bpm, p, n_peaks, min_rel=0.0):
    """Largest local peaks inside the heart-rate range: (bpm, height relative to the largest).

    min_rel drops small peaks, such as the side ripples every windowed spectrum has.
    """
    band = (f_bpm >= HR_RANGE_BPM[0]) & (f_bpm <= HR_RANGE_BPM[1])
    idx = np.where(band)[0]
    pb = p[idx]
    if pb.max() <= 0:
        return []
    loc, _ = signal.find_peaks(pb)
    if len(loc) == 0:
        loc = np.array([int(np.argmax(pb))])
    loc = loc[np.argsort(pb[loc])[::-1]][:n_peaks]
    top = pb.max()
    return [(float(f_bpm[idx[i]]), float(pb[i] / top)) for i in loc if pb[i] / top >= min_rel]


def motion_rms(acc_w):
    """Size of movement in a window: RMS of the band-passed acceleration (g)."""
    return float(np.sqrt(np.mean(np.sum(np.asarray(acc_w) ** 2, axis=1))))


def plain_peak_hr(ppg_w, fs):
    """Baseline: the strongest PPG frequency in the heart-rate range."""
    f, p = power_spectrum(ppg_w, fs)
    peaks = spectral_peaks(f, p, 1)
    return peaks[0][0] if peaks else np.nan


class HRTracker:
    """Window-by-window heart rate with optional accelerometer exclusion and tracking.

    Call update() once per window, in time order.
    """

    def __init__(self, use_acc=True, use_tracking=True):
        self.use_acc = use_acc
        self.use_tracking = use_tracking
        self.prev = None
        self.misses = 0

    def update(self, ppg_w, fs_ppg, acc_w=None, fs_acc=None):
        f, p = power_spectrum(ppg_w, fs_ppg)
        cands = spectral_peaks(f, p, N_CANDIDATES, PPG_PEAK_MIN)
        if not cands:
            return self._hold()

        moving = False
        if self.use_acc and acc_w is not None:
            moving = motion_rms(acc_w) > MOTION_RMS_G
            if moving:
                pa = acc_spectrum_on(f, acc_w, fs_acc)
                acc_pk = [b for b, _ in spectral_peaks(f, pa, ACC_PEAKS, ACC_PEAK_MIN)]
                kept = [(b, h) for b, h in cands
                        if all(abs(b - a) > EXCLUDE_BPM for a in acc_pk)]
                if kept:
                    cands = kept

        if not self.use_tracking or self.prev is None:
            best = max(cands, key=lambda c: c[1])[0]
            self.prev, self.misses = best, 0
            return best

        # Prefer strong peaks close to the previous heart rate
        near = [(b, h) for b, h in cands if abs(b - self.prev) <= TRACK_BPM]
        if near:
            best = max(near, key=lambda c: c[1] * np.exp(-((c[0] - self.prev) / TRACK_BPM) ** 2))[0]
            self.prev, self.misses = best, 0
            return best

        self.misses += 1
        if self.misses > MAX_MISSES:  # lost track: restart from the strongest peak
            best = max(cands, key=lambda c: c[1])[0]
            self.prev, self.misses = best, 0
            return best
        return self._hold()

    def _hold(self):
        return self.prev if self.prev is not None else np.nan


# ---------------- fused tracker ----------------
FUSE_TRACK_BPM = 7.0     # width of the "stay near the previous estimate" weight
FUSE_BEAT_WEIGHT = 0.95  # how strongly the beat-detection estimate guides the choice (0 to 1)
FUSE_BEAT_BPM = 15.0     # width of the beat-detection weight
FUSE_ACC_WEIGHT = 1.0    # how strongly movement frequencies are pushed down (0 to 1)
FUSE_FLOOR = 1e-3        # no weight goes below this, so a strong peak can still win
FUSE_SMOOTH = 3          # output = median of the last 3 raw estimates
FUSE_BEAT_MOTION_BPM = 4.0  # while moving, a beat estimate this close to the main movement
                            # frequency is probably counting movement, so it is not used


class FusedTracker:
    """Heart rate from one score per frequency:

        PPG power x beat-detection weight x (1 - movement power) x tracking weight

    Beat detection is good at finding roughly the right heart rate but noisy;
    the spectrum is precise but often picks movement. Multiplying the two keeps
    the precise spectral peak that agrees with the beats.
    """

    def __init__(self, use_acc=True, use_beats=True):
        self.use_acc = use_acc
        self.use_beats = use_beats
        self.prev = None
        self.hist = []

    def update(self, ppg_w, fs_ppg, acc_w=None, fs_acc=None, beat_hr=np.nan):
        f, p = power_spectrum(ppg_w, fs_ppg)
        band = (f >= HR_RANGE_BPM[0]) & (f <= HR_RANGE_BPM[1])
        fb, pb = f[band], p[band]
        if pb.max() <= 0:
            return self.prev if self.prev is not None else np.nan
        w = np.ones_like(pb)
        if self.use_acc and acc_w is not None and motion_rms(acc_w) > MOTION_RMS_G:
            a = acc_spectrum_on(f, acc_w, fs_acc)[band]
            if a.max() > 0:
                w *= np.clip(1.0 - FUSE_ACC_WEIGHT * a / a.max(), FUSE_FLOOR, 1.0)
                if abs(beat_hr - fb[np.argmax(a)]) < FUSE_BEAT_MOTION_BPM:
                    beat_hr = np.nan
        if self.use_beats and np.isfinite(beat_hr) and HR_RANGE_BPM[0] < beat_hr < HR_RANGE_BPM[1]:
            w *= (1 - FUSE_BEAT_WEIGHT) + FUSE_BEAT_WEIGHT * np.exp(-((fb - beat_hr) / FUSE_BEAT_BPM) ** 2)
        if self.prev is not None:
            w *= np.maximum(np.exp(-((fb - self.prev) / FUSE_TRACK_BPM) ** 2), FUSE_FLOOR)
        est = float(fb[np.argmax(pb / pb.max() * w)])
        self.hist = (self.hist + [est])[-FUSE_SMOOTH:]
        self.prev = float(np.median(self.hist))
        return self.prev
