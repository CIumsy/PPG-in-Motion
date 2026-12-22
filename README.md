# PPG in Motion

Heart rate and breathing rate from PPG that hold up when you move.

[![tests](https://github.com/CIumsy/PPG-in-Motion/actions/workflows/tests.yml/badge.svg)](https://github.com/CIumsy/PPG-in-Motion/actions/workflows/tests.yml)

I built this to get heart rate and breathing rate from PPG that I can trust, at rest and while moving, and to check every number against real reference data. I tested on two public datasets and on my own sensor setup (MAX30102 + MPU6050 on a XIAO nRF52840).

## Results at a glance

| What | Data | Result |
|---|---|---|
| Heart rate at rest | BIDMC, 53 recordings | 0.40 bpm error vs ECG, 99.5% of windows within 5 bpm |
| Breathing rate | BIDMC, 53 recordings | 2.18 breaths/min error with a quality gate (3.59 for the plain median) |
| Heart rate during daily activities | PPG-DaLiA, 15 people, 64,697 windows | 7.4 bpm error on held-out people (beat detection 9.6, spectral peak 14.8) |
| Breathing rate, live | my finger, paced at 6, 12, 18 breaths/min | read 6.1, 12.0, 17.8 |
| Heart rate while waving my hand, live | my finger + MPU6050 | error dropped from 17.5 to 4.0 bpm with the accelerometer |
| Real-time readings | every 2 s, same methods | matches the offline results within 1 bpm |

Error means mean absolute error. All numbers come from the scripts in this repo and the result files in `results/`.

## 1. Heart rate and breathing rate at rest (BIDMC)

**Data:** [BIDMC PPG and Respiration](https://physionet.org/content/bidmc/1.0.0/). 53 ICU recordings, 8 minutes each, 125 Hz. Heart rate reference comes from ECG R-peaks. Breathing reference is breaths marked by hand. I use 32 s windows with 50% overlap.

Breathing changes the PPG in three ways, so I estimate breathing rate from all three:

| Signal | What changes with each breath |
|---|---|
| Baseline (RIIV) | the level of each pulse rises and falls |
| Amplitude (RIAV) | the height of each pulse grows and shrinks |
| Beat timing (RIFV) | beats speed up on inhale and slow down on exhale |

**Steps:**
1. Band-pass the PPG (0.5 to 8 Hz) and find each pulse peak and the trough before it.
2. Build the three beat-by-beat series, drop outlier beats, resample to 4 Hz.
3. High-pass each series at 0.08 Hz to remove slow drift, then take the strongest frequency between 6 and 42 breaths/min.
4. Combine them three ways: median, "cleanest peak" (the series with the sharpest breathing peak), and an agreement estimate used only when all three are within 4 breaths/min.
5. Quality gate: answer only when the beats look clean (template correlation 0.9 or more) and the estimates agree.

**Heart rate** (1,537 windows)

| Error | Bias | 95% limits | Within 5 bpm |
|---|---|---|---|
| 0.40 bpm | -0.10 bpm | +/-3.25 bpm | 99.5% |

**Breathing rate** (1,535 windows)

| Method | Windows answered | Error (breaths/min) | Within 2 breaths/min |
|---|---|---|---|
| Baseline | 100% | 2.96 | 61% |
| Amplitude | 100% | 5.16 | 37% |
| Beat timing | 100% | 6.13 | 37% |
| Median of three | 100% | 3.59 | 53% |
| Cleanest peak | 100% | 3.35 | 57% |
| Agreement + quality gate | 29% | 2.18 | 71% |
| Same methods on ECG, for comparison | 100% | 3.93 | 36% |

**What I learned:**
- PPG heart rate matches ECG closely at rest.
- The quality gate cuts breathing error from 3.59 (plain median) to 2.18 but answers only 29% of windows. That suits overnight averages, not second-by-second readings.
- No breathing method wins everywhere. In these ICU patients the baseline works best and beat timing worst. On me (healthy adult) beat timing was the cleanest. Picking the sharpest peak per window works in both cases.

![Breathing rate error by method](results/rr_error_by_method.png)
![Heart rate agreement](results/hr_bland_altman.png)
![How breathing shows up in the PPG](results/example_window.png)

## 2. Heart rate during daily activities (PPG-DaLiA)

**Data:** [PPG-DaLiA](https://archive.ics.uci.edu/dataset/495/ppg+dalia). 15 people wearing a wrist PPG and accelerometer for about 2.5 hours each: sitting, stairs, table soccer, cycling, driving, lunch, walking, working. ECG heart rate reference every 2 s, 8 s windows.

Movement adds rhythmic noise to the PPG, often at the step or arm-swing rate and often stronger than the pulse. I compared five methods:

| Method | Idea |
|---|---|
| Beat detection | count pulse peaks in time |
| Spectral peak | take the strongest PPG frequency |
| Spectral + tracking | stay near the previous estimate |
| Spectral + accelerometer + tracking | also drop PPG peaks that match a movement frequency |
| **Fused** | score each frequency by PPG power, closeness to the beat-detection estimate, how little movement is at that frequency, and closeness to the previous estimate |

I fixed the first four methods on simulated data before running them on PPG-DaLiA. None of them beat plain beat detection, so I built the fused method. I chose its settings using people S1 to S7 only. The held-out rows use S8 to S15, which I did not touch while tuning.

**Heart rate error (bpm)**

| | Beat detection | Spectral peak | Spectral + tracking | Spectral + acc + tracking | **Fused** |
|---|---|---|---|---|---|
| All people | 9.47 | 16.25 | 16.24 | 16.68 | **6.75** |
| While still | 3.39 | 2.83 | 6.44 | 8.95 | **3.05** |
| While moving | 11.03 | 19.68 | 18.75 | 18.66 | **7.70** |
| **Held-out S8 to S15** | 9.57 | 14.80 | 15.60 | 17.12 | **7.41** |
| Held-out, moving | 11.18 | 18.25 | 18.47 | 19.43 | **8.62** |

![Error by activity](results/dalia/hr_error_by_activity.png)
![One person through 2.5 hours of activities](results/dalia/hr_example_subject.png)

**What I learned:**
- Beat detection and the spectrum fail in different ways. Beat detection lands near the right rate but is noisy. The spectrum is precise but often locks onto movement. Using one to guide the other gave most of the gain.
- Removing accelerometer frequencies outright made things worse. Driving vibration and cycling cadence often sit inside the heart-rate range, so the pulse got removed too (driving: 9.62 to 16.09). In the fused method the accelerometer only lowers a frequency's score. On held-out people it adds little.
- Weak spots: stairs are still hard (20 bpm), and when heart rate crosses the movement rhythm the estimate can lag.

## 3. Live hardware

**Setup:** MAX30102 and MPU6050 on the same I2C bus of a Seeed XIAO nRF52840, streaming at 100 Hz over USB.

| Sensor pin | XIAO nRF52840 |
|---|---|
| MAX30102 VIN, MPU6050 VCC | 3V3 |
| GND (both) | GND |
| SDA (both) | D4 |
| SCL (both) | D5 |

**Paced breathing** (fingertip, 32 s windows, cleanest peak). `ppg_live.py` prints breathe in / breathe out prompts at a set pace, so the true rate is known.

| Paced rate | Per-window readings | Median |
|---|---|---|
| 6 breaths/min | 12.2, 6.3, 6.1, 6.1, 6.1 | 6.1 |
| 12 breaths/min | 12.0, 12.2, 12.0 | 12.0 |
| 18 breaths/min | 18.1, 17.8, 8.4 | 17.8 |

9 of 11 windows were within 0.35 breaths/min. The 2 misses came from finger shifts. My first recording read about 6 breaths/min at every pace because finger pressure drifted slowly. The 0.08 Hz high-pass fixed that.

![Live recording at 6 breaths/min](results/live/live_20261220_153025.png)

**Hand motion.** `motion_live.py` runs 24 s still, 24 s waving the hand (about 0.18 g), 24 s still. There is no ECG here, so the reference is the heart rate from the still parts, joined across the moving part.

| Error (bpm) | Beat detection | Spectral peak | Spectral + tracking | Spectral + acc + tracking | Fused |
|---|---|---|---|---|---|
| Still | 0.00* | 1.31 | 4.69 | 1.31 | 2.02 |
| Moving | 3.09 | 17.45 | 11.51 | **4.01** | 4.56 |

\*The reference comes from beat detection in the still parts, so it matches there by definition. With 12 moving windows this test shows the accelerometer helps on real hardware, but it is too small to rank the better methods. PPG-DaLiA does that.

![Live motion test](results/motion/motion_20261221_233804.png)

## Real-time mode

`ppg_realtime.py` gives a new reading every 2 s while you wear the sensor. Heart rate uses the last 8 s with the fused method. Breathing rate uses the last 32 s and is shown only when the beats are clean and there was no movement in that time, so it pauses instead of guessing. "(sure)" means all three breathing signals agree.

```
python ppg_realtime.py --port COM7
```

Replaying my hand-motion recording (`--replay results/motion/raw_20261221_233804.csv`):

```
0:24  HR    77 bpm   breathing    -- /min         motion 0.00 g  [breathing in 8 s]
0:32  HR    72 bpm   breathing    -- /min         motion 0.18 g  [movement in last 32 s, breathing paused]
0:40  HR    73 bpm   breathing    -- /min         motion 0.22 g  [movement in last 32 s, breathing paused]
0:48  HR    72 bpm   breathing    -- /min         motion 0.14 g  [movement in last 32 s, breathing paused]
```

While waving, the real-time heart rate stays at 72 to 74 bpm (3.9 bpm error vs 17.5 for the plain spectral peak), the same as the offline analysis. On my 6 breaths/min recording it settles at 6.1 breaths/min.

## Tests

`python tests/run_simulations.py` builds synthetic data with known answers in the BIDMC, PPG-DaLiA and live formats and checks every pipeline against it. No downloads or hardware needed. GitHub Actions runs it on every push.

## Run it

```
pip install -r requirements.txt
python ppg_vitals.py                      # BIDMC, downloads about 30 MB on first run
python dalia_motion.py --zip data.zip     # PPG-DaLiA, after downloading data.zip (2.7 GB)
python tools/export_dalia_wrist.py        # optional: keeps only wrist data, about 2.5 MB per person
python dalia_motion.py --data-dir data/dalia_wrist
python ppg_live.py --port COM7 --paced 12 # live breathing test
python motion_live.py --port COM7         # live still / move / still test
python ppg_realtime.py --port COM7        # live readings every 2 s
```

Firmware: Arduino IDE, board "Seeed XIAO nRF52840", SparkFun MAX3010x library. Flash `firmware/ppg_stream` for PPG only or `firmware/ppg_imu_stream` for PPG + MPU6050.

## Files

| File | What it does |
|---|---|
| `ppg_vitals.py` | BIDMC benchmark: heart rate, breathing rate, quality gate |
| `motion_hr.py` | motion heart-rate methods, including the fused tracker |
| `dalia_motion.py` | PPG-DaLiA benchmark |
| `ppg_live.py`, `motion_live.py` | record and analyse live data |
| `ppg_realtime.py` | live readings every 2 s |
| `firmware/` | sensor streaming for the XIAO nRF52840 |
| `tests/run_simulations.py` | synthetic tests for every pipeline |
| `results/` | tables, plots and raw live recordings |

## Data credits

- BIDMC: Pimentel et al., "Toward a robust estimation of respiratory rate from pulse oximeters", IEEE TBME, 2017. Available on PhysioNet.
- PPG-DaLiA: Reiss et al., "Deep PPG: Large-scale heart rate estimation with convolutional neural networks", Sensors, 2019. Available on the UCI Machine Learning Repository.

## License

MIT
