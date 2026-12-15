# Multimodal Fusion of ECG and PPG for Motion Robust Telehealth Anomaly Detection

EE800 Master's Project, Stevens Institute of Technology (Fall 2026).
Author: Karthik Mudenahalli Ashoka. Advisor: Prof. Yu-Dong Yao.

This project detects atrial fibrillation (AF, an irregular heartbeat) from 10 second windows of ECG (chest sticker)
and PPG (smartwatch) signals. The main question is what happens when one or both signals get noisy.
The model fuses simple heartbeat rhythm features from both sensors and uses a gate that decides how much to trust
each sensor. The gate weights can be read directly and show which sensor the model leaned on.

Research code only. This is not a medical device.

## Main findings

AUROC, patient level 5 fold cross validation, 35 patients (4083 windows of 10 seconds). 1.0 is perfect, 0.5 is guessing.
Noise is added to held out windows only. Full tables with confidence intervals are written by `phase5_final_evaluation.py`.

| Condition | ECG only | PPG only | Fusion (gradient boosting) |
|---|---|---|---|
| Clean | 0.995 | 0.953 | 0.995 |
| Wrist motion on PPG, 0 dB | - | 0.583 | 0.994 |
| Electrode motion on ECG, -6 dB | 0.798 | - | 0.956 |
| Both sensors noisy, -6 dB | about 0.80 | about 0.80 | about 0.80 |

* Fusion does not help on clean data. Its value is robustness when one sensor is bad.
* Fusion matches the best single sensor in every condition but never clearly beats it. Two extra attempts,
  signal quality inputs (phase 8) and beat by beat cross checking of the two sensors (phase 9), did not change this.
* The gain also holds against single sensor models trained on the same noisy data (paired patient level bootstrap
  in `paired_differences.md`).
* The gate trusts the ECG more when the wrist is moving, but it is only a moderate guide to which sensor is better
  in a given window. The attribution test shows the important features matter.

## Limitations (important)

* When both sensors are very noisy, performance drops for every model and the main failure is false alarms,
  not missed AF (phase 6).
* Abstaining when the model is unsure works when one sensor fails, but it does not catch the both noisy case.
  A simple signal quality check from the raw windows did not fix this (phase 7).
* Only 35 patients. The PPG in PERform AF is mostly finger PPG from bedside monitors. Wrist motion noise is created by
  adding real accelerometer based noise (TROIKA) to it, so this is a simulation of wrist conditions, not real
  wrist recordings. Electrode and muscle noise come from real noise recordings (MIT-BIH NSTDB).

## Data (not included, download yourself)

* PERform AF dataset (ECG + PPG, 35 ICU patients, 19 AF and 16 non AF): https://zenodo.org/records/6807403
* MIT-BIH Noise Stress Test Database: https://physionet.org/content/nstdb/1.0.0/
* MIT-BIH Arrhythmia Database (baseline): https://physionet.org/content/mitdb/1.0.0/
* IEEEPPG_TRAIN.ts and IEEEPPG_TEST.ts (wrist PPG with accelerometer, from the TROIKA study): https://zenodo.org/record/3902710

Put them under a `data` folder as described at the top of `phase1_preprocess.py`.

## Setup

```
pip install -r requirements.txt
```

## How to run

Run everything from your data folder. Each script prints what it needs at the top of the file.

```
python phase1_preprocess.py --data-root data --out-dir out
python phase2_baselines.py --in-dir out --out-dir results
python phase2b_rhythm_features.py --in-dir out --out-dir results_2b
python phase3_gated_fusion.py            # gated network, see the header of the file for its options
python phase4_noise_robustness.py --windows out/perform_windows.npz --data-root . --out-dir results_4
python phase4b_noise_aware.py --windows out/perform_windows.npz --data-root . --out-dir results_4b
python phase5_final_evaluation.py --windows out/perform_windows.npz --data-root . --out-dir results_5b
python phase6_uncertainty_failures.py --pred results_5b/predictions.npz --out-dir results_6
python phase7_signal_quality.py --windows out/perform_windows.npz --data-root . --pred results_5b/predictions.npz --out-dir results_7
python phase8_quality_aware_fusion.py --windows out/perform_windows.npz --data-root . --pred results_5b/predictions.npz --out-dir results_8
python phase9_crosschecked_beats.py --windows out/perform_windows.npz --data-root . --pred results_5b/predictions.npz --out-dir results_9
```

Phase 5 takes the longest (roughly 40 to 90 minutes). Phases 6 to 9 reuse its saved predictions. Phases 8 and 9 take about as long as phase 5.

## Interactive demo (runs on your own computer)

```
python train_final.py --windows out/perform_windows.npz --data-root . --out-dir demo_assets
streamlit run demo_app.py
```

Pick an AF or non AF window from patients the demo models never saw, add ECG noise or wrist motion with the sliders,
and see what the ECG only, PPG only and fusion models say, and which sensor the gate trusts.

## What each file does

| File | Purpose |
|---|---|
| `phase1_preprocess.py` | Cleaning, 10 second windows, patient level folds |
| `phase2_baselines.py`, `phase2b_rhythm_features.py` | Baseline models and the 14 beat to beat rhythm features per sensor |
| `phase3_gated_fusion.py` | Gated fusion network |
| `phase4_noise_robustness.py`, `phase4b_noise_aware.py` | Noise injection and noise aware training |
| `phase5_final_evaluation.py` | Final evaluation: confidence intervals, paired tests, gate checks, noise calibration |
| `phase6_uncertainty_failures.py` | Abstention (uncertainty) and failure case analysis |
| `phase7_signal_quality.py` | Signal quality check as an abstention rule |
| `phase8_quality_aware_fusion.py` | Attempt 1 to beat the best single sensor: signal quality inputs |
| `phase9_crosschecked_beats.py` | Attempt 2 to beat the best single sensor: beat by beat cross checking of ECG and PPG |
| `train_final.py`, `demo_app.py` | Final models and the Streamlit demo |
| `make_fig1.py` | Rebuilds the main robustness figure |

## Reproducibility

Folds are split by patient, so no patient appears in both training and testing. Random seeds are fixed in the scripts.
Noise used for training and noise used for testing come from different parts of each noise recording.
