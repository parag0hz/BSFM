# BSFM: Beat-Structured Flow Matching

Code for the paper "Beat-Structured Flow Matching for Heartbeat-Preserving PPG-to-ECG Generation".

BSFM generates a 10-s lead II ECG from a photoplethysmogram (PPG). It generates the ECG waveform together with a beat
signal that represents the heartbeat locations (beat co-generation), and the beat signal is ahead of the waveform during
sampling (beat-first interpolation). Inference needs only the PPG.

This repository contains no data, no patient information, and no model weights.

## Contents

| Path | Content |
|---|---|
| `bsfm/model.py` | BSFM and the five other variants of the ablation study: beat signal, schedules, objective, sampler |
| `bsfm/unet1d.py` | 1-D U-Net shared by all variants |
| `bsfm/data.py` | Dataset over the preprocessed 10-s windows |
| `train.py` | Training of one variant from scratch |
| `sample.py` | Generation of eight samples per window |
| `evaluate.py` | R-peak F1, timing MAE, missed and false beats, R-R intervals, heart rate, Pearson r, FD |
| `prep/` | 10-s windows from MC-MED, VitalDB, BIDMC, and MIMIC PERform AF |
| `signals/` | Signal helpers of the preprocessing scripts (detectors, WFDB reader) |

## Setup

Python 3.12.

```bash
pip install -r requirements.txt
```

Training and sampling use one GPU with bfloat16 autocast. Both scripts also run on a CPU in float32.

## Data

The datasets are available from their providers. MC-MED requires credentialed access on PhysioNet.

```bash
# MC-MED 1.0.1 (MCMED_DATA is the folder `data` of the release)
MCMED_DATA=/path/to/mc-med/data python prep/build_windows.py --out data/mcmed_w10_raw

# VitalDB: tracks SNUADC/ECG_II and SNUADC/PLETH, see the docstring of the script
python prep/build_vitaldb.py --src data/raw/vitaldb --out data/vitaldb --exclude-subjects arrhythmia_db_subjects.txt

# BIDMC and MIMIC PERform AF: five folds over patients
python prep/build_external.py --dataset bidmc --src data/raw/bidmc --out data/bidmc
python prep/build_external.py --dataset mimic_perform_af --src data/raw/mimic_perform_af --out data/mimic_perform_af
```

Each script writes `<split>_ecg.npy`, `<split>_ppg.npy`, `<split>_rpk.npy`, and `<split>_meta.csv` (format in
`bsfm/data.py`). ECG and PPG windows start at the same recording time. No time alignment is applied.

On VitalDB, the paper keeps the subjects of the VitalDB Arrhythmia Database out of training and validation. Their ids are
not part of this repository; list them in the text file given to `--exclude-subjects`.

## Training, sampling, and evaluation

```bash
python train.py    --data data/mcmed_w10_raw --out runs/bsfm_s0 --variant bsfm --seed 0
python sample.py   --ckpt runs/bsfm_s0/ckpt.pt --data data/mcmed_w10_raw --split test --out gen/bsfm_s0
python evaluate.py --gen gen/bsfm_s0 --data data/mcmed_w10_raw --split test --out results/bsfm_s0.json
```

| Model in the paper | `--variant` | Generated signals | Schedules (waveform, beat signal) | `--grid` in `sample.py` |
|---|---|---|---|---|
| Flow matching (FM) | `fm` | ECG | t | `quadratic` |
| FM with beat loss | `fm_beat_loss` | ECG | t | `quadratic` |
| FM with beat co-generation | `fm_beat_cogen` | ECG, beat signal | t, t | `quadratic` |
| BSFM without beat-first interpolation | `bsfm_no_beat_first` | ECG, beat signal | t², t² | `uniform` |
| BSFM | `bsfm` | ECG, beat signal | t², 2t − t² | `uniform` |
| Sixth variant | `bsfm_linear_beat` | ECG, beat signal | t², t | `uniform` |

The quadratic grid gives the variants with the linear waveform schedule the same waveform steps as BSFM.

| Dataset | Training steps | Seeds |
|---|---|---|
| MC-MED | 100,000 | 0, 1, 2 |
| VitalDB | 13,364 | 0, 1, 2 |
| BIDMC | 2,500 to 10,000, chosen per fold by the validation F1 of FM | 0, 1, 2 |
| MIMIC PERform AF | 5,000 | 0, 1, 2 |

All runs use batch size 128. Sample `n` starts from the same ECG noise in every variant, so comparisons between variants
are paired by noise. On BIDMC and MIMIC PERform AF, `evaluate.py --shift` takes one constant time shift per model and fold,
chosen on the validation data within ±250 ms. Three MIMIC PERform AF records do not contain lead II. They are part of the
training folds and are left out of the evaluation with `--exclude-records af005,af007,af014`.

## Not included yet

- the evaluation sets of beats with a weak pulse, the recall by pulse condition, and the strict recovery criteria
- the hierarchical bootstrap for the confidence intervals
- the published models used for comparison (CardioGAN, RDDM, PPGFlowECG)
