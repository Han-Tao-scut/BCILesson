# SSVEP CCA Project

This project implements a minimal Canonical Correlation Analysis (CCA) decoder for the Tsinghua BCI Lab SSVEP Benchmark Dataset.

## Data

The dataset is stored at:

```text
/spaces/bci/bci_data/ssvep_benchmark/
├── raw/
│   ├── Readme.txt
│   ├── Sub_info.txt
│   ├── 64-channels.loc
│   ├── Freq_Phase.mat
│   └── S1.mat.7z ... S35.mat.7z
└── mat/
    └── S1.mat ... S35.mat
```

Each subject file contains a MATLAB variable named `data` with shape:

```text
64 × 1500 × 40 × 6
```

corresponding to channels, time points, targets and blocks. The data are downsampled to 250 Hz, and each trial contains 0.5 s pre-stimulus and 5.5 s post-stimulus samples.

## Environment

Use micromamba:

```bash
micromamba create -f environment.yml
micromamba activate ssvep-cca
```

or run commands directly:

```bash
/home/hantao/.local/bin/micromamba run -n ssvep-cca python main.py --check-data
```

## Pipeline

The implemented CCA pipeline uses:

```text
Subjects: S1-S35
Channels: PZ, PO3, PO4, PO5, PO6, POZ, O1, OZ, O2
Band-pass: 6-90 Hz
Sampling rate: 250 Hz
Stimulus onset: 0.5 s after epoch start
Reference signals: sine/cosine waves with 3 harmonics
Classes: 40 stimulus frequencies
```

## Commands

Check data structure:

```bash
/home/hantao/.local/bin/micromamba run -n ssvep-cca python main.py --check-data
```

Check preprocessing and reference signals:

```bash
/home/hantao/.local/bin/micromamba run -n ssvep-cca python main.py --check-preprocess
```

Check one trial CCA prediction:

```bash
/home/hantao/.local/bin/micromamba run -n ssvep-cca python main.py --check-cca
```

Evaluate all subjects with a 5 s window:

```bash
/home/hantao/.local/bin/micromamba run -n ssvep-cca python main.py --run-subjects
```

Evaluate all subjects across time windows:

```bash
/home/hantao/.local/bin/micromamba run -n ssvep-cca python main.py --run-windows
```

Plot the time-window accuracy figure:

```bash
/home/hantao/.local/bin/micromamba run -n ssvep-cca python main.py --plot-window
```

Generate the 5 s confusion matrix:

```bash
/home/hantao/.local/bin/micromamba run -n ssvep-cca python main.py --run-confusion
```

## Results

Main outputs are saved in `results/`:

```text
accuracy_by_subject.csv
accuracy_by_subject_window.csv
accuracy_by_window.csv
window_accuracy.svg/pdf/tiff/png
confusion_matrix.csv
confusion_matrix.svg/pdf/tiff/png
```

Key results:

```text
5 s mean accuracy across S1-S35: 0.942024
Correct trials at 5 s: 7913 / 8400
Mean accuracy by window:
0.5 s = 0.054167
1.0 s = 0.290714
2.0 s = 0.727976
3.0 s = 0.856548
5.0 s = 0.942024
```

## Notes

This is a minimal CCA-only implementation. It does not use subject-specific calibration, filter-bank CCA, ensemble CCA, deep learning or artifact rejection. The goal is to provide a clear and reproducible baseline suitable for a course report.
