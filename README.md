# EEG Motor Imagery: Decoding People the Model Has Never Seen

[![tests](https://github.com/ahmed-shaaban0/eeg-motor-imagery-bci/actions/workflows/tests.yml/badge.svg)](https://github.com/ahmed-shaaban0/eeg-motor-imagery-bci/actions/workflows/tests.yml)

*Self-study project, December 2026. The code was written with an AI coding assistant.*

A brain-computer interface usually needs a calibration session for each new user. Can it be skipped by training on other people? And does aligning the signals, without any labels, make that work?

The task is to tell imagined left-fist from right-fist movement in 64-channel EEG. Common Spatial Patterns, the Riemannian tangent space and both alignment methods are written from scratch in NumPy, and EEGNet in PyTorch.

![Accuracy of three decoders in four settings](assets/accuracy.png)

## Results

Mean accuracy over 40 people with a 95 % bootstrap interval. Chance is 50 %.

| Decoder | Own data (30 trials) | Other people | Other people + alignment | + *online* alignment |
|---|---|---|---|---|
| **CSP + LDA** | 62.6 [58.1, 67.3] | 60.5 [56.6, 64.6] | **66.2 [61.7, 70.8]** | **66.2 [61.3, 71.1]** |
| Tangent space + LR | 63.1 [58.9, 67.4] | 60.6 [55.9, 65.2] | 63.2 [59.5, 67.0] | 62.4 [58.7, 66.3] |
| EEGNet (3 seeds) | 56.1 [53.6, 58.8] | 59.9 [56.5, 63.5] | 61.0 [57.4, 64.9] | 61.2 [57.6, 64.9] |

- **Alignment helps CSP by 5.7 points** (p = 0.006). For the other two decoders the gain is smaller and not significant.
- **It works live.** Online alignment uses only the trials seen so far and matches the version that sees the whole session.
- **Calibration may not be needed.** Aligned CSP trained on strangers scores 3.6 points above training on a person's own 30 trials. That difference is not significant (p = 0.14), so the safe claim is "no worse here".
- **The deep network did not win.** EEGNet is 5.2 points behind aligned CSP (p = 0.012) and suffers most with only 30 training trials.
- **People differ more than methods.** Even the best decoder beats chance for only 21 of 40 people, while a few reach 90 to 100 %.

p-values: Wilcoxon signed-rank test across people, Holm-corrected over all 12 comparisons in [`statistics.json`](results/statistics.json).

![Accuracy with and without alignment, one dot per person](assets/alignment_per_subject.png)

## Does the model look at the right place?

![CSP patterns over the scalp](assets/csp_patterns.png)

Yes, for this person. Imagining a movement weakens the 8 to 30 Hz rhythm over the *opposite* motor cortex, so the rhythm stays stronger on the same side. The first pattern of each class sits over the motor cortex on exactly that side. The second patterns are less clean.

## How it was tested

- **Data.** PhysioNet EEG Motor Movement/Imagery, subjects 1 to 40, 45 trials each, 8 to 30 Hz, 0.5 to 3.5 s after the cue.
- **Own data.** Train on two recording runs, test on the third. Trials from one run never appear on both sides.
- **Other people.** Eight folds of five people. Nobody is in both training and test.
- **Alignment.** Each person's trials are whitened by their own average covariance. It never sees a label.
- **Beating chance.** A person counts only above 64.4 % (binomial test, 45 trials, 5 % level). About 2 of 40 would pass by luck.

| File | Content |
|---|---|
| [`bci/features.py`](bci/features.py) | CSP, Riemannian mean, tangent space, Euclidean and online alignment |
| [`bci/eegnet.py`](bci/eegnet.py) | EEGNet-8,2 with its max-norm constraints |
| [`bci/data.py`](bci/data.py) | Download, filtering and epoching |
| [`bci/stats.py`](bci/stats.py) | Chance level, paired tests, Holm correction, bootstrap |

## Run it

```bash
pip install -r requirements.txt
pytest
python scripts/run_benchmark.py --part classical    # downloads the data, then a few minutes on 5 cores
python scripts/run_benchmark.py --part eegnet       # about an hour on a small GPU
python scripts/analyze.py
```

## Limitations

- Everything was computed offline. "Online" means the method is causal, not that it was tested with a live user.
- EEGNet got the same 8 to 30 Hz input as the others and no hyper-parameter search. A wider band or more people could help it.
- One dataset, one pair of movements, one session per person.

## References

Blankertz et al., *Optimizing Spatial Filters for Robust EEG Single-Trial Analysis*, 2008 · Barachant et al., *Multiclass BCI Classification by Riemannian Geometry*, 2012 · Lawhern et al., *EEGNet*, 2018 · He and Wu, *Transfer Learning for Brain-Computer Interfaces: A Euclidean Space Data Alignment Approach*, 2020

Data: Schalk et al., *BCI2000*, 2004, and Goldberger et al., *PhysioNet*, 2000 (ODC-BY 1.0).
