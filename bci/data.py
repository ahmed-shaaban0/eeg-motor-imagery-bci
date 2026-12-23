"""PhysioNet EEG Motor Movement/Imagery dataset: download, filter and epoch.

Runs 4, 8 and 12 hold imagined opening/closing of the left (T1) or right (T2) fist.
Each trial lasts about 4 s, 64 channels at 160 Hz, 45 trials per subject.
"""

from __future__ import annotations

import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

MIRROR = "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0"
RUNS = (4, 8, 12)
FS = 160
# Recorded at 128 Hz or with broken annotations (known issue of this dataset).
BAD_SUBJECTS = {88, 89, 92, 100}


def edf_name(subject: int, run: int) -> str:
    return f"S{subject:03d}R{run:02d}.edf"


def download(root: Path, subjects, workers: int = 8) -> None:
    root.mkdir(parents=True, exist_ok=True)

    def fetch(job):
        s, r = job
        dst = root / edf_name(s, r)
        if not dst.exists():
            tmp = dst.with_suffix(".part")
            urllib.request.urlretrieve(f"{MIRROR}/S{s:03d}/{edf_name(s, r)}", tmp)
            tmp.rename(dst)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fetch, [(s, r) for s in subjects for r in RUNS]))


def load_subject(root: Path, subject: int, band=(8.0, 30.0), window=(0.5, 3.5)):
    """Returns X [trials, channels, samples] in microvolts, y (0 left, 1 right) and the run of each trial.

    The band-pass is applied to each continuous run before epoching, so filter
    edges never fall inside a trial and no information crosses runs.
    """
    import mne

    xs, ys, runs = [], [], []
    for run in RUNS:
        raw = mne.io.read_raw_edf(root / edf_name(subject, run), preload=True, verbose="ERROR")
        if int(raw.info["sfreq"]) != FS:
            raise ValueError(f"subject {subject}: unexpected sampling rate {raw.info['sfreq']}")
        raw.filter(*band, method="iir", iir_params=dict(order=4, ftype="butter"), verbose="ERROR")
        events, ids = mne.events_from_annotations(raw, verbose="ERROR")
        data = raw.get_data() * 1e6
        a, b = int(window[0] * FS), int(window[1] * FS)
        for onset, _, code in events:
            label = {ids.get("T1"): 0, ids.get("T2"): 1}.get(code)
            if label is None or onset + b > data.shape[1]:
                continue
            xs.append(data[:, onset + a : onset + b])
            ys.append(label)
            runs.append(run)
    return np.stack(xs).astype(np.float32), np.array(ys), np.array(runs)


def channel_names(root: Path) -> list[str]:
    import mne

    raw = mne.io.read_raw_edf(next(iter(sorted(root.glob("*.edf")))), verbose="ERROR")
    mne.datasets.eegbci.standardize(raw)
    return raw.ch_names


def load_all(root: Path, subjects, cache: Path | None = None, workers: int = 4) -> dict:
    """{subject: (X, y, runs)}. The epoched arrays are cached as one .npz."""
    if cache and cache.exists():
        z = np.load(cache)
        have = {int(k.split("_")[1]) for k in z.files}
        if set(subjects) <= have:
            return {s: (z[f"X_{s}"], z[f"y_{s}"], z[f"r_{s}"]) for s in subjects}
    with ThreadPoolExecutor(workers) as pool:
        out = dict(zip(subjects, pool.map(lambda s: load_subject(root, s), subjects)))
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **{f"{k}_{s}": v for s, tup in out.items() for k, v in zip("Xyr", tup)})
    return out
