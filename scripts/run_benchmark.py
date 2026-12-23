"""Within-subject and cross-subject benchmark of three motor-imagery decoders.

    python scripts/run_benchmark.py --data data/eegmmidb --part classical --workers 5
    python scripts/run_benchmark.py --data data/eegmmidb --part eegnet

Writes one JSON per part to results/. Each value is one subject's test accuracy.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bci.data import BAD_SUBJECTS, load_all  # noqa: E402
from bci.features import euclidean_alignment, online_alignment  # noqa: E402
from bci.pipelines import CSPLDA, EEGNetDecoder, TangentLR  # noqa: E402

DECODERS = {d.name: d for d in (CSPLDA, TangentLR, EEGNetDecoder)}
ALIGN = {"none": lambda x: x, "euclidean": euclidean_alignment, "online": online_alignment}
FOLDS = 8
DATA = {}


def init(data):
    DATA.update(data)


def accuracy(p, y):
    return float(((p > 0.5) == y).mean())


def within(job):
    """Leave one recording run out: train on two runs, test on the third, for one subject."""
    name, subject, seeds = job
    x, y, runs = DATA[subject]
    correct = 0.0
    for run in np.unique(runs):
        tr, te = runs != run, runs == run
        accs = [accuracy(DECODERS[name]().fit(x[tr], y[tr], seed=s).predict_proba(x[te]), y[te]) for s in seeds]
        correct += np.mean(accs) * te.sum()
    return subject, float(correct / len(y))


def cross(job):
    """Train on the subjects of all other folds, test on unseen subjects. Returns {alignment: {subject: accuracy}}.

    Training subjects are aligned with all their recorded trials. The same trained model is
    then tested with full alignment and with the causal, trial-by-trial version.
    """
    name, aligned, fold, seeds = job
    subjects = sorted(DATA)
    test = subjects[fold::FOLDS]
    train = [s for s in subjects if s not in test]
    prepare = ALIGN["euclidean" if aligned else "none"]
    x = np.concatenate([prepare(DATA[s][0]) for s in train])
    y = np.concatenate([DATA[s][1] for s in train])
    models = [DECODERS[name]().fit(x, y, seed=s) for s in seeds]
    out = {}
    for align in ("euclidean", "online") if aligned else ("none",):
        out[align] = {
            s: float(np.mean([accuracy(m.predict_proba(ALIGN[align](DATA[s][0])), DATA[s][1]) for m in models]))
            for s in test
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "eegmmidb")
    ap.add_argument("--subjects", type=int, default=40)
    ap.add_argument("--part", choices=["classical", "eegnet"], required=True)
    ap.add_argument("--protocol", choices=["within", "cross", "both"], default="both")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3, help="EEGNet only; the classical decoders are deterministic")
    args = ap.parse_args()

    subjects = [s for s in range(1, args.subjects + 1) if s not in BAD_SUBJECTS]
    data = load_all(args.data, subjects, cache=ROOT / "results" / "cache" / f"epochs_{args.subjects}.npz")
    names = [EEGNetDecoder.name] if args.part == "eegnet" else [CSPLDA.name, TangentLR.name]
    seeds = tuple(range(args.seeds)) if args.part == "eegnet" else (0,)
    init(data)

    w_jobs = [(n, s, seeds) for n in names for s in subjects] if args.protocol != "cross" else []
    c_jobs = (
        [(n, a, f, seeds) for n in names for a in (False, True) for f in range(FOLDS)]
        if args.protocol != "within"
        else []
    )
    t0 = time.time()
    if args.part == "eegnet":  # one GPU: run in this process
        w_res, c_res = [within(j) for j in w_jobs], [cross(j) for j in c_jobs]
    else:
        with ProcessPoolExecutor(args.workers, initializer=init, initargs=(data,)) as pool:
            w_fut, c_fut = pool.map(within, w_jobs), pool.map(cross, c_jobs)
            w_res, c_res = list(w_fut), list(c_fut)

    out = {
        "within": {},
        "cross": {},
        "n_subjects": len(subjects),
        "n_trials": {str(s): int(len(data[s][1])) for s in subjects},
        "seeds": len(seeds),
    }
    for (n, _, _), (s, acc) in zip(w_jobs, w_res):
        out["within"].setdefault(n, {})[str(s)] = acc
    for (n, *_), res in zip(c_jobs, c_res):
        for a, v in res.items():
            out["cross"].setdefault(n, {}).setdefault(a, {}).update({str(s): acc for s, acc in v.items()})
    suffix = "" if args.protocol == "both" else f"_{args.protocol}"
    path = ROOT / "results" / f"benchmark_{args.part}{suffix}.json"
    path.write_text(json.dumps(out, indent=1))

    print(f"{len(subjects)} subjects, {time.time() - t0:.0f}s -> {path.name}")
    for n, v in out["within"].items():
        print(f"  within  {n:<20} {np.mean(list(v.values())):.3f}")
    for n, d in out["cross"].items():
        for a, v in d.items():
            print(f"  cross   {n:<20} align={a:<10} {np.mean(list(v.values())):.3f}")


if __name__ == "__main__":
    main()
