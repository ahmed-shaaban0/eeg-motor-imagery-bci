"""Statistics and figures from results/benchmark_*.json. Writes results/statistics.json and assets/*.png."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bci.stats import bootstrap_ci, chance_threshold, holm, paired_test  # noqa: E402
from bci.style import AQUA, BLUE, INK, MUTED, ORANGE, use  # noqa: E402

plt = use()
OUT = ROOT / "assets"
DECODERS = ("CSP + LDA", "Tangent space + LR", "EEGNet")
COLOR = dict(zip(DECODERS, (ORANGE, BLUE, AQUA)))


def load():
    out = {"within": {}, "cross": {}, "n_trials": {}}
    for p in sorted((ROOT / "results").glob("benchmark_*.json")):
        d = json.loads(p.read_text())
        for k in ("within", "cross"):
            for name, v in d[k].items():
                out[k].setdefault(name, {}).update(v)
        out["n_trials"].update(d["n_trials"])
    return out


def statistics(res, subjects):
    vec = lambda d: np.array([d[s] for s in subjects])  # noqa: E731
    table, tests = {}, []
    trials = int(np.median([res["n_trials"][s] for s in subjects]))
    limit = chance_threshold(trials)
    for name in DECODERS:
        rows = {"within": vec(res["within"][name]), **{f"cross_{a}": vec(v) for a, v in res["cross"][name].items()}}
        for k, v in rows.items():
            table.setdefault(name, {})[k] = dict(
                zip(("mean", "lo", "hi"), bootstrap_ci(v)), above_chance=int((v >= limit).sum())
            )
        tests += [
            (f"{name}: aligned vs not", rows["cross_euclidean"], rows["cross_none"]),
            (f"{name}: online vs full alignment", rows["cross_online"], rows["cross_euclidean"]),
            (f"{name}: cross-subject aligned vs within-subject", rows["cross_euclidean"], rows["within"]),
        ]
    a = {n: vec(res["cross"][n]["euclidean"]) for n in DECODERS}
    tests += [
        (f"{x} vs {y}, cross-subject aligned", a[x], a[y])
        for x, y in ((DECODERS[1], DECODERS[0]), (DECODERS[2], DECODERS[0]), (DECODERS[2], DECODERS[1]))
    ]
    raw = [paired_test(x, y) for _, x, y in tests]
    adj = holm([p for _, p in raw])
    return dict(
        n_subjects=len(subjects),
        trials_per_subject=trials,
        chance_limit=limit,
        accuracy=table,
        tests=[dict(comparison=n, difference=d, p=p, p_holm=float(q)) for (n, _, _), (d, p), q in zip(tests, raw, adj)],
    )


def overview(st):
    cols = (
        ("within", "Own data only\n(30 trials)"),
        ("cross_none", "Other people,\nno alignment"),
        ("cross_online", "Other people,\nonline alignment"),
        ("cross_euclidean", "Other people,\nfull alignment"),
    )
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    for k, name in enumerate(DECODERS):
        for j, (c, _) in enumerate(cols):
            r = st["accuracy"][name][c]
            x = j + (k - 1) * 0.25
            ax.bar(x, r["mean"] - 0.5, 0.22, bottom=0.5, color=COLOR[name], label=name if j == 0 else None)
            ax.plot([x, x], [r["lo"], r["hi"]], color=INK, lw=1.2)
            ax.text(x, r["hi"] + 0.006, f"{100 * r['mean']:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(4), [t for _, t in cols])
    ax.set(
        ylim=(0.5, 0.8),
        ylabel="Accuracy on unseen trials (chance = 0.5)",
        title="Left vs right fist imagery, mean over subjects with 95 % CI",
    )
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=3)
    fig.savefig(OUT / "accuracy.png")


def per_subject(res, st, subjects):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True, sharex=True)
    for ax, name in zip(axes, DECODERS):
        x = np.array([res["cross"][name]["none"][s] for s in subjects])
        y = np.array([res["cross"][name]["euclidean"][s] for s in subjects])
        ax.plot([0.3, 1], [0.3, 1], color=MUTED, lw=1)
        ax.scatter(x, y, s=46, color=COLOR[name], edgecolor="white", lw=1, alpha=0.9)
        ax.axhline(st["chance_limit"], color=MUTED, lw=1.5, ls=(0, (6, 4)))
        ax.set(title=name, xlabel="Without alignment", xlim=(0.3, 1.02), ylim=(0.3, 1.02), aspect="equal")
        ax.text(
            0.97,
            0.05,
            f"better for {(y > x).sum()}, worse for {(y < x).sum()}",
            transform=ax.transAxes,
            ha="right",
            color=MUTED,
            fontsize=9,
        )
    axes[0].set_ylabel("With alignment")
    axes[0].text(0.31, st["chance_limit"] + 0.012, "above chance", color=MUTED, fontsize=9)
    fig.savefig(OUT / "alignment_per_subject.png")


def patterns(data_root, subjects, best):
    """CSP patterns of the subject with the highest within-subject accuracy, as scalp maps."""
    import mne

    from bci.data import channel_names, load_all
    from bci.features import CSP, covariances

    x, y, _ = load_all(data_root, [int(best)])[int(best)]
    csp = CSP(n_pairs=2).fit(covariances(x), y)
    info = mne.create_info(channel_names(data_root), 160.0, "eeg")
    info.set_montage("standard_1005")
    fig, axes = plt.subplots(1, 4, figsize=(9.5, 2.7))
    for ax, k, title in zip(
        axes, (0, 1, 3, 2), ("right fist, 1st", "right fist, 2nd", "left fist, 1st", "left fist, 2nd")
    ):
        p = csp.patterns_[k]
        lim = np.abs(p).max()
        mne.viz.plot_topomap(p, info, axes=ax, show=False, cmap="RdBu_r", vlim=(-lim, lim), contours=0)
        ax.set_title("Stronger for " + title, fontsize=9, loc="center", fontweight="normal")
    fig.suptitle(f"CSP patterns of subject {best}", fontsize=11, y=1.02)
    fig.savefig(OUT / "csp_patterns.png")


if __name__ == "__main__":
    data_root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "eegmmidb"
    OUT.mkdir(exist_ok=True)
    res = load()
    subjects = sorted(res["n_trials"], key=int)
    st = statistics(res, subjects)
    (ROOT / "results" / "statistics.json").write_text(json.dumps(st, indent=1))
    overview(st)
    per_subject(res, st, subjects)
    patterns(data_root, subjects, max(subjects, key=lambda s: res["within"]["CSP + LDA"][s]))
    for n, r in st["accuracy"].items():
        print(
            n,
            {
                k: f"{100 * v['mean']:.1f} [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}] >{v['above_chance']}"
                for k, v in r.items()
            },
        )
    for t in st["tests"]:
        print(f"{t['comparison']:<62} {100 * t['difference']:+5.1f} pp  p_holm {t['p_holm']:.2g}")
