"""
Landmark-selection experiments on HaGRIDv2 (static gestures).

Research question: can data-driven landmark selection find more informative
subsets of MediaPipe hand landmarks than manual selection (Gil-Martin et al.,
2025), and which landmarks matter for static gestures?

Protocol (the official HaGRID splits are already subject-disjoint):
  * selection   : rankings / greedy search use TRAIN (and VAL for the greedy score)
  * evaluation  : models are trained on TRAIN and scored on TEST, which is split
                  into user-disjoint groups -> mean +/- std over groups,
                  paired Wilcoxon tests against the random baseline.

Methods compared, for each k (number of landmarks kept):
  all     : the 21 landmarks (reference)
  manual  : subsets from the original paper (fill MANUAL_SUBSETS below)
  mi      : filter, mutual information between each landmark and the class
  rf      : embedded, Random-Forest impurity importance summed per landmark
  greedy  : wrapper, forward selection with an SVM scored on VAL
  random  : random subsets (control group), averaged over several draws

Usage:
    python experiments.py --data hagrid_landmarks.npz --out-dir results
Quick smoke test (a few minutes):
    python experiments.py --data hagrid_landmarks.npz --out-dir results_quick \
        --n-select 50 --n-train 100 --n-test 200 --ks 4 6
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_LANDMARKS = 21
LANDMARK_NAMES = [
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_mcp", "index_pip", "index_dip", "index_tip",
    "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
    "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
]

# Manual subsets from Gil-Martin et al. (ICAART 2025), section 3:
#   6 landmarks = wrist + the five fingertips
#   4 landmarks = wrist + thumb, index and middle fingertips
# Note: with our wrist-centred normalisation the wrist is always (0, 0), so in
# the static setting these subsets carry only 5 and 3 informative landmarks.
MANUAL_SUBSETS = {4: [0, 4, 8, 12], 6: [0, 4, 8, 12, 16, 20]}


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def subsample(X, y, users, n_per_class, rng):
    """Keep at most n_per_class samples of each class (None = keep all)."""
    if n_per_class is None:
        return X, y, users
    idx = []
    for c in np.unique(y):
        cls = np.flatnonzero(y == c)
        idx.append(rng.choice(cls, min(n_per_class, len(cls)), replace=False))
    idx = np.sort(np.concatenate(idx))
    return X[idx], y[idx], users[idx]


def feats(X, subset):
    """(n, 21, 2) -> (n, 2*len(subset)) using only the chosen landmarks."""
    return X[:, list(subset), :].reshape(len(X), -1)


def make_model(name, seed):
    if name == "svm":
        # Same family as the Gesture Fighter classifier. C/gamma are fixed for
        # every method so that only the landmark subset changes.
        return make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)
    raise ValueError(name)


# ----------------------------------------------------------------------------
# selection methods (each returns landmarks ordered from most to least useful)
# ----------------------------------------------------------------------------
def rank_mutual_info(X, y, seed):
    mi = mutual_info_classif(X.reshape(len(X), -1), y, random_state=seed)
    per_landmark = mi.reshape(N_LANDMARKS, 2).sum(axis=1)
    return list(np.argsort(-per_landmark)), per_landmark


def rank_random_forest(X, y, seed):
    rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)
    rf.fit(X.reshape(len(X), -1), y)
    per_landmark = rf.feature_importances_.reshape(N_LANDMARKS, 2).sum(axis=1)
    return list(np.argsort(-per_landmark)), per_landmark


def greedy_forward(X_tr, y_tr, X_va, y_va, k_max, seed):
    """Add, one at a time, the landmark that most improves VAL accuracy."""
    selected, history = [], []
    remaining = list(range(N_LANDMARKS))
    for step in range(k_max):
        best, best_acc = None, -1.0
        for lm in remaining:
            cand = selected + [lm]
            model = make_model("svm", seed).fit(feats(X_tr, cand), y_tr)
            acc = accuracy_score(y_va, model.predict(feats(X_va, cand)))
            if acc > best_acc:
                best, best_acc = lm, acc
        selected.append(best)
        remaining.remove(best)
        history.append(best_acc)
        log(f"  greedy step {step + 1}/{k_max}: +{LANDMARK_NAMES[best]} -> val acc {best_acc:.4f}")
    return selected, history


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="hagrid_landmarks.npz")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--ks", type=int, nargs="+", default=[4, 6, 8])
    p.add_argument("--models", nargs="+", default=["svm", "rf"])
    p.add_argument("--n-select", type=int, default=200,
                   help="samples per class used by the selection methods")
    p.add_argument("--n-train", type=int, default=500,
                   help="samples per class used to train the evaluated models")
    p.add_argument("--n-test", type=int, default=None,
                   help="samples per class used for testing (default: all)")
    p.add_argument("--test-folds", type=int, default=10,
                   help="user-disjoint groups the test set is split into")
    p.add_argument("--random-repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # allow_pickle: user ids can be stored as an object array (e.g. if some are missing)
    d = np.load(args.data, allow_pickle=True)
    classes = list(d["classes"])
    X_tr_all, y_tr_all, u_tr_all = d["X_train"], d["y_train"], d["users_train"].astype(str)
    X_va_all, y_va_all, u_va_all = d["X_val"], d["y_val"], d["users_val"].astype(str)
    X_te, y_te, u_te = subsample(d["X_test"], d["y_test"], d["users_test"].astype(str), args.n_test, rng)
    log(f"{len(classes)} classes | train {len(X_tr_all)} | val {len(X_va_all)} | test {len(X_te)}")

    # ---------------- selection (never sees the test set) ----------------
    X_sel, y_sel, _ = subsample(X_tr_all, y_tr_all, u_tr_all, args.n_select, rng)
    X_sva, y_sva, _ = subsample(X_va_all, y_va_all, u_va_all, args.n_select, rng)
    k_max = max(args.ks)

    log("ranking: mutual information")
    mi_order, mi_scores = rank_mutual_info(X_sel, y_sel, args.seed)
    log("ranking: random forest importance")
    rf_order, rf_scores = rank_random_forest(X_sel, y_sel, args.seed)
    log(f"greedy forward selection up to k={k_max}")
    greedy_order, greedy_hist = greedy_forward(X_sel, y_sel, X_sva, y_sva, k_max, args.seed)

    subsets = {("all", N_LANDMARKS): list(range(N_LANDMARKS))}
    for k in args.ks:
        subsets[("mi", k)] = mi_order[:k]
        subsets[("rf", k)] = rf_order[:k]
        subsets[("greedy", k)] = greedy_order[:k]
        if MANUAL_SUBSETS.get(k):
            subsets[("manual", k)] = list(MANUAL_SUBSETS[k])
        for r in range(args.random_repeats):
            subsets[(f"random#{r}", k)] = sorted(rng.choice(N_LANDMARKS, k, replace=False).tolist())

    with open(out / "selections.json", "w", encoding="utf-8") as fh:
        json.dump({
            "mi_scores": dict(zip(LANDMARK_NAMES, map(float, mi_scores))),
            "rf_scores": dict(zip(LANDMARK_NAMES, map(float, rf_scores))),
            "greedy_order": [LANDMARK_NAMES[i] for i in greedy_order],
            "greedy_val_acc": greedy_hist,
            "subsets": {f"{m}_k{k}": [LANDMARK_NAMES[i] for i in s] for (m, k), s in subsets.items()},
        }, fh, indent=2)

    # ---------------- evaluation on the test set ----------------
    X_tr, y_tr, _ = subsample(X_tr_all, y_tr_all, u_tr_all, args.n_train, rng)
    test_groups = [idx for _, idx in GroupKFold(n_splits=args.test_folds).split(X_te, y_te, u_te)]

    rows = []
    for model_name in args.models:
        for (method, k), subset in subsets.items():
            t0 = time.time()
            model = make_model(model_name, args.seed).fit(feats(X_tr, subset), y_tr)
            pred = model.predict(feats(X_te, subset))
            for fold, idx in enumerate(test_groups):
                rows.append({
                    "model": model_name, "method": method.split("#")[0], "draw": method,
                    "k": k, "fold": fold,
                    "accuracy": accuracy_score(y_te[idx], pred[idx]),
                    "f1_macro": f1_score(y_te[idx], pred[idx], average="macro"),
                })
            log(f"{model_name:<4} {method:<10} k={k:<2} acc={accuracy_score(y_te, pred):.4f} "
                f"({time.time() - t0:.1f}s)")

    df = pd.DataFrame(rows)
    df.to_csv(out / "results_per_fold.csv", index=False)

    # random baseline: average the draws first, so each fold has one value
    per_fold = df.groupby(["model", "method", "k", "fold"], as_index=False)[["accuracy", "f1_macro"]].mean()
    summary = (per_fold.groupby(["model", "method", "k"])[["accuracy", "f1_macro"]]
               .agg(["mean", "std"]).round(4))

    # paired Wilcoxon test of each method against the random baseline
    tests = []
    for (model_name, method, k), g in per_fold.groupby(["model", "method", "k"]):
        if method in ("random", "all"):
            continue
        base = per_fold[(per_fold.model == model_name) & (per_fold.method == "random") & (per_fold.k == k)]
        a = g.sort_values("fold")["accuracy"].values
        b = base.sort_values("fold")["accuracy"].values
        if len(a) == len(b) and np.any(a != b):
            tests.append({"model": model_name, "method": method, "k": k,
                          "mean_gain_vs_random": float(np.mean(a - b)),
                          "wilcoxon_p": float(wilcoxon(a, b).pvalue)})
    tests = pd.DataFrame(tests)

    summary.to_csv(out / "summary.csv")
    tests.to_csv(out / "tests_vs_random.csv", index=False)
    print("\n=== Summary (mean / std over user-disjoint test groups) ===")
    print(summary.to_string())
    if len(tests):
        print("\n=== Paired Wilcoxon test vs random subsets (accuracy) ===")
        print(tests.round(4).to_string(index=False))

    # ---------------- figure: accuracy vs k ----------------
    fig, axes = plt.subplots(1, len(args.models), figsize=(5.5 * len(args.models), 4), squeeze=False)
    for ax, model_name in zip(axes[0], args.models):
        sub = per_fold[per_fold.model == model_name]
        ref = sub[sub.method == "all"]["accuracy"].mean()
        ax.axhline(ref, color="grey", ls="--", label="all 21 landmarks")
        for method in [m for m in ["manual", "mi", "rf", "greedy", "random"] if m in set(sub.method)]:
            agg = sub[sub.method == method].groupby("k")["accuracy"].agg(["mean", "std"])
            ax.errorbar(agg.index, agg["mean"], yerr=agg["std"], marker="o", capsize=3, label=method)
        ax.set_title(model_name.upper())
        ax.set_xlabel("number of landmarks (k)")
        ax.set_ylabel("test accuracy")
        ax.set_xticks(args.ks)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "accuracy_vs_k.png", dpi=200)
    log(f"done -> {out.resolve()}")


if __name__ == "__main__":
    main()
