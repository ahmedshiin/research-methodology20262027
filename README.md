# One Landmark per Finger: Selecting MediaPipe Hand Landmarks for Static Gesture Recognition

Research project — Research Methodology course, Master DSC, Université Jean Monnet Saint-Étienne.
Authors: Ahmed Benmalek, Alexis Mouroux

## Summary

[Gil-Martín et al. (ICAART 2025)](https://scitepress.org/PublishedPapers/2025/130535) showed that 4 or 6
MediaPipe hand landmarks, **chosen by hand**, are almost enough to recognize **dynamic** gestures.
We study whether **data-driven** landmark selection works better, and which landmarks matter for
**static** gestures, on the 33 gesture classes of HaGRIDv2.

**Research question.** Can automatic landmark selection find better subsets than manual selection,
and are the useful landmarks different for static gestures?

- **H1.** With the same number of landmarks, automatic selection is at least as accurate as the manual selection.
- **H2.** For static gestures, the useful landmarks are on the fingers, not on the wrist.

**Main results (SVM, test accuracy):**

| Method | k = 4 | k = 6 | k = 8 |
|---|---|---|---|
| Random subsets | 78.8 % | 86.8 % | 88.2 % |
| Manual (Gil-Martín et al.) | 79.0 % | 92.3 % | – |
| Greedy forward selection | **90.0 %** | **93.6 %** | **94.7 %** |
| All 21 landmarks | 94.6 % | | |

Eight landmarks chosen by greedy selection match the full skeleton, and the best subsets we found place
one landmark near the tip of each finger (an observation, not a hypothesis tested directly).
Full results are in `results/` and in the paper.

## Repository structure

```
├── README.md
├── venue.txt               target venue (ICAART), track, and how it was chosen and verified
├── requirements.txt
├── src/
│   ├── load_hagrid.py      reads the HaGRIDv2 annotations -> hagrid_landmarks.npz
│   ├── experiments.py      landmark selection + evaluation -> results/
│   ├── make_figures.py     paper figures -> figures/
│   └── greedy_vs_manual.py paired Wilcoxon tests, greedy vs manual (k = 4, 6)
├── results/                outputs of our run (CSV, JSON, PNG)
├── paper/                  Overleaf export of the paper (LaTeX sources, SCITEPRESS template)
└── slides/                 presentation
```

## Reproducing the experiments

### 1. Install the dependencies

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

### 2. Download the data

Only the annotations are needed (the images are not used). Download the HaGRIDv2 annotations with
MediaPipe landmarks from the [official repository](https://github.com/hukenovs/hagrid):

https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/annotations_with_landmarks/annotations.zip

Unzip it so that you get:

```
data/annotations/train/call.json, dislike.json, ...
data/annotations/val/...
data/annotations/test/...
```

### 3. Run the pipeline (from the repository root)

```bash
# 2,000 hands per class and per split (a few minutes)
python src/load_hagrid.py --root data/annotations --max-per-class 2000 --out hagrid_landmarks.npz

# landmark selection and evaluation (about 15 minutes on a laptop)
python src/experiments.py --data hagrid_landmarks.npz --out-dir results

# figures of the paper
python src/make_figures.py --results results --out figures
```

All random choices use a fixed seed (`--seed 0`), so the results should be identical with the same
library versions. A quick smoke test (a few minutes) is available:

```bash
python src/experiments.py --data hagrid_landmarks.npz --out-dir results_quick \
    --n-select 50 --n-train 100 --n-test 200 --ks 4 6
```

### Outputs

| File | Content |
|---|---|
| `results/summary.csv` | mean and std of accuracy and macro-F1 per classifier, method and k |
| `results/tests_vs_random.csv` | paired Wilcoxon tests of each method against random subsets |
| `results/results_per_fold.csv` | scores on each of the 10 user-disjoint test groups |
| `results/selections.json` | landmarks selected by each method, greedy order and scores |
| `figures/fig_accuracy_vs_k.pdf` | accuracy vs number of landmarks |
| `figures/fig_hand_subsets.pdf` | 4-landmark subsets drawn on a hand |

## Protocol in short

- Official HaGRIDv2 train / val / test splits (different people in each split).
- Landmarks normalized: wrist at the origin, scaled by the wrist to middle-finger-base distance.
- Selection methods: manual (Gil-Martín et al.), mutual information (filter), Random Forest importance
  (embedded), greedy forward selection with an SVM scored on the validation set (wrapper), random subsets (control).
- Classifiers: SVM (RBF, C = 10) and Random Forest (200 trees), trained on 500 hands per class.
- Evaluation on 66,000 test hands split into 10 groups of different users: mean ± std and paired Wilcoxon tests.

## Reference

Gil-Martín, M., Marini, M. R., Martín-Fernández, I., Esteban-Romero, S., and Cinque, L. (2025).
Hand Gesture Recognition Using MediaPipe Landmarks and Deep Learning Networks.
In *Proceedings of ICAART 2025*, Volume 3, pages 24–30. SCITEPRESS. DOI: 10.5220/0013053500003890.
