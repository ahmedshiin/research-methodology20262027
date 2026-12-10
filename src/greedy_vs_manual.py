import pandas as pd
from scipy.stats import wilcoxon
df = pd.read_csv("results/results_per_fold.csv")
for model in ["svm", "rf"]:
    for k in [4, 6]:
        g = df[(df.model == model) & (df.method == "greedy") & (df.k == k)].sort_values("fold")
        m = df[(df.model == model) & (df.method == "manual") & (df.k == k)].sort_values("fold")
        gain = (g.accuracy.values - m.accuracy.values).mean()
        print(model, k, f"gain={gain:+.4f}", f"p={wilcoxon(g.accuracy.values, m.accuracy.values).pvalue:.4f}")