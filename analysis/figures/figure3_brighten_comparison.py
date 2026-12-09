"""Figure 3: PHQ-9 course and completion in SynMDD-3K and Brighten.

Values are the aggregates in brighten_comparison_results.txt (Brighten pooled,
baseline PHQ-9 >= 10; SynMDD-3K base-case release, seed 42).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

weeks = [0, 2, 4, 6, 8, 10, 12]
br_mean = [16.12, 11.76, 10.12, 9.33, 9.53, 9.22, 8.73]
sy_mean = [17.56, 16.73, 15.12, 13.78, 12.87, 12.18, 11.68]
br_comp = [100.0, 30.7, 28.0, 22.1, 19.6, 17.4, 15.5]
sy_comp = [100.0, 72.5, 69.3, 65.8, 65.9, 62.7, 60.1]

BR, SY = "#f47230", "#257de0"
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
panels = [(axes[0], br_mean, sy_mean, "Mean PHQ-9 score (completers)", (0, 20), "(a)"),
          (axes[1], br_comp, sy_comp, "Participants completing (%)", (0, 105), "(b)")]
for ax, b, s, ylab, ylim, tag in panels:
    ax.plot(weeks, s, color=SY, lw=2, marker="o", ms=5, mec="white", mew=1.2, label="SynMDD-3K")
    ax.plot(weeks, b, color=BR, lw=2, ls="--", marker="s", ms=5, mec="white", mew=1.2, label="Brighten")
    ax.set_xticks(weeks); ax.set_xlabel("Week"); ax.set_ylabel(ylab); ax.set_ylim(*ylim); ax.set_xlim(-0.6, 14.8)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.text(12.4, s[-1], "SynMDD-3K", color=INK, va="center", fontsize=8)
    ax.text(12.4, b[-1], "Brighten", color=INK, va="center", fontsize=8)
    ax.text(-0.18, 1.04, tag, transform=ax.transAxes, fontsize=10, fontweight="bold", color=INK)

fig.tight_layout()
fig.savefig("Figure3_Brighten_comparison.png", dpi=300)
print("ok")
