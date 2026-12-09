"""Figure 2: the four-layer SynMDD generator (schematic)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK, INK2, GREY = "#1f1f1f", "#555555", "#8a8a8a"
FILL = ["#e8f0fb", "#eaf5ec", "#fdf2e6", "#f3ecf8"]
EDGE = ["#3b6fb6", "#3f8a4f", "#c27a2c", "#7d5aa6"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})

fig, ax = plt.subplots(figsize=(7.6, 6.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 96); ax.axis("off")

def box(x, y, w, h, fill, edge, lw=1.2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                fc=fill, ec=edge, lw=lw, ls=ls))

def arrow(p1, p2, col=INK2, ls="-", rad=0.0, lw=1.1):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=10, lw=lw,
                                 color=col, ls=ls, connectionstyle=f"arc3,rad={rad}"))

# Participant setup
box(1, 8, 14.5, 84, "#f4f4f4", GREY)
ax.text(8.25, 89, "Participant\nsetup", ha="center", va="top", fontweight="bold", color=INK)
ax.text(8.25, 80, "Baseline\nPHQ-9\n(10 to 27)\n\n12 hidden\ntraits:\nsensitivity,\nresponse\ndelay,\nvolatility,\nworsening\nrisk,\nengagement,\nlife events,\nmissingness,\ndropout,\nbehaviour\n\nused in all\nfour layers", ha="center", va="top", color=INK, fontsize=7)

X, Wd = 24, 48
layers = [
    ("Layer 1. Hidden symptom state", "S(t) = B − C(t) + D(t) + L(t) + ε(t)\nbaseline, treatment effect, deterioration,\nlife events, AR(1) daily fluctuation"),
    ("Layer 2. Treatment", "Allocation by baseline severity\nEffect: potential × sensitivity × execution\n× time course; reviews at weeks 4 and 8"),
    ("Layer 3. Measurement", "PHQ-9: 14-day mean + error, weeks 0 to 12\nEMA: four daily items\nPassive: sleep, activity, mobility, calls, physiology"),
    ("Layer 4. Observation", "Study dropout; daily availability per stream\nDevice structure (wearable, phone, GPS, iOS)\nMissing values left missing"),
]
ys = [75, 54, 33, 12]
H = 15
for i, ((title, body), y) in enumerate(zip(layers, ys)):
    box(X, y, Wd, H, FILL[i], EDGE[i])
    ax.text(X + 2, y + H - 1.8, title, ha="left", va="top", fontweight="bold", color=INK)
    ax.text(X + 2, y + H - 6.2, body, ha="left", va="top", color=INK, fontsize=7.2)

for y in ys:
    arrow((15.9, y + H / 2), (19.0, y + H / 2), col=GREY)

arrow((40, 75), (40, 69.6)); ax.text(41, 72.2, "S(t)", color=INK2, fontsize=7.2, va="center")
arrow((56, 69.6), (56, 75), col=EDGE[1]); ax.text(57, 72.2, "C(t)", color=EDGE[1], fontsize=7.2, va="center")
ax.plot([24, 21.3, 21.3], [80, 80, 41], color=INK2, lw=1.1)
arrow((21.3, 41), (23.6, 41))
ax.text(20.6, 60, "S(t)", color=INK2, fontsize=7.2, rotation=90, ha="center", va="center",
        bbox=dict(fc="white", ec="none", pad=0.6))
arrow((64, 48.6), (64, 54), col=EDGE[2], ls="--")
ax.text(65, 51.3, "PHQ-9 at review", color=EDGE[2], fontsize=7, va="center")
arrow((48, 33), (48, 27.6))

box(78, 33, 21, 15, "#ffffff", "#333333", lw=1.0, ls="--")
ax.text(88.5, 46.2, "Complete data", ha="center", va="top", fontweight="bold", color=INK)
ax.text(88.5, 42.2, "No missingness;\ncomplete outcome labels\nand hidden-course flag\n(benchmark truth)", ha="center", va="top", color=INK, fontsize=6.8)
box(78, 12, 21, 15, "#ffffff", "#333333", lw=1.4)
ax.text(88.5, 25.2, "Released dataset", ha="center", va="top", fontweight="bold", color=INK)
ax.text(88.5, 21.2, "Observed data with\nmissingness; outcomes\nderived from\nobserved PHQ-9", ha="center", va="top", color=INK, fontsize=6.8)
arrow((72.4, 40.5), (77.6, 40.5))
arrow((72.4, 19.5), (77.6, 19.5))

ax.text(1, 3.2, "Solid arrows: forward generation, once per participant per simulated day. Dashed arrow: the PHQ-9 generated at a review informs\nthe review decision. Measurements never feed back into the symptom state; outcome labels are derived after generation.",
        ha="left", va="center", color=INK2, fontsize=6.8)
fig.savefig("Figure2_four_layer_generator.png", dpi=300, bbox_inches="tight")
print("ok")
