"""Generate Fig. 2 (fig_froc_tia_audit.png) with OnlineQuantile budget sweep."""
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

os.makedirs(r"D:\EEG_Research\paper\figures", exist_ok=True)
froc_df = pd.read_csv(r"D:\EEG_Research\experiments\metrics\frozen_froc_14patients.csv")
oq_df = pd.read_csv(r"D:\EEG_Research\experiments\metrics\online_quantile_budget_sweep.csv")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

# Panel A: Event Sensitivity vs Pooled Interictal Time-in-Alarm (TIA %)
froc_sorted = froc_df.sort_values("pooled_tia_pct")
ax1.plot(
    froc_sorted["pooled_tia_pct"],
    froc_sorted["ev_sens_pct"],
    "-o",
    color="#1f77b4",
    lw=2.0,
    ms=4.5,
    label="Frozen FROC Sweep (τ=0.50–0.999)",
    zorder=3,
)

# OnlineQuantile Budget Sweep (1%, 2%, 5%, 10%)
ax1.plot(
    oq_df["pooled_tia_pct"],
    oq_df["ev_sens_pct"],
    "-s",
    color="#2ca02c",
    lw=2.2,
    ms=6.5,
    label="OnlineQuantile Sweep (1%, 2%, 5%, 10%)",
    zorder=5,
)
for _, row in oq_df.iterrows():
    b = int(row["budget_pct"])
    dx, dy = (0.9, -4.5) if b in (1, 2) else (0.9, 2.0)
    ax1.annotate(
        f"{b}%",
        (row["pooled_tia_pct"], row["ev_sens_pct"]),
        xytext=(row["pooled_tia_pct"] + dx, row["ev_sens_pct"] + dy),
        fontsize=8.0,
        color="#1b6b1b",
        fontweight="bold",
    )

# Key comparative operating points
points = [
    ("Full 5-Gate (4s)", 5.81, 48.94, "#d62728", "D", 7.5, (-1.0, -9.5)),
    ("Full 5-Gate+L2-SP", 42.56, 97.87, "#9467bd", "^", 7.5, (-13.5, -9.0)),
    ("BiasOnly TTA", 44.97, 97.87, "#8c564b", "v", 7.0, (-12.5, -15.5)),
    ("EM Label-Shift", 47.23, 97.87, "#e377c2", "P", 7.0, (-14.5, -22.0)),
    ("TENT", 33.38, 95.74, "#ff7f0e", "X", 7.0, (-4.0, -9.5)),
    ("EATA (eval)", 45.49, 97.87, "#17becf", "p", 7.0, (-9.0, 2.0)),
    ("SHOT", 34.69, 38.30, "#7f7f7f", "<", 6.5, (1.2, -2.5)),
    ("SAR (eval)", 33.17, 31.91, "#bcbd22", ">", 6.5, (1.2, -3.5)),
]
for name, x, y, c, m, ms, offset in points:
    ax1.scatter([x], [y], color=c, marker=m, s=ms**2, zorder=6, edgecolors="black", linewidths=0.5)
    ax1.annotate(name, (x, y), xytext=(x + offset[0], y + offset[1]), fontsize=7.8, color="#222222")

ax1.axvline(5.81, color="#d62728", ls="--", lw=1.0, alpha=0.5)
ax1.set_xlabel("Pooled Interictal Time-in-Alarm (TIA %)")
ax1.set_ylabel("Event Sensitivity (%)")
ax1.set_title("A. Sensitivity vs. Time-in-Alarm (14 Siena Patients)")
ax1.set_xlim(-1.5, 51.0)
ax1.set_ylim(-3.0, 106.0)
ax1.grid(True, linestyle=":", alpha=0.5)
ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

# Panel B: 14-Patient Prequential Counterfactual Harm Audit
cats = ["Harmful Updates\nRejected", "Non-Harmful\nRejected", "Matched Random\nGate (93.80%)"]
vals = [97.35, 93.48, 93.80]
colors = ["#d62728", "#ff9896", "#7f7f7f"]
bars = ax2.bar(cats, vals, color=colors, width=0.52, edgecolor="black", linewidth=0.7, zorder=3)
for bar, v in zip(bars, vals):
    ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 0.8, f"{v:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.0)

ax2.set_ylim(80.0, 102.0)
ax2.set_ylabel("Rejection Rate (%)")
ax2.set_title("B. Prequential Harm Audit (31,714 Candidates, H=5)")
ax2.grid(True, axis="y", linestyle=":", alpha=0.5)
ax2.annotate(
    "Patient-level selectivity Δ:\n−0.47 pp (95% CI [−8.94, +6.53])",
    xy=(1.5, 93.6),
    xytext=(0.55, 83.0),
    fontsize=8.5,
    bbox=dict(boxstyle="round,pad=0.35", fc="#fff8dc", ec="#ccb870", lw=0.8),
)

plt.tight_layout()
out_path = r"D:\EEG_Research\paper\figures\fig_froc_tia_audit.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved {out_path}")
