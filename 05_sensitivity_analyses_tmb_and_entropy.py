import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import entropy, mannwhitneyu


def resolve_input(filename):
    for candidate in (filename, os.path.join("..", filename)):
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"Could not find '{filename}' in current directory or parent directory."
    )


OUT_DIR = "."

master = pd.read_csv("Master_Harmonized_Data_with_HRD_Purity.csv")
valid = master.dropna(subset=["IQGAP3_Group", "TMB"]).copy()

sns.set_theme(style="ticks")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 1.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "savefig.dpi": 300,
})
palette = {"High": "#b02a37", "Low": "#2c6194"}


def format_p(p):
    return f"p = {p:.2e}" if p < 0.001 else f"p = {p:.3f}"


summary_rows = []

# =============================================================
# TMB Sensitivity (Supplementary Figure 4C-E)
# =============================================================
fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
tmb_cohorts = [
    ("All Tumors (Full Cohort)", valid),
    ("Excluding TMB > 1,000", valid[valid["TMB"] <= 1000]),
    ("Excluding TMB > 500", valid[valid["TMB"] <= 500]),
]

for idx, (title, df_sub) in enumerate(tmb_cohorts):
    ax = axes[idx]
    hi = df_sub.loc[df_sub["IQGAP3_Group"] == "High", "TMB"]
    lo = df_sub.loc[df_sub["IQGAP3_Group"] == "Low", "TMB"]
    _, p = mannwhitneyu(hi, lo, alternative="two-sided")
    p_str = format_p(p)

    summary_rows.append({
        "Analysis": f"TMB: {title}",
        "N": len(df_sub),
        "High_Median": hi.median(),
        "Low_Median": lo.median(),
        "P_Value": p,
    })

    sns.boxplot(
        data=df_sub, x="IQGAP3_Group", y="TMB", hue="IQGAP3_Group",
        order=["Low", "High"], palette=palette, width=0.42, ax=ax,
        fliersize=3.5, boxprops=dict(alpha=0.85, edgecolor="#222222"),
        medianprops=dict(color="#222222", linewidth=1.5), legend=False
    )
    ax.set_yscale("log")
    ax.set_title(f"{title}\n(N = {len(df_sub)})", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("IQGAP3 Expression", fontweight="bold", fontsize=11)
    ax.set_ylabel("Total Mutation Burden (log scale)", fontweight="bold", fontsize=10.5)

    stats_text = f"Mann–Whitney U\n{p_str}\nHigh med: {hi.median():.1f}\nLow med: {lo.median():.1f}"
    ax.text(0.5, 0.90, stats_text, transform=ax.transAxes, ha="center", va="top", fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#fcfcfc", edgecolor="#d0d0d0", linewidth=0.8))

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "Fig_S4_TMB_Sensitivity_Analysis.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT_DIR, "Fig_S4_TMB_Sensitivity_Analysis.pdf"), bbox_inches="tight")
plt.close(fig)
print("Saved: Fig_S4_TMB_Sensitivity_Analysis.png + .pdf")

# =============================================================
# Somatic Mutation Entropy Sensitivity (Supplementary Figure 4A-B)
# =============================================================
mut = pd.read_csv(resolve_input("TCGA-BRCA.somaticmutation_wxs.tsv"), sep="\t")
mut["patient_12"] = mut["sample"].str[:12]
mut_nonsyn = mut[~mut["effect"].str.contains("synonymous_variant", na=False)]


def get_entropy_dict(df_mut):
    ent_raw, ent_norm = {}, {}
    for pid, g in df_mut.groupby("patient_12"):
        counts = g["gene"].value_counts()
        probs = counts / counts.sum()
        k = len(probs)
        h = entropy(probs) if k > 1 else 0.0
        ent_raw[pid] = h
        ent_norm[pid] = h / np.log(k) if k > 1 else 0.0
    return ent_raw, ent_norm


ent_all_raw, ent_all_norm = get_entropy_dict(mut)
ent_ns_raw, _ = get_entropy_dict(mut_nonsyn)

valid["Entropy_All"] = valid["patient_12"].map(ent_all_raw)
valid["Entropy_NonSyn"] = valid["patient_12"].map(ent_ns_raw)
valid["Entropy_Norm"] = valid["patient_12"].map(ent_all_norm)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
ent_comparisons = [
    ("All Somatic Variants\n(Raw Shannon Entropy)", "Entropy_All", "Distributional Entropy (All)", False),
    ("Non-Synonymous Only\n(Functional Filtered)", "Entropy_NonSyn", "Distributional Entropy (Non-Syn)", False),
    ("Normalized for Gene Count\n(Entropy / ln K)", "Entropy_Norm", "Normalized Entropy [0, 1]", True),
]

for idx, (title, col, ylabel, is_norm) in enumerate(ent_comparisons):
    ax = axes[idx]
    df_plot = valid.dropna(subset=["IQGAP3_Group", col])
    hi = df_plot.loc[df_plot["IQGAP3_Group"] == "High", col]
    lo = df_plot.loc[df_plot["IQGAP3_Group"] == "Low", col]
    _, p = mannwhitneyu(hi, lo, alternative="two-sided")
    p_str = format_p(p)

    summary_rows.append({
        "Analysis": f"Entropy: {col}",
        "N": len(df_plot),
        "High_Median": hi.median(),
        "Low_Median": lo.median(),
        "P_Value": p,
    })

    sns.boxplot(
        data=df_plot, x="IQGAP3_Group", y=col, hue="IQGAP3_Group",
        order=["Low", "High"], palette=palette, width=0.42, ax=ax,
        fliersize=3.5, boxprops=dict(alpha=0.85, edgecolor="#222222"),
        medianprops=dict(color="#222222", linewidth=1.5), legend=False
    )
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("IQGAP3 Expression", fontweight="bold", fontsize=11)
    ax.set_ylabel(ylabel, fontweight="bold", fontsize=10.5)

    stats_text = f"Mann–Whitney U\n{p_str}\nHigh med: {hi.median():.2f}\nLow med: {lo.median():.2f}"
    y_pos = 0.15 if is_norm else 0.90
    va_pos = "bottom" if is_norm else "top"
    ax.text(0.5, y_pos, stats_text, transform=ax.transAxes, ha="center", va=va_pos, fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#fcfcfc", edgecolor="#d0d0d0", linewidth=0.8))

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "Fig_S4_Mutational_Entropy_Sensitivity.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT_DIR, "Fig_S4_Mutational_Entropy_Sensitivity.pdf"), bbox_inches="tight")
plt.close(fig)
print("Saved: Fig_S4_Mutational_Entropy_Sensitivity.png + .pdf")

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(OUT_DIR, "Fig_S4_Sensitivity_Summary.csv"), index=False)
print("\nSensitivity Analysis Summary:")
print(summary_df.to_string(index=False))
