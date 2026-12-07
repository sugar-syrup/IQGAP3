import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")


def resolve_input(filename):
    for candidate in (filename, os.path.join("..", filename)):
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"Could not find '{filename}' in current directory or parent directory."
    )


OUT_DIR = "."

ROCKET = sns.color_palette("rocket", 8)
HIGH_COL = ROCKET[1]
LOW_COL = ROCKET[5]
STAT_COL = "#222222"

sns.set_theme(style="ticks", font_scale=1.1)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#111111",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "text.color": "#111111",
    "grid.color": "#e0e0e0",
    "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "savefig.dpi": 300,
})

TOP10_BRCA_GENES = [
    "TP53", "PIK3CA", "TTN", "CDH1", "GATA3",
    "MUC16", "KMT2C", "MAP3K1", "USH2A", "BRCA2"
]


def pval_str(p):
    if p < 0.0001:
        return "****"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


print("Loading TCGA-BRCA TPM and somatic mutation datasets ...")
tpm = pd.read_csv(resolve_input("TCGA-BRCA.star_tpm.tsv"), sep="\t", index_col=0)
mut = pd.read_csv(resolve_input("TCGA-BRCA.somaticmutation_wxs.tsv"), sep="\t")

iqgap3_row = tpm[tpm.index.str.contains("ENSG00000183856", na=False)]
if iqgap3_row.empty:
    iqgap3_row = tpm[tpm.index.str.contains("IQGAP3", case=False, na=False)]
if iqgap3_row.empty:
    raise ValueError("IQGAP3 (ENSG00000183856) not found in TPM matrix.")

iqgap3_expr = iqgap3_row.iloc[0].dropna()
p20 = np.percentile(iqgap3_expr, 20)
p80 = np.percentile(iqgap3_expr, 80)

high_samples = set(iqgap3_expr[iqgap3_expr >= p80].index)
low_samples = set(iqgap3_expr[iqgap3_expr <= p20].index)
print(f"IQGAP3 High (>=p80): n={len(high_samples)} | IQGAP3 Low (<=p20): n={len(low_samples)}")

mut_high = mut[mut["sample"].isin(high_samples)]
mut_low = mut[mut["sample"].isin(low_samples)]

rows = []
for gene in TOP10_BRCA_GENES:
    a = mut_high[mut_high["gene"] == gene]["sample"].nunique()
    b = len(high_samples) - a
    c = mut_low[mut_low["gene"] == gene]["sample"].nunique()
    d = len(low_samples) - c
    oddsratio, p = stats.fisher_exact([[a, b], [c, d]])
    rows.append({
        "Gene": gene,
        "High_Mut": a,
        "High_Total": len(high_samples),
        "High_Pct": a / len(high_samples) * 100,
        "Low_Mut": c,
        "Low_Total": len(low_samples),
        "Low_Pct": c / len(low_samples) * 100,
        "OddsRatio": oddsratio,
        "P_Value": p,
    })

freq_df = pd.DataFrame(rows).sort_values("High_Pct", ascending=True).reset_index(drop=True)
freq_df.to_csv(os.path.join(OUT_DIR, "Fig3E_Mutation_Frequencies.csv"), index=False)
print("\nMutation Frequency Statistics (Fisher's exact test):")
print(freq_df[["Gene", "High_Pct", "Low_Pct", "OddsRatio", "P_Value"]].to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 6))
y_pos = np.arange(len(freq_df))
bh = 0.36

ax.barh(y_pos + bh / 2, freq_df["High_Pct"], height=bh,
        color=HIGH_COL, alpha=0.88, label=f"IQGAP3 High (n={len(high_samples)})")
ax.barh(y_pos - bh / 2, freq_df["Low_Pct"], height=bh,
        color=LOW_COL, alpha=0.88, label=f"IQGAP3 Low (n={len(low_samples)})")

ax.set_yticks(y_pos)
ax.set_yticklabels(freq_df["Gene"], fontsize=10.5, fontweight="bold", style="italic")
ax.set_xlabel("Mutation Frequency (% of samples)")
ax.set_title("Top BRCA Mutated Genes - Mutation Frequency\nIQGAP3 High vs Low - TCGA-BRCA",
             fontweight="bold", pad=10)
ax.xaxis.grid(True, alpha=0.5, zorder=0)
ax.set_axisbelow(True)

xmax = max(freq_df["High_Pct"].max(), freq_df["Low_Pct"].max())
ax.set_xlim(0, xmax * 1.18)

for i, row in freq_df.iterrows():
    star = pval_str(row["P_Value"])
    x_pos = max(row["High_Pct"], row["Low_Pct"]) + xmax * 0.02
    ax.text(x_pos, i, star, va="center", color=STAT_COL, fontsize=11, fontweight="bold")

ax.legend(fontsize=9.5, loc="lower right")
fig.text(0.5, -0.02,
         "Fisher Exact Test | *p<0.05  **p<0.01  ***p<0.001  ****p<0.0001 | TCGA-BRCA",
         ha="center", fontsize=8, color="#666666")
sns.despine(fig=fig)

fig.savefig(os.path.join(OUT_DIR, "Fig3E_Mutation_Frequencies.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT_DIR, "Fig3E_Mutation_Frequencies.pdf"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved: Fig3E_Mutation_Frequencies.png + .pdf + .csv")
