import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import mannwhitneyu, entropy

warnings.filterwarnings("ignore")


def resolve_input(filename):
    for candidate in (filename, os.path.join("..", filename)):
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        f"Could not find '{filename}' in current directory or parent directory."
    )


OUT_DIR = "."

sns.set_theme(style="ticks", font_scale=1.1)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "#111111",
    "axes.labelcolor": "#111111",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "text.color": "#111111",
    "grid.color": "#e0e0e0",
    "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "savefig.dpi": 400,
})

ROCKET = sns.color_palette("rocket", 8)
GROUP_PAL = {"High": ROCKET[1], "Low": ROCKET[5]}


def bold_axes(ax):
    for tick in ax.get_xticklabels():
        tick.set_fontweight("bold")
    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")


def save(fig, name):
    fig.savefig(os.path.join(OUT_DIR, f"{name}.png"), dpi=400, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {name}.png + .pdf")


print("Loading TCGA-BRCA datasets ...")
tpm = pd.read_csv(resolve_input("TCGA-BRCA.star_tpm.tsv"), sep="\t", index_col=0)
mut = pd.read_csv(resolve_input("TCGA-BRCA.somaticmutation_wxs.tsv"), sep="\t")
cnv = pd.read_csv(resolve_input("TCGA-BRCA.gene-level_ascat2.tsv"), sep="\t", index_col=0)

# Retain primary tumors only (-01)
tumor_cols = [c for c in tpm.columns if "-01" in c]
tpm = tpm[tumor_cols]
print(f"Primary tumor TPM samples retained: {len(tpm.columns)}")

# Identify IQGAP3 (ENSG00000183856)
iqgap3_row = tpm[tpm.index.str.contains("ENSG00000183856", na=False)]
if iqgap3_row.empty:
    iqgap3_row = tpm[tpm.index.str.contains("IQGAP3", case=False, na=False)]
if iqgap3_row.empty:
    raise ValueError("IQGAP3 (ENSG00000183856) not found in TPM matrix.")

expr = iqgap3_row.iloc[0].dropna()
p20 = np.percentile(expr, 20)
p80 = np.percentile(expr, 80)

high_samples_raw = set(expr[expr >= p80].index)
low_samples_raw = set(expr[expr <= p20].index)

shared_samples = set(mut["sample"].unique()) & set(cnv.columns)
high_samples = high_samples_raw & shared_samples
low_samples = low_samples_raw & shared_samples
all_samples = list(high_samples | low_samples)

cnv_num = cnv.apply(pd.to_numeric, errors="coerce")

metrics = pd.DataFrame(index=all_samples)
metrics["Group"] = ["High" if s in high_samples else "Low" for s in metrics.index]

# Somatic Mutation Burden (TMB)
metrics["Mutation_Burden"] = mut.groupby("sample").size()

# Mutational Entropy (Shannon entropy across mutated genes per tumor)
clone_entropy = {}
for sample in all_samples:
    gene_counts = mut[mut["sample"] == sample]["gene"].value_counts()
    probs = gene_counts / gene_counts.sum()
    clone_entropy[sample] = entropy(probs) if len(probs) > 1 else 0.0
metrics["Mutational_Entropy"] = pd.Series(clone_entropy)

# CNV Burden and Genomic Instability Index (GII %)
metrics["CNV_Burden"] = (cnv_num - 2).abs().sum(axis=0)
total_loci = cnv_num.notna().sum(axis=0)
altered_loci = (cnv_num != 2).sum(axis=0)
metrics["GII"] = (altered_loci / total_loci.replace(0, np.nan)) * 100

metrics = metrics.dropna()
print(f"Final matched samples: High n={(metrics['Group']=='High').sum()}, Low n={(metrics['Group']=='Low').sum()}")

# Mann-Whitney U tests
FEATURES = ["GII", "CNV_Burden", "Mutation_Burden", "Mutational_Entropy"]
pvals = {}
for feat in FEATURES:
    hi = metrics.loc[metrics["Group"] == "High", feat]
    lo = metrics.loc[metrics["Group"] == "Low", feat]
    _, p = mannwhitneyu(hi, lo, alternative="two-sided")
    pvals[feat] = p
    print(f"  {feat:20s}: High med={hi.median():.2f}, Low med={lo.median():.2f}, p={p:.2e}")

# Figure 3A: Genomic Instability Index (GII)
fig, ax = plt.subplots(figsize=(5, 6))
sns.violinplot(data=metrics, x="Group", y="GII", palette=GROUP_PAL, inner="box", cut=0, ax=ax)
sns.stripplot(data=metrics, x="Group", y="GII", palette=GROUP_PAL, jitter=True, alpha=0.35, size=2.5, ax=ax)
ax.set_title(f"Genome Instability Index\np={pvals['GII']:.2e}", fontweight="bold")
ax.set_ylabel("Genome Instability Index (%)", fontweight="bold")
bold_axes(ax)
save(fig, "Fig3A_GII")

# Figure 3B: CNV Burden
fig, ax = plt.subplots(figsize=(5, 6))
sns.boxplot(data=metrics, x="Group", y="CNV_Burden", palette=GROUP_PAL, ax=ax)
sns.stripplot(data=metrics, x="Group", y="CNV_Burden", palette=GROUP_PAL, jitter=True, alpha=0.35, size=2.5, ax=ax)
ax.set_yscale("log")
ax.set_ylabel("CNV Burden per Sample", fontweight="bold")
ax.set_title(f"CNV Burden\np={pvals['CNV_Burden']:.2e}", fontweight="bold")
bold_axes(ax)
save(fig, "Fig3B_CNV_Burden")

# Figure 3C: Somatic Mutation Burden
fig, ax = plt.subplots(figsize=(5, 6))
sns.boxplot(data=metrics, x="Group", y="Mutation_Burden", palette=GROUP_PAL, ax=ax)
sns.stripplot(data=metrics, x="Group", y="Mutation_Burden", palette=GROUP_PAL, jitter=True, alpha=0.35, size=2.5, ax=ax)
ax.set_yscale("log")
ax.set_title(f"Somatic Mutational Burden per Sample\np={pvals['Mutation_Burden']:.2e}", fontweight="bold")
ax.set_ylabel("Somatic Mutations per Sample", fontweight="bold")
bold_axes(ax)
save(fig, "Fig3C_Mutation_Burden")

# Figure 3D: Mutational Entropy
fig, ax = plt.subplots(figsize=(5, 6))
sns.violinplot(data=metrics, x="Group", y="Mutational_Entropy", palette=GROUP_PAL, inner="box", cut=0, ax=ax)
sns.stripplot(data=metrics, x="Group", y="Mutational_Entropy", palette=GROUP_PAL, jitter=True, alpha=0.35, size=2.5, ax=ax)
ax.set_title(f"Mutational Entropy\np={pvals['Mutational_Entropy']:.2e}", fontweight="bold")
bold_axes(ax)
save(fig, "Fig3D_Mutational_Entropy")

metrics.to_csv(os.path.join(OUT_DIR, "Fig3_Genomic_Instability_Metrics.tsv"), sep="\t")
print("Saved: Fig3_Genomic_Instability_Metrics.tsv")
