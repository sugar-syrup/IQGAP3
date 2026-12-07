import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

OUT_DIR = "."
master = pd.read_csv("Master_Harmonized_Data_with_HRD_Purity.csv")

stage_map = {"Stage I": 1, "Stage II": 2, "Stage III": 3, "Stage IV": 4}
master["Stage_Num"] = master["Stage"].map(stage_map)

reg = master.dropna(
    subset=["log2_IQGAP3", "TP53_Mut", "log2_MKI67", "purity", "HRD_Score", "Clinical_Subtype", "Stage_Num", "Age"]
).copy()
print(f"Samples with complete covariates: N = {len(reg)}")

f_gii = "GII ~ log2_IQGAP3 + TP53_Mut + log2_MKI67 + purity + HRD_Score + C(Clinical_Subtype, Treatment('HR+/HER2- (Luminal)')) + Stage_Num + Age"
f_cnv = "CNV_Burden ~ log2_IQGAP3 + TP53_Mut + log2_MKI67 + purity + HRD_Score + C(Clinical_Subtype, Treatment('HR+/HER2- (Luminal)')) + Stage_Num + Age"
f_tmb = "log2_TMB ~ log2_IQGAP3 + TP53_Mut + log2_MKI67 + purity + HRD_Score + C(Clinical_Subtype, Treatment('HR+/HER2- (Luminal)')) + Stage_Num + Age"

m_gii = smf.ols(f_gii, data=reg).fit()
m_cnv = smf.ols(f_cnv, data=reg).fit()
m_tmb = smf.ols(f_tmb, data=reg).fit()

sns.set_theme(style="ticks", font_scale=1.05)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#111111",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "text.color": "#111111",
    "grid.color": "#eaeaea",
    "grid.linewidth": 0.6,
    "font.family": "DejaVu Sans",
    "savefig.dpi": 300,
})

HIGH_COL = sns.color_palette("rocket", 8)[1]

var_list = [
    ("Age", "Age at Diagnosis (per year)"),
    ("Stage_Num", "Pathologic Stage (I to IV)"),
    ("C(Clinical_Subtype, Treatment('HR+/HER2- (Luminal)'))[T.HER2+]", "Subtype: HER2+ (vs Luminal)"),
    ("C(Clinical_Subtype, Treatment('HR+/HER2- (Luminal)'))[T.TNBC (Basal-like)]", "Subtype: TNBC (vs Luminal)"),
    ("purity", "Tumor Purity (ABSOLUTE)"),
    ("HRD_Score", "HRD Score (TAI+LST+LOH)"),
    ("log2_MKI67", "MKI67 Proliferation (log2)"),
    ("TP53_Mut", "TP53 Mutation (Mut vs WT)"),
    ("log2_IQGAP3", "IQGAP3 Expression (log2)"),
]


def make_single_forest(m_fit, title, xlabel, out_name, xlim=None):
    rows = []
    for v_raw, v_clean in var_list:
        rows.append({
            "Variable": v_clean,
            "Beta": m_fit.params[v_raw],
            "CI_Lower": m_fit.conf_int().loc[v_raw, 0],
            "CI_Upper": m_fit.conf_int().loc[v_raw, 1],
            "p_val": m_fit.pvalues[v_raw],
        })
    df = pd.DataFrame(rows)
    y_pos = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    ax.axvline(0, color="#666666", linestyle="--", linewidth=1.1)

    for i, (_, r) in enumerate(df.iterrows()):
        is_iq = "IQGAP3" in r["Variable"]
        color = HIGH_COL if is_iq else "#2c3e50"
        ax.errorbar(
            r["Beta"], i,
            xerr=[[r["Beta"] - r["CI_Lower"]], [r["CI_Upper"] - r["Beta"]]],
            fmt="o", color=color, ecolor=color, elinewidth=2.2, capsize=4.5, markersize=8
        )
        p_txt = "p < 0.001" if r["p_val"] < 0.001 else f"p = {r['p_val']:.3f}"
        status = " (Independent)" if (is_iq and r["p_val"] < 0.05) else ""
        offset = (r["CI_Upper"] - r["CI_Lower"]) * 0.04 if (r["CI_Upper"] - r["CI_Lower"]) > 0 else 0.5
        ax.text(r["CI_Upper"] + offset, i, f" {p_txt}{status}", va="center", fontsize=9.5, fontweight="bold", color=color)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["Variable"], fontweight="bold", fontsize=10.5)
    if xlim:
        ax.set_xlim(xlim)
    ax.set_title(title, fontweight="bold", fontsize=12, pad=10)
    ax.set_xlabel(xlabel, fontweight="bold")
    ax.xaxis.grid(True, alpha=0.4)
    sns.despine(fig=fig)

    fig.savefig(os.path.join(OUT_DIR, f"{out_name}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT_DIR, f"{out_name}.pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_name}.png + .pdf")


make_single_forest(m_gii, "Multivariable Predictors of Genomic Instability Index (GII %)\nSingle Stage Predictor Model",
                   "Adjusted Coefficient (Beta ± 95% CI)", "Fig_S3A_ForestPlot_GII", xlim=(-24, 38))
make_single_forest(m_cnv, "Multivariable Predictors of CNV Burden\nSingle Stage Predictor Model",
                   "Adjusted Coefficient (Beta ± 95% CI)", "Fig_S3B_ForestPlot_CNV_Burden", xlim=(-35000, 55000))
make_single_forest(m_tmb, "Multivariable Predictors of Mutation Burden (log2 TMB+1)\nSingle Stage Predictor Model",
                   "Adjusted Coefficient (Beta ± 95% CI)", "Fig_S3C_ForestPlot_TMB", xlim=(-1.5, 1.8))

# Combined 3-panel Supplementary Figure 3
fig, axes = plt.subplots(1, 3, figsize=(22, 6.5), sharey=True)
models_info = [
    (m_gii, "GII (%)", "Beta ± 95% CI", (-24, 38)),
    (m_cnv, "CNV Burden", "Beta ± 95% CI", (-35000, 55000)),
    (m_tmb, "log2(TMB + 1)", "Beta ± 95% CI", (-1.5, 1.8)),
]

for ax, (m_fit, title, xl, xlim) in zip(axes, models_info):
    rows = []
    for v_raw, v_clean in var_list:
        rows.append({
            "Variable": v_clean,
            "Beta": m_fit.params[v_raw],
            "CI_Lower": m_fit.conf_int().loc[v_raw, 0],
            "CI_Upper": m_fit.conf_int().loc[v_raw, 1],
            "p_val": m_fit.pvalues[v_raw],
        })
    df = pd.DataFrame(rows)
    y_pos = np.arange(len(df))
    ax.axvline(0, color="#666666", linestyle="--", linewidth=1.1)

    for i, (_, r) in enumerate(df.iterrows()):
        is_iq = "IQGAP3" in r["Variable"]
        color = HIGH_COL if is_iq else "#2c3e50"
        ax.errorbar(
            r["Beta"], i,
            xerr=[[r["Beta"] - r["CI_Lower"]], [r["CI_Upper"] - r["Beta"]]],
            fmt="o", color=color, ecolor=color, elinewidth=2.2, capsize=4.5, markersize=8
        )
        p_txt = "p < 0.001" if r["p_val"] < 0.001 else f"p = {r['p_val']:.3f}"
        status = " *" if (is_iq and r["p_val"] < 0.05) else ""
        offset = (r["CI_Upper"] - r["CI_Lower"]) * 0.04 if (r["CI_Upper"] - r["CI_Lower"]) > 0 else 0.5
        ax.text(r["CI_Upper"] + offset, i, f" {p_txt}{status}", va="center", fontsize=9.0, fontweight="bold", color=color)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["Variable"], fontweight="bold", fontsize=10.5)
    ax.set_xlim(xlim)
    ax.set_title(f"Predictors of {title}", fontweight="bold", fontsize=12, pad=10)
    ax.set_xlabel(xl, fontweight="bold")
    ax.xaxis.grid(True, alpha=0.4)

sns.despine(fig=fig)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "Fig_S3_Multivariable_ForestPlot_AllOutcomes.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT_DIR, "Fig_S3_Multivariable_ForestPlot_AllOutcomes.pdf"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved: Fig_S3_Multivariable_ForestPlot_AllOutcomes.png + .pdf")

all_results = []
for target_name, m_fit in [("GII (%)", m_gii), ("CNV Burden", m_cnv), ("log2(TMB+1)", m_tmb)]:
    for v_raw, v_clean in var_list:
        all_results.append({
            "Outcome": target_name,
            "Predictor": v_clean,
            "Beta": m_fit.params[v_raw],
            "SE": m_fit.bse[v_raw],
            "95% CI Lower": m_fit.conf_int().loc[v_raw, 0],
            "95% CI Upper": m_fit.conf_int().loc[v_raw, 1],
            "t-statistic": m_fit.tvalues[v_raw],
            "p-value": m_fit.pvalues[v_raw],
            "R2": m_fit.rsquared,
            "Significant": m_fit.pvalues[v_raw] < 0.05,
        })

summary_csv = os.path.join(OUT_DIR, "Supplementary_Table_Multivariable_Regression.csv")
pd.DataFrame(all_results).to_csv(summary_csv, index=False)
print(f"Saved: {summary_csv}")
