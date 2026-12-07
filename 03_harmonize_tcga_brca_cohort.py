import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


def resolve_input(*candidates):
    for rel in candidates:
        for path in (rel, os.path.join("..", rel)):
            if os.path.exists(path):
                return path
    raise FileNotFoundError(f"Could not find any of: {candidates}")


TPM_FILE = resolve_input("TCGA-BRCA.star_tpm.tsv")
MUT_FILE = resolve_input("TCGA-BRCA.somaticmutation_wxs.tsv")
CNV_FILE = resolve_input("TCGA-BRCA.gene-level_ascat2.tsv")
CLIN_FILE = resolve_input("data_clinical_patient.txt", os.path.join("brca_tcga", "brca_tcga", "data_clinical_patient.txt"))
DDR_FILE = resolve_input("DDRscores.txt")
EST_FILE = resolve_input("ESTIMATE_2.txt")
PAM_FILE = resolve_input("TCGA_BRCA_PAM50_subtypes.csv")

print("[1/5] Extracting primary tumor expression (IQGAP3, MKI67, PCNA, TOP2A) ...")
tpm_cols = pd.read_csv(TPM_FILE, sep="\t", nrows=1)
tumor_cols = [c for c in tpm_cols.columns if "-01" in c]

gene_dict = {
    "ENSG00000183856": "IQGAP3",
    "ENSG00000148773": "MKI67",
    "ENSG00000132646": "PCNA",
    "ENSG00000131747": "TOP2A",
}

expr_records = {}
with open(TPM_FILE, "r") as f:
    header = f.readline().rstrip("\r\n").split("\t")
    header_indices = {col: i for i, col in enumerate(header)}
    tumor_indices = [header_indices[c] for c in tumor_cols]
    for line in f:
        parts = line.rstrip("\r\n").split("\t")
        gid = parts[0]
        for ens_prefix, gene_symbol in gene_dict.items():
            if gid.startswith(ens_prefix):
                vals = [float(parts[idx]) if parts[idx] != "" else np.nan for idx in tumor_indices]
                expr_records[gene_symbol] = pd.Series(vals, index=tumor_cols)

expr_df = pd.DataFrame(expr_records)
expr_df["log2_IQGAP3"] = np.log2(expr_df["IQGAP3"] + 1)
expr_df["log2_MKI67"] = np.log2(expr_df["MKI67"] + 1)
expr_df["log2_PCNA"] = np.log2(expr_df["PCNA"] + 1)
expr_df["log2_TOP2A"] = np.log2(expr_df["TOP2A"] + 1)

z_mki = (expr_df["log2_MKI67"] - expr_df["log2_MKI67"].mean()) / expr_df["log2_MKI67"].std()
z_pcna = (expr_df["log2_PCNA"] - expr_df["log2_PCNA"].mean()) / expr_df["log2_PCNA"].std()
z_top = (expr_df["log2_TOP2A"] - expr_df["log2_TOP2A"].mean()) / expr_df["log2_TOP2A"].std()
expr_df["Proliferation_Index"] = (z_mki + z_pcna + z_top) / 3.0

p20 = np.percentile(expr_df["IQGAP3"].dropna(), 20)
p80 = np.percentile(expr_df["IQGAP3"].dropna(), 80)
expr_df["IQGAP3_Group"] = np.nan
expr_df.loc[expr_df["IQGAP3"] >= p80, "IQGAP3_Group"] = "High"
expr_df.loc[expr_df["IQGAP3"] <= p20, "IQGAP3_Group"] = "Low"

print("[2/5] Computing TMB and TP53 / BRCA1/2 mutation status ...")
mut = pd.read_csv(MUT_FILE, sep="\t")
tmb_series = mut.groupby("sample").size().rename("TMB")
tp53_mut_samples = set(mut[mut["gene"] == "TP53"]["sample"].unique())
brca_mut_samples = set(mut[mut["gene"].isin(["BRCA1", "BRCA2"])]["sample"].unique())
mut_all_samples = set(mut["sample"].unique())

print("[3/5] Computing CNV burden and GII (%) ...")
cnv = pd.read_csv(CNV_FILE, sep="\t", index_col=0)
cnv_num = cnv.apply(pd.to_numeric, errors="coerce")
cnv_burden = (cnv_num - 2).abs().sum(axis=0).rename("CNV_Burden")
total_loci = cnv_num.notna().sum(axis=0)
altered_loci = (cnv_num != 2).sum(axis=0)
gii_series = ((altered_loci / total_loci.replace(0, np.nan)) * 100).rename("GII")

print("[4/5] Parsing clinical annotations ...")
clin = pd.read_csv(CLIN_FILE, sep="\t", skiprows=4)
clin = clin.drop_duplicates(subset=["PATIENT_ID"]).set_index("PATIENT_ID")


def clean_stage(s):
    if pd.isna(s) or s in ["[Not Available]", "Stage X"]:
        return np.nan
    s = str(s).strip()
    if s.startswith("Stage IV"):
        return "Stage IV"
    if s.startswith("Stage III"):
        return "Stage III"
    if s.startswith("Stage II"):
        return "Stage II"
    if s.startswith("Stage I"):
        return "Stage I"
    return np.nan


def classify_subtype(row):
    er = str(row.get("ER_STATUS_BY_IHC", "")).strip().lower()
    pr = str(row.get("PR_STATUS_BY_IHC", "")).strip().lower()
    her2 = str(row.get("IHC_HER2", "")).strip().lower()
    her2_fish = str(row.get("HER2_FISH_STATUS", "")).strip().lower()
    is_her2_pos = (her2 == "positive") or (her2_fish == "positive")
    is_her2_neg = (her2 == "negative") and (her2_fish != "positive")
    is_hr_pos = (er == "positive") or (pr == "positive")
    is_hr_neg = (er == "negative") and (pr == "negative")
    if is_hr_neg and is_her2_neg:
        return "TNBC (Basal-like)"
    if is_her2_pos:
        return "HER2+"
    if is_hr_pos and is_her2_neg:
        return "HR+/HER2- (Luminal)"
    return np.nan


clin["Stage_Group"] = clin["AJCC_PATHOLOGIC_TUMOR_STAGE"].apply(clean_stage)
clin["Clinical_Subtype"] = clin.apply(classify_subtype, axis=1)

master = expr_df.copy()
master["PATIENT_ID"] = [s[:12] for s in master.index]
master["TMB"] = master.index.map(tmb_series)
sample_has_wxs = master.index.isin(mut_all_samples)
master.loc[sample_has_wxs & master["TMB"].isna(), "TMB"] = 0
master["log2_TMB"] = np.log2(master["TMB"] + 1)

master["TP53_Mut"] = master.index.map(lambda s: 1 if s in tp53_mut_samples else (0 if s in mut_all_samples else np.nan))
master["BRCA_Mut"] = master.index.map(lambda s: 1 if s in brca_mut_samples else (0 if s in mut_all_samples else np.nan))
master["CNV_Burden"] = master.index.map(cnv_burden)
master["GII"] = master.index.map(gii_series)

master["Age"] = master["PATIENT_ID"].map(pd.to_numeric(clin["AGE"], errors="coerce"))
master["Stage"] = master["PATIENT_ID"].map(clin["Stage_Group"])
master["Clinical_Subtype"] = master["PATIENT_ID"].map(clin["Clinical_Subtype"])
master["ER_Status"] = master["PATIENT_ID"].map(clin["ER_STATUS_BY_IHC"].replace({"[Not Available]": np.nan, "Indeterminate": np.nan}))
master["PR_Status"] = master["PATIENT_ID"].map(clin["PR_STATUS_BY_IHC"].replace({"[Not Available]": np.nan, "Indeterminate": np.nan}))
master["HER2_Status"] = master["PATIENT_ID"].map(clin["IHC_HER2"].replace({"[Not Available]": np.nan, "Indeterminate": np.nan, "Equivocal": np.nan}))

print("[5/5] Merging HRD, ABSOLUTE purity, ESTIMATE, and PAM50 ...")
master["sample_15"] = master.index.str[:15]
master["patient_12"] = master.index.str[:12]

pam = pd.read_csv(PAM_FILE).dropna(subset=["PAM50Call_RNAseq"])
pam_15 = dict(zip(pam["sampleID"].str[:15], pam["PAM50Call_RNAseq"]))
pam_12 = dict(zip(pam["sampleID"].str[:12], pam["PAM50Call_RNAseq"]))
master["PAM50"] = master["sample_15"].map(pam_15).fillna(master["patient_12"].map(pam_12))

est = pd.read_csv(EST_FILE, sep="\t")
est["sample_15"] = est["ID"].str[:15]
est = est.drop_duplicates(subset=["sample_15"])
master = master.merge(est[["sample_15", "Stromal_score", "Immune_score", "ESTIMATE_score"]], on="sample_15", how="left")

ddr = pd.read_csv(DDR_FILE, sep="\t")
ddr_brca = ddr[ddr["acronym"] == "BRCA"].copy()
ddr_brca["patient_12"] = ddr_brca["patient_id"].str[:12]
ddr_brca = ddr_brca.drop_duplicates(subset=["patient_12"])
master = master.merge(ddr_brca[["patient_12", "purity", "ploidy", "HRD_TAI", "HRD_LST", "HRD_LOH", "HRD_Score"]], on="patient_12", how="left")

master = master.drop_duplicates(subset=["sample_15"]).reset_index(drop=True)
master["ESTIMATE_Purity"] = np.cos(0.6049872018 + 0.0001469884 * master["ESTIMATE_score"])

out_path = "Master_Harmonized_Data_with_HRD_Purity.csv"
master.to_csv(out_path, index=False)
print(f"Saved: {out_path} ({len(master)} samples)")
