import os
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score
from retrive_mutation_consequence_class import get_mutation_consequences
from utils import get_fasta, delong_roc_test, plot_calibration, plot_roc_curves
from esm2_umap import compute_esm2_all, umap_embeddings, evaluate
from ml import baselineComparison
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score
)
import warnings
from itertools import combinations
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

cwd = os.getcwd()
sep = os.sep

# ─── Disease → Proteins registry ────────────────────────────────────────────
DISEASE_PROTEINS = {
    "amyloidosis": [
        "P02768",# "alpha-1-antitrypsin",
        "P02766",# "transthyretin",
        "P02671",# "fibrinogen alpha chain",
        "P02647",# "apolipoprotein a1",
        #"P61626",# "lysozyme",
        #"P61769", #"beta 2 microglobulin",
        #"P01034", #"cystatin C",
    ],
    "monogenic_diabetes": [
        "P35557",# "glucokinase",P35557
        "P20823",# "HNF1A",
        "P41235",# "HNF4A",
    ],
    "cystic_fibrosis": [
        "P13569",# "cystic fibrosis transmembrane conductance regulator",
    ],
}

mapping = {
    "benign": 0,
    "pathogenic": 1,
    "Benign": 0,
    "Pathogenic": 1,
}

def get_proteins_for_disease(target_disease: str) -> list:
    """Return the list of UniProt IDs for the given target disease."""
    target_disease = target_disease.lower().strip()
    if target_disease not in DISEASE_PROTEINS:
        raise ValueError(
            f"Unknown disease '{target_disease}'. "
            f"Available diseases: {list(DISEASE_PROTEINS.keys())}"
        )
    return list(DISEASE_PROTEINS[target_disease])

# ─── Configuration ───────────────────────────────────────────────────────────
target_disease = "amyloidosis"   # <-- change this to switch disease context
proteins       = get_proteins_for_disease(target_disease)

only_our       = True
repeat         = False
compare_dist   = False
k              = 3  
seeds          = [42, 2, 512, 32, 543, 54, 12, 64, 321, 847] if repeat else [42]
do_all         = False
use_likely     = False
distance_metric = "correlation"  # default distance metric for UMAP; can be overridden by compare_dist flag

if repeat:
    only_our   = True
if compare_dist:
    only_our   = True

save_str         = "repeat" if repeat else ("our_methods" if only_our else "other_methods")
distance_methods = ["euclidean", "manhattan", "correlation", "hamming"]
methods          = ["revel", "cadd", "alphamissense", "vesm"]
dist_list        = distance_methods if compare_dist else ["euclidean"]

if do_all:
    methods = ["esm2+umap", "esm2+ml", "esm2+umap+ml", "revel", "cadd", "alphamissense", "vesm"] 
else:
    if only_our:
        methods = ["esm2+umap", "esm2+ml", "esm2+umap+ml"]
    else:
        methods = ["revel", "cadd", "alphamissense", "vesm"]
        
if repeat:
    methods = ["esm2+umap", "esm2+umap+ml"]

uniprot_consequence_dir = cwd + sep + "uniprot_consequence" + sep
fasta_dir               = cwd + sep + "fasta" + sep
esm2_embeddings_dir     = cwd + sep + "esm2_embeddings" + sep

rocaucs = {method: {protein: {} for protein in proteins} for method in methods}

for d in [uniprot_consequence_dir, fasta_dir, esm2_embeddings_dir]:
    os.makedirs(d, exist_ok=True)

# ─── Helpers ─────────────────────────────────────────────────────────────────
def threshold_value(value, threshold=0.5):
    """Return 1 if value <= threshold, else 0."""
    return 1 if value <= threshold else 0


def compute_metrics(trues, predictions):
    if isinstance(predictions, list):
        predictions = np.array(predictions)
    labels = np.argmax(predictions, axis=1) if predictions.ndim > 1 else predictions
    probs  = np.stack([1 - predictions, predictions], axis=1) if predictions.ndim == 1 else predictions
    return {
        "accuracy":  round(accuracy_score(trues, labels) * 100, 2),
        "precision": round(precision_score(trues, labels, average="macro", zero_division=0) * 100, 2),
        "recall":    round(recall_score(trues, labels, average="macro", zero_division=0) * 100, 2),
        "f1":        round(f1_score(trues, labels, average="macro", zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(trues, probs[:, 1]), 4),
        "pr_auc":    round(average_precision_score(trues, probs[:, 1]), 4),
    }

def extract_common_labels(y_true_a: dict, y_true_b: dict):
    """
    Take two dicts {id: label}, keep only common ids with equal labels,
    and return two new dicts with the same keys and labels.
    """
    #print(y_true_a.keys())    
    #print(y_true_b.keys())
    set_a = set(y_true_a.index) if hasattr(y_true_a, "index") else set(y_true_a.keys())
    set_b = set(y_true_b.index) if hasattr(y_true_b, "index") else set(y_true_b.keys())
    common_ids = set_a & set_b
    common_ids = [i for i in common_ids if y_true_a[i] == y_true_b[i]]
    common_ids = sorted(common_ids)

    y_true_a_aligned = {i: y_true_a[i] for i in common_ids}
    y_true_b_aligned = {i: y_true_b[i] for i in common_ids}
    
    #print("Common keys after alignment:", common_ids)
    return y_true_a_aligned, y_true_b_aligned, common_ids

def set_seed(seed):
    np.random.seed(seed)

def remove_likely_variants(df):
    #print("Unique consequences before removing likely variants:", set(df["Clinical Significance"].unique()))
    df_copy = df.copy().reset_index()  # make mutation names a column for easier filtering
    df_copy.rename(columns={"index": "Variant"}, inplace=True)
    df_copy = df_copy[df_copy["Clinical Significance"].isin([0, 1])]
    return df_copy

# ─── Core run ────────────────────────────────────────────────────────────────
def single_run(proteins, seed, dist_metric="euclidean"):
    metrics = {}
    raw_scores = {}  # {method: {protein: {"y_true": ..., "y_score": ...}}}

    for protein in proteins:
        print(f"Processing protein: {protein}...")
        fasta_filename = f"{fasta_dir}{sep}{protein}.fasta"
        if not os.path.exists(fasta_filename):
            fasta_sequence = get_fasta(protein)
            if fasta_sequence:
                with open(fasta_filename, "w") as f:
                    f.write(fasta_sequence)
            else:
                print(f"Failed to fetch FASTA for {protein}. Skipping...")
                continue
        else:
            with open(fasta_filename, "r") as f:
                fasta_sequence = f.read()

        if fasta_sequence:
            fasta_sequence = fasta_sequence.split("\n", 1)[-1].replace("\n", "")
        else:
            continue
        sequence_length = len(fasta_sequence)
        
        uniprot_consequence_filename = f"{uniprot_consequence_dir}{protein}_uniprot_consequence.tsv"
        if not os.path.exists(uniprot_consequence_filename):
            df = get_mutation_consequences(uniprot_id=protein, fasta_sequence=fasta_sequence)
            df.to_csv(uniprot_consequence_filename, sep="\t", index=True)
        else:
            df = pd.read_csv(uniprot_consequence_filename, sep="\t", index_col=0)
        print(f"Total variants retrieved for {protein}: {len(df)}")
        df = df[df["Clinical Significance"].notna()]
        #remove mutations with non-standard amino acids (e.g. X, B, Z) in their name
        df = df[~df.index.str.contains(r"[^A-Z0-9]")]
        df = df[~df.index.str.contains("\\*")]
        #add "WT" mutation with "Benign" consequence to the list of mutations and consequences
        df = pd.concat([df, pd.DataFrame({"Clinical Significance": ["Benign"]}, index=["WT"])])
        #variant of uncertain significance is renamed to unknown for simplicity in handling VUS in metrics computation
        df["Clinical Significance"] = df["Clinical Significance"].replace("Variant of uncertain significance", "Unknown")
        print(f"Number of VUS: {len(df[df['Clinical Significance'].str.lower() == 'unknown'])}")
        df = df[df["Clinical Significance"].str.lower() != "unknown"]
        df = df[~df.index.str.match(r"^[^a-zA-Z]")]
        #drop "Drug response" and "Other" consequences
        df = df[~df["Clinical Significance"].isin(["Drug response", "Other"])]
        consequences = df["Clinical Significance"].to_dict()
        consequences_dict_original = {k: v for k, v in consequences.items()}
        print(f"Unique consequences before filtering: {set(consequences_dict_original.values())}")
        #df = df[df["Clinical Significance"].str.lower().isin(["benign", "pathogenic", "likely benign", "likely pathogenic"])]

        labels = list(consequences.values())
        print(f"Unique labels: {set(labels)}")
        n_benign_variants = len([l for l in labels if l == "Benign"])
        n_pathogenic_variants = len([l for l in labels if l == "Pathogenic"])
        n_likely_benign_variants = len([l for l in labels if l == "Likely benign"])
        n_likely_pathogenic_variants = len([l for l in labels if l == "Likely pathogenic"])
        n_variants = n_benign_variants + n_pathogenic_variants + n_likely_benign_variants + n_likely_pathogenic_variants
        print(f"Number of benign variants: {n_benign_variants}, Number of pathogenic variants: {n_pathogenic_variants}, Number of likely benign variants: {n_likely_benign_variants}, Number of likely pathogenic variants: {n_likely_pathogenic_variants}, Total variants: {n_variants}")  
        
        if n_benign_variants <= n_pathogenic_variants:
            principal_metric = "recall"
        else:
            principal_metric = "precision"
        
        #remove mutations outside of sequence length from df
        for mutation in df.index:
            if mutation == "WT":
                continue
            resi = int(''.join(filter(str.isdigit, mutation)))
            if resi >= sequence_length:
                print(f"Warning: Mutation {mutation} has residue number {resi} which exceeds the sequence length of {protein}. Removing this mutation from consequences.")
                df = df.drop(index=mutation)

        if use_likely:
            df["Clinical Significance"] = df["Clinical Significance"].str.lower().replace(
                {"benign": 0, "pathogenic": 1, "likely benign": 0, "likely pathogenic": 1, "unknown": 2}
            )
        else:
            df["Clinical Significance"] = df["Clinical Significance"].str.lower().replace(
                {"benign": 0, "pathogenic": 1, "likely benign": 2, "likely pathogenic": 3, "unknown": 4}
            )

        mutations    = df.index.tolist()
        consequences = df["Clinical Significance"].to_dict()
        consequences_dict = {k: str(v) for k, v in consequences.items()} 
        idxs = [i for i, m in enumerate(mutations) if m in consequences_dict and consequences_dict[m] in ["0", "1"]]
        test_size = 0.5
        idxs_train, idxs_test = train_test_split(idxs, test_size=test_size, random_state=seed, stratify=[consequences_dict[mutations[i]] for i in idxs])
        variants_train = [mutations[i] for i in idxs_train]
        variants_test = [mutations[i] for i in idxs_test]
        variants_other = [m for m in mutations if m not in variants_train and m not in variants_test]
        variants_dict = {"train": variants_train, "test": variants_test, "other": variants_other}
        #if WT is on test, remove it and add on train
        if "WT" in variants_test:
            variants_test.remove("WT")
            variants_train.append("WT")

        #print(f"Train variants for {protein}: {variants_train}")
        #print(f"Test variants for {protein}: {variants_test}")
        print("Computing embeddings for ESM2...")   
        embeddings_original = compute_esm2_all(protein_name=protein, mutations=mutations, consequences=consequences, sequence_length=sequence_length)
        for method in methods:
            print(f"\nEvaluating method: {method} for protein: {protein}...")
            df_copy = df.copy()
            metrics.setdefault(method, {}).setdefault(protein, {})
            raw_scores.setdefault(method, {})
            method_dir      = cwd + sep + method + sep
            os.makedirs(method_dir, exist_ok=True)
            method_filename = f"{method_dir}vesm_scores.csv"

            embeddings = embeddings_original.copy()  # start with original embeddings for each method, then modify as needed
            if method == "esm2+umap":
                _, df_umap = umap_embeddings(
                    embeddings, protein, consequences_dict_original, variants_dict=variants_dict, seed=seed, dist_metric=dist_metric, n_components=2
                )
                if df_umap.empty:  # ← guard
                    print(f"[esm2+umap] Skipping {protein}: UMAP returned empty result.")
                    metrics[method][protein] = {k: None for k in ["accuracy","precision","recall","f1","roc_auc","pr_auc"]}
                    continue
                #remove likely benign\pathogenic and VUS for computing metrics
                #df_copy = remove_likely_variants(df_copy)
                df_umap = df_umap[df_umap["Consequence"].notna()]
                wt_row = df_umap[df_umap["Variant"] == "WT"] 
                df_umap_test = df_umap[df_umap["Split"] == "test"]
                df_copy_test = df_copy.loc[df_umap_test["Variant"]]  # align on mutation name (index)
                #add WT to df_umap_test and df_copy_test if it's not already there
                if "WT" not in df_umap_test["Variant"].values:
                    #print(f"Warning: 'WT' variant is missing in UMAP test set for {protein}. Adding it back for evaluation.")
                    df_umap_test = pd.concat([df_umap_test, wt_row])
                if "WT" not in df_copy_test.index:
                    df_copy_test = pd.concat([df_copy_test, df_copy[df_copy.index == "WT"]])  

                missing_in_umap = set(df_copy_test.index) - set(df_umap_test["Variant"])
                if missing_in_umap:
                    print(f"Warning: The following test variants for {protein} are missing in UMAP results and will be skipped in evaluation: {missing_in_umap}")
                
                df_pred, _ = evaluate(protein, df_umap_test, df_copy_test, metric_name=principal_metric)
                # align on mutation name — drop "WT" and any variant not in df
                df_pred = df_pred.set_index("Mutation")
                df_pred_aligned = df_pred[df_pred.index.isin(df_copy_test.index)]
                df_aligned      = df_copy_test.loc[df_copy_test.index.isin(df_pred_aligned.index)]
                # reindex both to the same order
                common_idx      = df_aligned.index.intersection(df_pred_aligned.index)
                df_pred_aligned = df_pred_aligned.loc[common_idx]
                df_aligned      = df_aligned.loc[common_idx]
                y_true  = df_aligned["Clinical Significance"]
                y_pred  = df_pred_aligned["Pred_class"]
                y_score = df_pred_aligned["Pred_proba"]
                y_score_dict = {common_idx[i]: y_score.iloc[i] for i in range(len(common_idx))}
                y_pred_dict = {common_idx[i]: y_pred.iloc[i] for i in range(len(common_idx))}
                metrics[method][protein]    = compute_metrics(y_true.tolist(), y_pred.values)
                raw_scores[method][protein] = {"y_true": y_true, "y_pred": y_pred_dict, "y_score": y_score_dict}

            elif method == "esm2+umap+ml":
                embeddings_dict, df_umap = umap_embeddings(
                    embeddings, protein, consequences_dict_original, variants_dict=variants_dict, n_components=10,
                    dist_metric=dist_metric, seed=seed
                )
                #remove likely benign\pathogenic and VUS for computing metrics
                df_copy = remove_likely_variants(df_copy)
                df_copy = df_copy.set_index("Variant")
                df_umap = df_umap.set_index("Variant")
                X_train = np.array([embeddings_dict["train"]]).squeeze(0)  # shape (n_train, n_features)
                X_test  = np.array([embeddings_dict["test"]]).squeeze(0)   # shape (n_test, n_features)
                df_umap = df_umap.dropna(subset=["Consequence"])
                df_umap_train = df_umap[df_umap["Split"] == "train"]
                df_umap_test = df_umap[df_umap["Split"] == "test"]
                y_train = df_umap_train["Consequence"].map(mapping)
                y_train_values = np.array(y_train.values.astype(int))
                y_test = df_umap_test["Consequence"].map(mapping)
                y_test_values = np.array(y_test.values.astype(int))
                _, model = baselineComparison(X_train, y_train_values, scoring=principal_metric, cv_split=k, class_weight=True)
                y_score = model.predict_proba(X_test)[:, 1]
                y_pred = model.predict(X_test)
                variants_test = df_umap_test.index.tolist()
                y_pred_dict = {variants_test[i]: y_pred[i] for i in range(len(variants_test))}
                y_score_dict = {variants_test[i]: y_score[i] for i in range(len(variants_test))}
                metrics[method][protein] = compute_metrics(y_test_values.tolist(), y_pred.tolist())
                raw_scores[method][protein] = {"y_true": y_test, "y_pred": y_pred_dict, "y_score": y_score_dict}

            elif method == "esm2+ml":
                #remove likely benign\pathogenic and VUS for computing metrics
                df_copy = remove_likely_variants(df_copy)
                df_copy = df_copy.set_index("Variant")
                X_train = np.array([embeddings[variant]["embeddings"] for variant in variants_train])
                X_test = np.array([embeddings[variant]["embeddings"] for variant in variants_test])
                y_train = df_copy.loc[variants_train, "Clinical Significance"]
                y_test = df_copy.loc[variants_test, "Clinical Significance"]
                y_train_values = y_train.values.astype(int)
                y_test_values = y_test.values.astype(int)
                _, model = baselineComparison(X_train, y_train_values, scoring=principal_metric, cv_split=k, class_weight=True)
                y_score = model.predict_proba(X_test)[:, 1]
                y_pred = model.predict(X_test)
                y_pred_dict = {variants_test[i]: y_pred[i] for i in range(len(variants_test))}
                y_score_dict = {variants_test[i]: y_score[i] for i in range(len(variants_test))}
                metrics[method][protein] = compute_metrics(y_test_values.tolist(), y_pred.tolist())
                raw_scores[method][protein] = {"y_true": y_test, "y_pred": y_pred_dict, "y_score": y_score_dict}

            elif method == "vesm":
                df_vesm = pd.read_csv(method_filename)
                df_vesm = df_vesm[df_vesm["uniprot_id"] == protein]
                if df_vesm.empty:
                    print(f"No VESM scores found for {protein}. Skipping...")
                    metrics[method][protein] = {k: None for k in ["accuracy","precision","recall","f1","roc_auc","pr_auc"]}
                    continue
                df_vesm["score"] = pd.to_numeric(df_vesm["score"], errors="coerce")
                df_vesm = df_vesm.dropna(subset=["score"])
                df_copy = remove_likely_variants(df_copy)  # ensure we're only working with valid labels
                df_vesm_test = df_vesm.set_index("variant")  # align on mutation name (index)
                df_copy_test = df_copy.set_index("Variant")  # align on mutation name (index)
                # ── Align on intersection only ──────────────────────────────────────────
                common = df_vesm_test.index.intersection(df_copy_test.index)
                n_missing = len(df_copy_test) - len(common)
                if n_missing > 0:
                    print(f"[WARN] {protein}: {n_missing}/{len(df_copy_test)} test variants "
                        f"have no VESM score — evaluating on {len(common)} variants only.")
                if len(common) == 0:
                    print(f"[WARN] No overlap between VESM scores and test variants for {protein}. Skipping...")
                    metrics[method][protein] = {k: None for k in ["accuracy","precision","recall","f1","roc_auc","pr_auc"]}
                    continue
                df_vesm_test = df_vesm_test.loc[common]   # (n_common, ...)
                df_copy_test = df_copy_test.loc[common]   # keep labels in sync ← critical
                if df_vesm_test.empty or df_copy_test.empty:
                    print(f"No valid rows found in VESM file for {protein}. Skipping...")
                    metrics[method][protein] = {k: None for k in ["accuracy","precision","recall","f1","roc_auc","pr_auc"]}
                    continue
                if df_vesm_test.shape[0] < 2:
                    print(f"Not enough variants with VESM scores for {protein} to compute metrics. Skipping...")
                    metrics[method][protein] = {k: None for k in ["accuracy","precision","recall","f1","roc_auc","pr_auc"]}
                    continue
                y_true = df_copy_test["Clinical Significance"]
                y_test_values = y_true.values.astype(int)
                y_score = df_vesm_test["score"]
                y_score_values = y_score.values.astype(float)
                #print(y_score, y_true)
                diff = y_score_values.max() - y_score_values.min()
                step = diff / 100
                thresholds = np.arange(y_score_values.min(), y_score_values.max(), step)
                best_score, best_threshold, best_preds = 0.0, 0.0, None
                for th in thresholds:
                    preds = y_score.apply(threshold_value, threshold=th).astype(int).tolist()
                    if principal_metric == "precision":
                        score = precision_score(y_test_values.tolist(), preds)
                    else:
                        score = recall_score(y_test_values.tolist(), preds)
                    if score > best_score or best_preds is None:
                        best_score, best_threshold, best_preds = score, th, preds
                print(f"Best threshold for {protein} using {method}: {best_threshold:.4f} | {principal_metric}: {best_score:.4f}")
                metrics[method][protein] = compute_metrics(y_test_values.tolist(), best_preds)
                raw_scores[method][protein] = {"y_true": y_true, "y_pred": best_preds, "y_score": y_score}

            elif method in ("revel", "cadd", "esm1b", "alphamissense"):
                col_map = {"revel": "REVEL", "cadd": "CADD", "esm1b": "ESM1b", "alphamissense": "AlphaMissense"}
                col     = col_map[method]
                scores  = pd.read_csv("vcf/scores.csv")
                scores     = scores[scores["Gene"] == protein]
                scores.drop_duplicates("Protein_Change", inplace=True) 
                scores.dropna(subset=[col], inplace=True)
                scores.set_index("Protein_Change", inplace=True)

                df_copy = remove_likely_variants(df_copy)
                df_copy.set_index("Variant", inplace=True)
                df_copy_test = df_copy.copy()
                
                common_idx = df_copy_test.index.intersection(scores.index)
                y_true     = df_copy_test.loc[common_idx, "Clinical Significance"].astype(int)
                col_vals   = scores.loc[common_idx, col]
                if col_vals.empty:
                    print(f"No valid {col} scores found for {protein}. Skipping...")
                    metrics[method][protein] = {k: None for k in ["accuracy","precision","recall","f1","roc_auc","pr_auc"]}
                    continue
                missing_idx = set(df_copy_test.index) - set(scores.index)
                if missing_idx:
                    #print(f"Warning: The following test variants for {protein} are missing {col} scores and will be skipped in evaluation: {missing_idx}")
                    col_vals = col_vals[~col_vals.index.isin(missing_idx)]

                diff = col_vals.max() - col_vals.min()
                step = diff / 100
                if diff == 0:
                    print(f"Warning: {col} scores for {protein} have zero variance. Skipping threshold search.")
                    best_threshold = col_vals.iloc[0]
                    best_preds = (col_vals <= best_threshold).astype(int).tolist()
                    if principal_metric == "precision":
                        best_score = precision_score(y_true.tolist(), best_preds)
                    else:
                        best_score = recall_score(y_true.tolist(), best_preds)

                else:
                    thresholds = np.arange(col_vals.min(), col_vals.max(), step)
                    best_score, best_threshold, best_preds = 0.0, 0.0, None
                    col_df = col_vals.to_frame(name=col)
                    for th in thresholds:
                        col_df["class"] = (col_df[col] <= th).astype(int)  # enforce int
                        preds = col_df["class"].values.astype(int)
                        if principal_metric == "precision":
                            score = precision_score(y_true.to_list(), preds)
                        else:
                            score = recall_score(y_true.to_list(), preds)
                        if score > best_score or best_preds is None:
                            best_score, best_threshold, best_preds = score, th, preds
                print(f"Best threshold for {protein} using {method}: {best_threshold:.4f} | {principal_metric}: {best_score:.4f}")
                metrics[method][protein] = compute_metrics(y_true, best_preds)
                raw_scores[method][protein] = {"y_true": y_true, "y_pred": best_preds, "y_score": col_vals}

            else:
                print(f"Method {method} is not recognized. Skipping...")

    # ── Aggregate mean metrics ────────────────────────────────────────────────
    all_metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    mean_metrics = {}
    for method, results in metrics.items():
        mean_metrics[method] = {}
        for mn in all_metric_names:
            vals = [float(v) if v is not None else np.nan
                    for pm in results.values() if pm for v in [pm.get(mn)]]
            mean_metrics[method][f"mean_{mn}"] = np.nanmean(vals) if vals else np.nan
            mean_metrics[method][f"std_{mn}"]  = np.nanstd(vals, ddof=1) if len(vals) > 1 else np.nan

    # ── DeLong's test — method-level (aggregated across all proteins) ─────────
    delong_records = []
    #y_scores_dict = {}  
    #y_trues_dict = {}

    for method_a, method_b in combinations(methods, 2):
        print(f"\nComparing {method_a} vs {method_b} using DeLong's test...")

        y_true_all   = []
        y_score_a_all = []
        y_score_b_all = []

        for protein in proteins:
            entry_a = raw_scores.get(method_a, {}).get(protein)
            entry_b = raw_scores.get(method_b, {}).get(protein)
            if entry_a is None or entry_b is None:
                continue

            # Convert stored dicts into Series, indexed by variant (string)
            y_true_a = pd.Series(entry_a["y_true"]).sort_index()    # variant → label
            y_score_a = pd.Series(entry_a["y_score"]).sort_index()  # variant → score
            y_true_b = pd.Series(entry_b["y_true"]).sort_index()
            y_score_b = pd.Series(entry_b["y_score"]).sort_index()

            # Intersect indices (variants)
            set_a = set(y_true_a.index)
            set_b = set(y_true_b.index)
            common_ids = sorted(set_a & set_b)

            if len(common_ids) == 0:
                print(f"[DeLong] Skipping {protein} for {method_a} vs {method_b}: no common labels after alignment.")
                continue

            # Use .loc[common_ids] + .values throughout
            y_true = y_true_a.loc[common_ids].values
            y_score_a = y_score_a.loc[common_ids].values
            y_score_b = y_score_b.loc[common_ids].values

            if len(y_true) == 0:
                print(f"[DeLong] Skipping {protein} for {method_a} vs {method_b}: empty after alignment.")
                continue

            y_true_all.append(y_true)
            y_score_a_all.append(y_score_a)
            y_score_b_all.append(y_score_b)
        
            """
            if method_a not in y_scores_dict:
                y_scores_dict[method_a] = y_score_a_all
            if method_b not in y_scores_dict:
                y_scores_dict[method_b] = y_score_b_all

            if method_a not in y_trues_dict:
                y_trues_dict[method_a] = y_true_all
            if method_b not in y_trues_dict:
                y_trues_dict[method_b] = y_true_all
            """

        if not y_true_all:
            print(f"[DeLong] No valid proteins for {method_a} vs {method_b}. Skipping.")
            continue

        if len(y_score_a_all) != len(y_score_b_all):
            print(f"[DeLong] Skipping {protein} for {method_a} vs {method_b}: score length mismatch.")
            continue

        # ROC Curves
        #plot_roc_curves(y_scores_dict, y_trues_dict, disease_name=target_disease)

        y_true_cat = np.concatenate(y_true_all)
        # Convert A = list of dicts into a flat array of scores
        y_score_a_cat = np.array([score for d in y_score_a_all for score in d], dtype=np.float64)
        y_score_b_cat = np.array([score for d in y_score_b_all for score in d], dtype=np.float64)


        try:
            print(f"Running DeLong's test for {method_a} vs {method_b}...")
            print("True:", y_true_cat)
            #print(f"Scores {method_a}:", y_score_a_cat)
            #print(f"Scores {method_b}:", y_score_b_cat)
            print(f"Total samples: {len(y_true_cat)}, AUC {method_a}: {roc_auc_score(y_true_cat, y_score_a_cat):.4f}, AUC {method_b}: {roc_auc_score(y_true_cat, y_score_b_cat):.4f}")
            auc_a, auc_b, z, p = delong_roc_test(y_true_cat, y_score_a_cat, y_score_b_cat)
            delong_records.append({
                "method_a":             method_a,
                "method_b":             method_b,
                "n_proteins":           len(y_true_all),
                "n_samples":            len(y_true_cat),
                "auc_a":                round(auc_a, 4),
                "auc_b":                round(auc_b, 4),
                "z_score":              round(z, 4),
                "p_value":              round(p, 6),
                "significant (α=0.05)": p < 0.05,
            })
        except Exception as e:
            print(f"[DeLong] Error for {method_a} vs {method_b}: {e}")

    delong_df = pd.DataFrame(delong_records)
    if not delong_df.empty:
        delong_df.to_csv(f"{cwd}{sep}delong_{target_disease}_results.csv", index=False)
        print("\n── DeLong's test results (method-level) ──")
        print(delong_df.to_string(index=False))

    # ── Save results ──────────────────────────────────────────────────────────
    detailed = [
        {"method": m, "protein": p, **res}
        for m, prot_dict in metrics.items()
        for p, res in prot_dict.items()
        if res
    ]
    if not only_our:
        pd.DataFrame.from_dict(mean_metrics, orient="index").to_csv(
            f"{cwd}{sep}{method}{sep}{target_disease}_metrics_summary.csv", index=True
        )
    for method in metrics:
        method_detail = [d for d in detailed if d["method"] == method]
        pd.DataFrame(method_detail).to_csv(
            f"{cwd}{sep}{method}{sep}metrics_{method}_{target_disease}_detailed.csv", index=False
        )

    # ── Calibration curves & ECE ─────────────────────────────────────────────
    print("\n── Generating calibration curves and computing ECE ──")
    calib_results = []
    calib_dir = os.path.join(cwd, "calibration")

    for method, per_protein in raw_scores.items():

        print(f"\nProcessing calibration for method: {method}...")
        y_true_all = []
        y_score_all = []

        for protein, rec in per_protein.items():
            if rec is None:
                continue
            y_true = rec.get("y_true")   # Series indexed by variant
            y_score = rec.get("y_score")   # Series indexed by variant

            if y_true is None or y_score is None:
                continue

            # Intersect indices (alignment)
            common_idx = y_true.index.intersection(y_score.keys() if isinstance(y_score, dict) else y_score.index)
            if len(common_idx) == 0:
                continue
                
            y_true_arr = y_true.loc[common_idx].values.astype(int)
            if isinstance(y_score, dict):
                y_score_arr = np.array([y_score[i] for i in common_idx], dtype=np.float64)
            else:
                y_score_arr = y_score.loc[common_idx].values.astype(float)  # now numeric array

            if np.min(y_score_arr) < 0 or np.max(y_score_arr) > 1:
                print("Warning: we are normalizing scores to [0, 1] for calibration curve plotting, but original range was [{:.4f}, {:.4f}]".format(np.min(y_score_arr), np.max(y_score_arr)))
                y_score_arr = (y_score_arr - np.min(y_score_arr)) / (np.max(y_score_arr) - np.min(y_score_arr) + 1e-8)

            y_true_all.append(y_true_arr)
            y_score_all.append(y_score_arr)

        if not y_true_all:
            continue

        y_true_cat = np.concatenate(y_true_all)
        y_score_cat = np.concatenate(y_score_all)

        ece, curve = plot_calibration(y_true_cat, y_score_cat, method_name=method, 
                                disease_name=target_disease, out_dir=calib_dir, n_bins=10, plot=True)
        calib_results.append({"method": method, "ECE": ece, "curve": curve})

    #calibration curves of all methods in one plot

    # Comparison plot on NEW fresh figure (safe after plt.close('all'))
    plt.figure(figsize=(6, 5))  # Or your aggregate fig
    #order by ECE for better legend readability
    calib_results = sorted(calib_results, key=lambda x: x["ECE"])
    for i, res in enumerate(calib_results):
        lw = 1 if i <= 2 else 0.5
        linestyle = "-" if i <= 2 else "--"
        method = res["method"]
        ece = res["ECE"]
        curve = res["curve"]
        plt.plot(curve[0], curve[1], marker="o", label=f"{method} (ECE={ece:.4f})", linewidth=lw, linestyle=linestyle)  # Correct order!
    # Add other methods, diagonal, labels, etc.
    plt.xlabel("Predicted probability", fontdict={"size": 12, "weight": "bold"})
    plt.ylabel("Empirical probability", fontdict={"size": 12, "weight": "bold"})
    plt.title(f"Calibration Comparison - {target_disease}", fontdict={"size": 14, "weight": "bold"})
    plt.legend(loc="best", fontsize=10)
    plt.plot([0,1],[0,1], "k--", label="Perfect")
    plt.tight_layout()
    plt.savefig(os.path.join(calib_dir, f"{target_disease}_calibration_curves.png"), dpi=600)
    plt.close()
    if calib_results:
        pd.DataFrame(calib_results).to_csv(
            os.path.join(cwd, "calibration", f"{target_disease}_ece_summary.csv"), index=False
        )

    return mean_metrics

# ─── Seed variability helpers ─────────────────────────────────────────────────
def analyze_seed_variability_nested(metrics_seed, method_name="esm2+umap"):
    return analyze_seed_variability({seed: data[method_name] for seed, data in metrics_seed.items()})

def analyze_seed_variability(metrics_by_seed):
    if not metrics_by_seed:
        return {}
    df = pd.DataFrame(list(metrics_by_seed.values())).select_dtypes(include=[np.number])
    results = {
        "n_seeds": len(metrics_by_seed),
        "mean":       df.mean().to_dict(),
        "std":        df.std().to_dict(),
        "sem":        df.sem(axis=0).to_dict(),
        "cv_percent": (df.std() / df.mean() * 100).round(2).to_dict(),
        "min":        df.min().to_dict(),
        "max":        df.max().to_dict(),
        "range":      (df.max() - df.min()).round(4).to_dict(),
    }
    results["overall_cv_percent"] = np.mean(list(results["cv_percent"].values()))
    results["stable_metrics"]     = [k for k, v in results["cv_percent"].items() if v < 10]
    return results


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    if only_our:
        if compare_dist:
            metrics_dist = {}
            seed = seeds[0]
            for dist in dist_list:
                set_seed(seed)
                print(f"Running with distance method: {dist}")
                metrics_dist[dist] = single_run(proteins, seed, dist)
            pd.DataFrame.from_dict(metrics_dist, orient="index").to_csv(
                f"{cwd}{sep}metrics_dist_{target_disease}_{save_str}.csv", index=True
            )
        else:
            metrics_seed = {}
            for seed in seeds:
                set_seed(seed)
                print(f"Running with seed: {seed}")
                metrics_seed[seed] = single_run(proteins, seed, distance_metric)
            if repeat:
                print("\n── Analyzing seed variability for repeat methods ──")
                for method in methods:
                    var = analyze_seed_variability_nested(metrics_seed, method_name=method)
                    pd.DataFrame({
                        "metric":     list(var["mean"].keys()),
                        "mean":       list(var["mean"].values()),
                        "std":        list(var["std"].values()),
                        "sem":        list(var["sem"].values()),
                        "cv_percent": list(var["cv_percent"].values()),
                        "min":        list(var["min"].values()),
                        "max":        list(var["max"].values()),
                        "range":      list(var["range"].values()),
                        "stable":     [m in var["stable_metrics"] for m in var["mean"].keys()],
                    }).to_csv(f"{cwd}{sep}{method}{sep}metrics_seed_{target_disease}_variability_{method}.csv", index=False)
            else:
                pd.DataFrame.from_dict(metrics_seed, orient="index").to_csv(
                    f"{cwd}{sep}metrics_norepeat_{target_disease}_{save_str}.csv", index=True
                )
    else:
        metrics_seed = {}
        for seed in seeds:
            set_seed(seed)
            print(f"Running with seed: {seed}")
            metrics_seed[seed] = single_run(proteins, seed)
        metrics = metrics_seed[seeds[0]]  # just take the first seed's metrics for method-level summary
        df = pd.DataFrame.from_dict(metrics, orient="index")
        df = df.sort_values("mean_roc_auc", ascending=False)
        df.to_csv(
            f"{cwd}{sep}metrics_all_{target_disease}.csv", index=True
        )