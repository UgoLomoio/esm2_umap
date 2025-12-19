import os
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from retrive_mutation_consequence_class import get_mutation_consequences
from utils import get_fasta
from esm2_umap import compute_esm2_all, umap_embeddings, evaluate, optimize_threshold
import numpy as np
from ml import baselineComparison
#from generate_structure import generate_structures

import warnings
warnings.filterwarnings("ignore")

cwd = os.getcwd()
sep = os.sep

proteins = [
    "P02768",  # alpha-1-antitrypsin
    "P02766",  # transthyretin
    "P02671",  # fibrinogen alpha chain
    "P02647",  # apoliprotein a1
    "P61626",  # lysozyme
    #"P61769",  # beta 2 microglobulin
    #"P01034"   # cystatin C
]

only_our = False

methods = ["esm2+ml", "esm2+umap+ml", "esm2_umap", "alphamissense", "vesm"]

if only_our:
    methods = ["esm2+umap+ml"]#["esm2+ml", "esm2+umap+ml", "esm2_umap"]

uniprot_consequence_dir = cwd + sep + "uniprot_consequence" + sep
fasta_dir = cwd + sep + "fasta" + sep
#alphafold_output_dir = cwd + sep + "alphafold_outputs" + sep
esm2_embeddings_dir = cwd + sep + "esm2_embeddings" + sep

rocaucs = {method: {protein: {} for protein in proteins} for method in methods}

def threshold_values(values, threshold=0.5):
    """
    Threshold the values to a binary value.
    :param values: float, value
    :param threshold: float, threshold value
    :return: int, 1 if value is less than or equal to threshold, else 0
    """
    return 1 if values <= threshold else 0

if not os.path.exists(uniprot_consequence_dir):
    os.makedirs(uniprot_consequence_dir)
if not os.path.exists(fasta_dir):
    os.makedirs(fasta_dir)
#if not os.path.exists(alphafold_output_dir):
#    os.makedirs(alphafold_output_dir)
if not os.path.exists(esm2_embeddings_dir):
    os.makedirs(esm2_embeddings_dir)


if __name__ == "__main__":

    for protein in proteins:
        fasta_filename = f"{fasta_dir}{sep}{protein}.fasta"
        if not os.path.exists(fasta_filename):
            print(f"Fetching FASTA for {protein}...")
            fasta_sequence = get_fasta(protein)
            if fasta_sequence:
                with open(fasta_filename, "w") as fasta_file:
                    fasta_file.write(fasta_sequence)
            else:
                print(f"Failed to fetch FASTA for {protein}. Skipping...")
        else:
            print(f"FASTA file for {protein} already exists. Skipping download.")
            with open(fasta_filename, "r") as fasta_file:
                fasta_sequence = fasta_file.read()
        # Remove the header line from the FASTA sequence
        if fasta_sequence:
            fasta_sequence = fasta_sequence.split("\n", 1)[-1]
            fasta_sequence = fasta_sequence.replace("\n", "") #Single line FASTA sequence
            #print(f"FASTA sequence for {protein}:\n{fasta_sequence}")
        else:
            #print(f"FASTA sequence for {protein} is None. Skipping...")
            continue

        uniprot_consequence_filename = f"{uniprot_consequence_dir}{protein}_uniprot_consequence.tsv"
        if not os.path.exists(uniprot_consequence_filename):
            df = get_mutation_consequences(uniprot_id=protein, fasta_sequence=fasta_sequence)
            df.to_csv(uniprot_consequence_filename, sep="\t", index=True)
        else:
            df = pd.read_csv(uniprot_consequence_filename, sep="\t", index_col=0)

        df = df[df["Clinical Significance"].notna()]
        df = df[df["Clinical Significance"].str.lower() != "unknown"]
        #remove invalid mutations (starts with a number or special character
        df = df[~df.index.str.match(r'^[^a-zA-Z]')]
        df_uncertain = df[df["Clinical Significance"].str.lower() == "uncertain significance"]
        consequences_dict = df["Clinical Significance"].to_dict()
        consequences_dict = {k: f"<b>{v}</b>" for k, v in consequences_dict.items()}
        consequences_dict["wt"] = "<b>Benign</b>"  # Add wild type as benign
        df = df[df["Clinical Significance"].str.lower().isin(["benign", "likely benign", "likely pathogenic", "pathogenic"])]
        df["Clinical Significance"] = df["Clinical Significance"].str.lower().replace({
            "benign": 0,
            "likely benign": 0,
            "likely pathogenic": 1,
            "pathogenic": 1
        })
        #remove deletions 
        df = df[~df.index.str.contains("\\*")]
        consequences = df["Clinical Significance"].to_dict()
        mutations = df.index.tolist()

        for method in methods:
            method_dir = cwd + sep + method + sep
            if not os.path.exists(method_dir):
                os.makedirs(method_dir)
            method_filename = f"{method_dir}filtered.tsv"

            if method == "esm2_umap":
                #alphafold 
                #generate_structures(proteins, mutations)
                #esm2 embeddings
                mutations.append("wt")
                print(f"Computing ESM2 embeddings for {protein} with mutations: {mutations}")
                embeddings = compute_esm2_all(protein_name=protein, mutations=mutations, consequences=consequences)
                #umap
                print(f"Computing UMAP embeddings for {protein}...")
                print(consequences_dict)
                embeddings_list, variants, labels, df_umap = umap_embeddings(embeddings, protein, consequences_dict)
                #distance + threshold
                print(f"Evaluating UMAP embeddings for {protein}...")
                df_pred, rocauc = evaluate(protein, df_umap, df)
                rocaucs[method][protein] = {
                    "roc_auc": rocauc,
                }

            elif method == "esm2+ml":
                #esm2 embeddings
                mutations.append("wt")
                print(f"Computing ESM2 embeddings for {protein} with mutations: {mutations}")
                embeddings = compute_esm2_all(protein_name=protein, mutations=mutations, consequences=consequences)
                X, y = [], []
                for mutation in mutations:
                    if mutation in embeddings:
                        X.append(embeddings[mutation]['embeddings'])
                        y.append(embeddings[mutation]['consequence'])
                X = np.array(X)
                y = np.array(y)

                print(f"Evaluating embeddings for {protein}...")
                model_name, model = baselineComparison(X, y, scoring='roc_auc', class_weight=True)

                predictions = model.predict(X)
                rocauc = roc_auc_score(y, predictions)
                rocaucs[method][protein] = {
                    "roc_auc": rocauc,
                    "model_name": model_name
                }

            elif method == "esm2+umap+ml":
                #esm2 embeddings
                mutations.append("wt")
                print(f"Computing ESM2 embeddings for {protein} with mutations: {mutations}")
                embeddings = compute_esm2_all(protein_name=protein, mutations=mutations, consequences=consequences)
                #umap
                print(f"Computing UMAP embeddings for {protein}...")
                print(consequences_dict)
                embeddings_list, variants, labels, df_umap = umap_embeddings(embeddings, protein, consequences_dict, n_components=10)
                #distance + threshold
                print(f"Evaluating UMAP embeddings for {protein}...")
                
                X, y = [], []
                for i, embedding in enumerate(embeddings_list):
                    mutation = variants[i]
                    X.append(embedding)
                    y.append(embeddings[mutation]['consequence'])
                X = np.array(X)
                y = np.array(y)

                print(f"Evaluating embeddings for {protein}...")
                model_name, model = baselineComparison(X, y, scoring='roc_auc', class_weight=True)

                predictions = model.predict(X)
                rocauc = roc_auc_score(y, predictions)
                rocaucs[method][protein] = {
                    "roc_auc": rocauc,
                    "model_name": model_name
                }

            elif method == "alphamissense":
                df_alphamissense = pd.read_csv(method_filename, sep="\t")
                df_alphamissense = df_alphamissense[df_alphamissense["uniprot_id"] == protein]
                df_alphamissense = df_alphamissense[df_alphamissense["protein_variant"].isin(df.index.tolist())]
                df_alphamissense = df_alphamissense[df_alphamissense["am_class"].notna()]
                df_alphamissense = df_alphamissense[df_alphamissense["am_class"].str.lower().isin(["benign", "likely benign", "likely pathogenic", "pathogenic"])]
                if df_alphamissense.empty:
                    print(f"No valid rows found in AlphaMissense file for {protein}. Skipping...")
                    rocaucs[method][protein] = {
                        "roc_auc": None,
                    }
                    continue
                df_alphamissense["am_class"] = df_alphamissense["am_class"].str.lower().replace({
                    "benign": 0,
                    "likely benign": 0,
                    "likely pathogenic": 1,
                    "pathogenic": 1
                })
                  
                if len(df_alphamissense) != len(df):
                    print(f"Warning: Number of rows in alphamissense file ({len(df_alphamissense)}) does not match the number of rows in the uniprot consequence file ({len(df)}).")
                    df_copy = df.copy()
                    if len(df_alphamissense) > len(df):
                        print(f"Warning: Number of rows in alphamissense file ({len(df_alphamissense)}) is greater than the number of rows in the uniprot consequence file ({len(df)}).")
                        df_alphamissense = df_alphamissense[df_alphamissense["protein_variant"].isin(df.index.tolist())]
                        df_copy = df_copy[df_copy.index.isin(df_alphamissense["protein_variant"].tolist())]
                    elif len(df_alphamissense) < len(df):
                        print(f"Warning: Number of rows in alphamissense file ({len(df_alphamissense)}) is less than the number of rows in the uniprot consequence file ({len(df)}).")
                        df_alphamissense = df_alphamissense[df_alphamissense["protein_variant"].isin(df.index.tolist())]
                        df_copy = df_copy[df_copy.index.isin(df_alphamissense["protein_variant"].tolist())]

                predictions = df_alphamissense["am_class"].tolist()
                true_labels = df_copy["Clinical Significance"].tolist()
                if len(predictions) != len(true_labels):
                    print(df_alphamissense.head())
                    print(df_copy.head())
                    #raise ValueError(f"Length mismatch: predictions ({len(predictions)}) and true_labels ({len(true_labels)}) must be the same.")
                    rocaucs[method][protein] = {
                        "roc_auc": None,
                    }
                    print(f"Length mismatch for {protein} using {method}. Skipping...")
                    continue
                rocauc = roc_auc_score(true_labels, predictions)
                fpr, tpr, _ = roc_curve(true_labels, predictions)
                rocaucs[method][protein] = {
                    "roc_auc": rocauc,
                }
                print(f"ROC AUC for {protein} using {method}: {rocauc:.4f}")

            elif method == "vesm":
                df_vesm = pd.read_csv(method_filename, sep="\t")
                df_vesm = df_vesm[df_vesm["uniprot_id"] == protein]
                df_vesm = df_vesm[df_vesm["protein_variant"].isin(df.index.tolist())]

                df_copy = df.copy()
                if len(df_vesm) != len(df):
                    print(f"Warning: Number of rows in ves file ({len(df_vesm)}) does not match the number of rows in the uniprot consequence file ({len(df)}).")
                    if len(df_vesm) > len(df):
                        print(f"Warning: Number of rows in vesm file ({len(df_vesm)}) is greater than the number of rows in the uniprot consequence file ({len(df)}).")
                        df_vesm = df_vesm[df_vesm["protein_variant"].isin(df.index.tolist())]
                        df_copy = df_copy[df_copy.index.isin(df_vesm["protein_variant"].tolist())]
                    elif len(df_vesm) < len(df):
                        print(f"Warning: Number of rows in vesm file ({len(df_vesm)}) is less than the number of rows in the uniprot consequence file ({len(df)}).")
                        df_vesm = df_vesm[df_vesm["protein_variant"].isin(df.index.tolist())]
                        df_copy = df_copy[df_copy.index.isin(df_vesm["protein_variant"].tolist())]

                if df_vesm.empty:
                    print(f"No valid rows found in VESM file for {protein}. Skipping...")
                    rocaucs[method][protein] = {
                        "roc_auc": None,
                    }
                    continue

                min_th = df_vesm["VESM++"].min()
                max_th = df_vesm["VESM++"].max()
                step_size = 0.05
                thresholds = np.arange(min_th, max_th, step_size)
                best_rocauc = 0.0
                best_threshold = 0.0
                best_preds = None
                for threshold in thresholds:
                    df_vesm["class"] = df_vesm["VESM++"].apply(threshold_values, threshold=threshold)
                    df_vesm["class"] = df_vesm["class"].astype(int)
                    df_vesm = df_vesm[df_vesm["class"].notna()]
                    auc = roc_auc_score(df["Clinical Significance"].tolist(), df_vesm["class"].tolist())
                    if auc > best_rocauc:
                        print(f"Found better threshold {threshold:.4f} with ROC AUC: {auc:.4f}")
                        best_rocauc = auc
                        best_threshold = threshold
                        best_preds = df_vesm["class"].tolist()

                print(f"Best threshold for {protein} using {method}: {best_threshold:.4f} with ROC AUC: {best_rocauc:.4f}")

                rocaucs[method][protein] = {
                    "roc_auc": best_rocauc,
                }

            else:
                print(f"Method {method} is not recognized. Skipping...")
                continue
    
    mean_aucs = {}
    for method, results in rocaucs.items():
        print(method, results)
        aucs = [result["roc_auc"] for result in results.values()]
        mean_auc = np.mean([auc for auc in aucs if auc is not None])
        std_auc = np.std([auc for auc in aucs if auc is not None])
        mean_aucs[method] = {
            "mean_auc": mean_auc,
            "std_auc": std_auc
        }
        print(f"Method: {method}, Mean ROC AUC: {mean_auc:.4f}")
    
    
    if not only_our:
        # Save the results to a CSV file
        results_df = pd.DataFrame.from_dict(mean_aucs, orient='index')
        results_df.to_csv(cwd + sep + "rocaucs_summary.csv", index=True)

        #Save the detailed results to a CSV file
        detailed_results = []
        for method, results in rocaucs.items():
            for protein, result in results.items():
                detailed_results.append({
                    "method": method,
                    "protein": protein,
                    "roc_auc": result["roc_auc"]
                })
        detailed_results_df = pd.DataFrame(detailed_results)
        detailed_results_df.to_csv(cwd + sep + "rocaucs_detailed.csv", index=False)
    
    else:
    
        for method, results in rocaucs.items():
            for protein, result in results.items():
                rocauc = result["roc_auc"]
                if rocauc is not None:
                    print(f"  {protein}: ROC AUC = {rocauc:.4f}")
            print(f"Mean ROC AUC for {method}: {mean_aucs[method]['mean_auc']:.4f} ± {mean_aucs[method]['std_auc']:.4f}")