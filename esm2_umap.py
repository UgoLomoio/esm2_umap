#!/usr/bin/env python3
import requests
from pathlib import Path
import os 
from umap import UMAP
import numpy as np
import pandas as pd
import plotly.io as pio
import plotly.express as px
from scipy.spatial import distance
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, accuracy_score
from utils import mutate_fasta
from sklearn.model_selection import train_test_split
import zipfile
from sklearn.metrics import f1_score, recall_score, precision_score
#import cuml.manifold  # or from cuml import UMAP
#import cupy as cp     # GPU arrays (from your PyTorch ESM2 embeddings)

cwd = os.getcwd()
sep = os.sep

embeddings_path = cwd + sep + 'esm2_embeddings'
fasta_sequences_path = cwd + sep + 'fasta'
results_path = cwd + sep + 'esm2_umap' 

fastas = os.listdir(fasta_sequences_path)
npz_files = os.listdir(embeddings_path)

map_consequences = {
    0: "Benign",
    1: "Pathogenic",
    2: "Likely benign",
    3: "Likely pathogenic",
    4: "Variant of Uncertain Significance"
}



if not os.path.exists(embeddings_path): 
    os.makedirs(embeddings_path)

def getembfromnpz(npz_file, filename="embeddings.npy"):
    """
    Extracts and returns the contents of 'embeddings.npy' from a given .npz file.
    
    Args:
        npz_file (str): Path to the .npz file.
        filename (str, optional): Name of the file inside the .npz to extract. Default is "embeddings.npy".
    
    Returns:
        numpy.ndarray: The extracted embeddings as a NumPy array.
    """
    if not os.path.exists(npz_file):
        raise FileNotFoundError(f"File not found: {npz_file}")
    try:
        with np.load(npz_file) as data:
            if filename in data:
                return data[filename]
            else:
                raise KeyError(f"'{filename}' not found in the NPZ file.")
    except zipfile.BadZipFile:
        # Fallback: treat as plain .npy
        npy_file = npz_file.replace('.npz', '.npy')
        if os.path.exists(npy_file):
            return np.load(npy_file)
        else:
            #delete file and call get_embeddings again to regenerate it
            os.remove(npz_file)
            print(f"Deleted corrupted file: {npz_file}. Regenerating...")
            return None

def get_embeddings(SEQ, protein, mutation):
    
    key = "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" #None
    if key is None:
        raise Exception("Get your NVIDIA NIM API key and paste it here (line 51 of esm2_umap.py)") #os.getenv("NGC_API_KEY") or input("Paste the Run Key: ")

    EMB_FORMAT = "npz"

    response = requests.post(
        url="https://health.api.nvidia.com/v1/biology/meta/esm2-650m",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}"
        },
        json={
            "sequences": [SEQ],
            "format": EMB_FORMAT,
        },
    )

    if response.status_code == 200:
        print("SUCCESS")
        ext = "zip" if response.headers["Content-Type"] == "application/zip" else EMB_FORMAT
        with open(Path(f"{embeddings_path}{sep}{protein}_{mutation}_embeddings.{ext}"), "wb") as fb:
            fb.write(response.content)
    else:
        print("FAILED")
        raise Exception("Failed to retrieve embeddings, Error: {} - {}".format(response.status_code, response.text))

def is_valid_variant_aa(ref_aa, alt_aa):
    valid_aas = set('ARNDCQEGHILKMFPSTWYVXBOUZ*')
    return ref_aa.upper() in valid_aas and alt_aa.upper() in valid_aas

def compute_esm2(protein, mutation=None, consequence="Unknown"):

    fasta_file = f"{fasta_sequences_path}{sep}{protein}.fasta"
    sequence = ""
    if not os.path.exists(fasta_file):
        print(f"FASTA file for {protein} not found. Please ensure the FASTA file exists.")
        return None 
    with open(fasta_file, "r") as file:
        lines = file.readlines()
        if len(lines) < 2:
            print(f"FASTA file for {protein} is malformed. Expected at least two lines.")
            return None
        sequence = lines[1].strip()

    if mutation != "WT":
        sequence = mutate_fasta(fasta_file, mutation)
    else: 
        mutation = "wt"
    mut_aa = mutation[0] if mutation != "wt" else None
    org_aa = mutation[-1] if mutation != "wt" else None
    if mut_aa is not None:
        if not is_valid_variant_aa(org_aa, mut_aa):
            print(f"Invalid mutation: {mutation}. Skipping...")
            return None
        
    if len(sequence) > 1022:
        if mutation == "wt":
            center = len(sequence) // 2
        else:
            mut_pos = int(''.join(filter(str.isdigit, mutation)))
            center = mut_pos - 1  # 0-based
        start = max(0, center - 511)
        end   = min(len(sequence), center + 511)
        sequence = sequence[start:end]
        #print(f"Trimmed {start}:{end} (length {len(sequence)}) for mutation {mutation}")
        
    mutation = mutation.upper()
    sequence = sequence.split("\n", 1)[-1]
    sequence = sequence.replace("\n", "") #Single line FASTA sequence

    npz_file = f"{protein}_{mutation}_embeddings.npz"
    
    if npz_file in npz_files:
        #print("Embeddings for {} already exist".format(mutation))
        pass
    else:
        print("Computing embeddings for {} with mutation {}".format(protein, mutation))
        embedding = get_embeddings(sequence, protein, mutation)

    npz_filepath = embeddings_path + sep + npz_file
    embedding = getembfromnpz(npz_filepath)
    if embedding is None:
        # If embedding is None, it means the file was corrupted and has been deleted. Regenerate it.
        get_embeddings(sequence, protein, mutation)
        embedding = getembfromnpz(npz_filepath)
        if embedding is None:
            print(f"Failed to regenerate embeddings for {protein} with mutation {mutation}.")
            return None
    embedding = embedding.flatten()
    return embedding 

def umap_embeddings(embeddings, protein_name, consequences, variants_dict, dist_metric="euclidean", n_components=2, seed=42):
    """
    Generates a 2D UMAP representation of the embeddings and saves it as a PNG image.
    """
    labels_dict = {"train": [], "test": [], "other": []}
    embeddings_dict = {"train": [], "test": [], "other": []}

    for variant, dict_ in embeddings.items():
        consequence = consequences[variant]
        emb = dict_["embeddings"]
        if emb is None:
            print(f"Warning: Embeddings for variant {variant} are None. Skipping this variant.")
            continue  # Skip if embeddings are None
        if variant in variants_dict["other"]:
            labels_dict["other"].append(consequence)
            embeddings_dict["other"].append(emb)
        elif variant in variants_dict["train"]:
            labels_dict["train"].append(consequence)
            embeddings_dict["train"].append(emb)
        elif variant in variants_dict["test"]:
            labels_dict["test"].append(consequence)
            embeddings_dict["test"].append(emb)
    
    labels = labels_dict["train"] + labels_dict["test"] + labels_dict["other"]
    embeddings_list = embeddings_dict["train"] + embeddings_dict["test"] + embeddings_dict["other"]
    
    print(f"Unique labels: {set(labels)}")
    n_benign_variants = len([l for l in labels if l == "Benign"])
    n_pathogenic_variants = len([l for l in labels if l == "Pathogenic"])
    n_likely_benign_variants = len([l for l in labels if l == "Likely benign"])
    n_likely_pathogenic_variants = len([l for l in labels if l == "Likely pathogenic"])
    n_variants = n_benign_variants + n_pathogenic_variants + n_likely_benign_variants + n_likely_pathogenic_variants
    print(f"Number of benign variants: {n_benign_variants}, Number of pathogenic variants: {n_pathogenic_variants}, Number of likely benign variants: {n_likely_benign_variants}, Number of likely pathogenic variants: {n_likely_pathogenic_variants}, Total variants: {n_variants}")  

    # ── Safe n_neighbors: must be < n_samples fed to UMAP ────────────────────
    n_train = len(embeddings_dict["train"])
    if n_components == 2:
        min_dist = 0.4
        n_neighbors = 20
        n_components_safe = min(n_components, n_train - 1)
    else:
        min_dist = 0.0
        n_neighbors = 8
        print(f"Setting n_neighbors to {n_neighbors} based on the number of benign and pathogenic variants.")
        n_components_safe = n_components

    if n_train < 2:
        print(f"[UMAP] Too few samples ({n_train}) for {protein_name}. Skipping.")
        return embeddings_list, pd.DataFrame()

    umap_model = UMAP(
        n_components=n_components_safe,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=seed,
        metric=dist_metric,
        verbose=False
    )

    emb2d_train = umap_model.fit_transform(embeddings_dict["train"])
    emb2d_test = umap_model.transform(embeddings_dict["test"])
    emb2d_other = umap_model.transform(embeddings_dict["other"])

    columns = [f"<b>UMAP-{i}</b>" for i in range(1, n_components_safe + 1)]
    umap_train = pd.DataFrame(emb2d_train, columns=columns)
    umap_train["Split"] = "train"
    umap_train["Variant"] = variants_dict["train"]
    umap_train["Consequence"] = labels_dict["train"]
    umap_test = pd.DataFrame(emb2d_test, columns=columns)
    umap_test["Split"] = "test"
    umap_test["Variant"] = variants_dict["test"]
    umap_test["Consequence"] = labels_dict["test"]
    umap_other = pd.DataFrame(emb2d_other, columns=columns)
    umap_other["Split"] = "other"
    umap_other["Variant"] = variants_dict["other"]
    umap_other["Consequence"] = labels_dict["other"]

    df = pd.concat([umap_train, umap_test, umap_other], ignore_index=True)
    df.to_csv(results_path + sep + f"{protein_name}_esm2_umap.csv")
    
    if n_components_safe == 2:

        # Define the color mapping
        color_map = {
            "Pathogenic": "red",
            "Likely pathogenic": "orange",
            "Likely benign": "chartreuse",
            "Benign": "green",
            "Variant of Uncertain Significance": "black"
        }

        fig = px.scatter(df, x='<b>UMAP-1</b>', y='<b>UMAP-2</b>', color='Consequence', hover_data='Variant', color_discrete_map=color_map)

        # wild type variant: add text and marker
        if "WT" in variants_dict["train"]:
            wt_row = df[df["Variant"] == "WT"]
            if not wt_row.empty:
                wt_x = wt_row["<b>UMAP-1</b>"].values[0]
                wt_y = wt_row["<b>UMAP-2</b>"].values[0]
                fig.add_annotation(
                    x=wt_x, y=wt_y,
                    text="Wild Type",
                    showarrow=True,
                    arrowhead=2,
                    ax=0, ay=-40,
                    font=dict(size=24, color="black"),
                    bgcolor="white"
                )   
                scatter_pt = px.scatter(
                    x=[wt_x], 
                    y=[wt_y],
                    color_discrete_sequence=['green']
                ).update_traces(marker=dict(size=20))

                fig.add_trace(scatter_pt.data[0])

        # Set options common to all traces with fig.update_traces
        fig.update_traces(mode='markers', marker_line_width=2, marker_size=24)

        # Customize the hoverlabel
        fig.update_layout(hoverlabel=dict(bgcolor="white", font=dict(size=20, family="Arial", color="black"), align="left"))
            
        # Customize the legend
        fig.update_layout(legend = dict(font = dict(family = "Courier", size = 40, color = "black")), legend_title = dict(text = "<b>Clinical Significance</b>", font = dict(family = "Courier", size = 48, color = "blue")))

        fig.update_layout(title=dict(text=f'<b> ESM2+UMAP {protein_name} </b>', font = dict(family = "Courier", size = 68, color = "black")),
                            margin=dict(t=100) , # Increase top margin
                            yaxis_zeroline=False, xaxis_zeroline=False, 
                            xaxis_showgrid=False, yaxis_showgrid=False,
                            template='plotly_white',
                            xaxis_title_font_size=48,
                            yaxis_title_font_size=48,
                            xaxis_tickfont_size=36,
                            yaxis_tickfont_size=36,
                            xaxis_title_font_color="black",
                            yaxis_title_font_color="black", 
                            height = 1080,
                            width = 1920
        )

        pio.write_image(fig, results_path + sep + f"umap_plot_{protein_name}_{dist_metric}_components{n_components_safe}_neighbors{n_neighbors}.png", format="png", scale=4)  # scale increases resolution
        #fig.show()
    return embeddings_dict, df

def predict(df_umap, df_consequences, benign_variants, variants, threshold=0.05):

    y_pred = [] 
    y_true = []

    distances = []
    for variant in variants:
        x_variant = df_umap[df_umap["Variant"] == variant][["<b>UMAP-1</b>", "<b>UMAP-2</b>"]].values.flatten()
        distances_temp = []
        for variant_b in benign_variants:
            x_benign = df_umap[df_umap["Variant"] == variant_b][["<b>UMAP-1</b>", "<b>UMAP-2</b>"]].values.flatten()
            if len(x_variant) == 0 or len(x_benign) == 0:
                print(f"Warning: Missing UMAP coordinates for variant {variant} or benign variant {variant_b}. Skipping distance calculation for this pair.")
                continue
            if len(x_variant) !=  len(x_benign):
                print(f"Warning: Mismatched UMAP coordinate lengths for variant {variant} and benign variant {variant_b}. Skipping distance calculation for this pair.")
                continue
            dist = distance.euclidean(x_variant, x_benign)
            #print("Distance between {} and {}: {:.4f}".format(variant, variant_b, dist))
            distances_temp.append(dist)

        if len(distances_temp) > 0:
            # Find the minimum distance to any benign variant
            dist = min(distances_temp)
            distances.append(dist)

        if dist < threshold:
            prediction = 0 # Benign
        else: 
            prediction = 1 # Pathogenic

        y_pred.append(prediction)
        true = df_consequences[df_consequences.index == variant]["Clinical Significance"].values[0]
        y_true.append(true)
        
    return distances, y_pred, y_true

def compute_esm2_all(protein_name, mutations, consequences, sequence_length=1022):

    embeddings_all = {}
    for i, mutation in enumerate(mutations):
        print(f"Processing mutation {i+1}/{len(mutations)}", end="\r")
        if mutation == "WT":
            consequence = 0
        else:
            if mutation not in consequences:
                print(f"Warning: Mutation {mutation} not found in consequences dictionary. Skipping this mutation.")
                continue
            consequence = consequences[mutation]
            resi = int(''.join(filter(str.isdigit, mutation)))
            #print(resi, sequence_length)
            if resi >= sequence_length:
                print(f"Warning: Mutation {mutation} has residue number {resi} which exceeds the sequence length of {protein_name}. Skipping this mutation.")
                continue
        #print(f"Computing embeddings for {mutation} with consequence {consequence}")
        embeddings = compute_esm2(protein=protein_name, mutation=mutation, consequence=map_consequences[consequence])
        embeddings_all[mutation] = {"consequence": consequence, "embeddings": embeddings}
    return embeddings_all

def optimize_threshold(df_umap, df_consequences, wt, variants, metric_name="recall"):

    distances, _, _ = predict(df_umap, df_consequences, wt, variants, threshold=0.05)

    benign_variants = [v for v in variants if df_consequences.loc[v, "Clinical Significance"] == "Benign"]
    pathogenic_variants = [v for v in variants if df_consequences.loc[v, "Clinical Significance"] == "Pathogenic"]

    if len(benign_variants) < 20:
        qt1 = 0
        qt2 = 1.0
        steps = 500
    elif len(pathogenic_variants) < 20:
        qt1 = 0.0
        qt2 = 1.0
        steps = 500
    else:
        qt1 = len(benign_variants) / len(variants)  # Quantile for benign variant
        qt2 = 1.0
        steps = 200
    
    min_th = np.quantile(distances, qt1)  # Quantile for benign variant
    max_th = np.quantile(distances, qt2)  # Quantile for pathogenic variant
    step_size = (max_th - min_th) / steps  # Keep as float
    
    #print(min_th, max_th, step_size)

    thresholds = np.arange(min_th, max_th, step_size)  # Adjust the range and step size as needed
    best_metric = 0.0
    best_threshold = 0.0
    best_preds = None
    
    for threshold in thresholds:
        distances, y_pred, y_true = predict(df_umap, df_consequences, wt, variants, threshold=threshold)
        if len(np.unique(y_pred)) < 1:
            continue
        if len(np.unique(y_true)) < 1:
            continue
        
        if metric_name == "f1":
            metric_value = f1_score(y_true, y_pred, average="weighted")
        elif metric_name == "roc_auc":
            metric_value = roc_auc_score(y_true, y_pred)
        elif metric_name == "accuracy":
            metric_value = accuracy_score(y_true, y_pred)
        elif metric_name == "recall":
            metric_value = recall_score(y_true, y_pred, average="weighted")

        if metric_value > best_metric:
            best_preds = y_pred
            best_metric = metric_value
            best_threshold = threshold

    print(f"Best threshold: {best_threshold:.2f}, Best {metric_name}: {best_metric:.4f}")
    return best_threshold, best_preds, y_true

def evaluate(protein_name, df_umap, df_consequences, metric_name="f1"):

    benign_variants = ["WT"]

    #df_consequences_unknown = df_consequences[df_consequences["Clinical Significance"] == "Unknown"]
    df_consequences = df_consequences[df_consequences["Clinical Significance"] != "Unknown"]
    variants = df_consequences.index.tolist()

    best_threshold, best_preds, y_true = optimize_threshold(df_umap, df_consequences, benign_variants, variants)

    cf_matrix = confusion_matrix(y_true, best_preds, labels=[0, 1])
    print("Confusion Matrix:")
    print(cf_matrix)  

    print("Classification Report:")
    print(classification_report(y_true, best_preds, labels=[0, 1], target_names=["Benign", "Pathogenic"]))

    #print(df_umap)
    x_wt = df_umap[df_umap["Variant"] == "WT"][["<b>UMAP-1</b>", "<b>UMAP-2</b>"]].values.flatten()
    if len(x_wt) == 0:
        print("Warning: Missing UMAP coordinates for wild type variant. Distance calculations will be skipped.")
        return None, None
    distances_wt = []
    for variant in variants:   
        x_variant = df_umap[df_umap["Variant"] == variant][["<b>UMAP-1</b>", "<b>UMAP-2</b>"]].values.flatten()
        dist = distance.euclidean(x_variant, x_wt)
        distances_wt.append(dist)
    distances = np.array(distances_wt)
    df_pred = pd.DataFrame({"Mutation": variants, "Pred_class": best_preds, "Distance_wt": distances})
    df_pred["Pred_proba"] = df_pred["Distance_wt"]
    df_pred.to_csv(results_path + sep + f"{protein_name}_umap_predictions.csv", index=False)

    if metric_name == "f1":
        metric_value = f1_score(y_true, best_preds, average="weighted")
        print(f"F1 Score: {metric_value:.4f}")
    elif metric_name == "roc_auc":
        metric_value = roc_auc_score(y_true, best_preds)
        print(f"ROC AUC Score: {metric_value:.4f}")
    elif metric_name == "accuracy":
        metric_value = accuracy_score(y_true, best_preds)
        print(f"Accuracy Score: {metric_value:.4f}")
    elif metric_name == "recall":
        metric_value = recall_score(y_true, best_preds, average="weighted")
        print(f"Recall Score: {metric_value:.4f}")
    elif metric_name == "precision":
        metric_value = precision_score(y_true, best_preds, average="weighted")
        print(f"Precision Score: {metric_value:.4f}")

    return df_pred, metric_value