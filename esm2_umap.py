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
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from utils import mutate_fasta

cwd = os.getcwd()
sep = os.sep

embeddings_path = cwd + sep + 'esm2_embeddings'
fasta_sequences_path = cwd + sep + 'fasta'
results_path = cwd + sep + 'esm2_umap' 

fastas = os.listdir(fasta_sequences_path)
npz_files = os.listdir(embeddings_path)

map_consequences = {
    0: "Benign",
    1: "Pathogenic"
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
    with np.load(npz_file) as data:
        if filename in data:
            return data[filename]
        else:
            raise KeyError(f"'{filename}' not found in the NPZ file.")

def get_embeddings(SEQ, protein, mutation):
    
    key = None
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

    if mutation != "wt":
        sequence = mutate_fasta(fasta_file, mutation)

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
    embedding = embedding.flatten()
    return embedding 

def umap_embeddings(embeddings, protein_name, consequences, n_components=2):
    """
    Generates a 2D UMAP representation of the embeddings and saves it as a PNG image.
    """
    
    labels = []
    variants = []
    embeddings_list = []
    for variant, dict_ in embeddings.items():
        consequence = consequences[variant]
        emb = dict_["embeddings"]
        if emb is None:
            continue  # Skip if embeddings are None
        embeddings_list.append(emb)
        labels.append(consequence)
        variants.append(variant)

    #number of neighbors can be selected based on the number of variants\ benign variants

    n_benign_variants = len([label for label in labels if label in ["<b>Benign</b>", "<b>Likely benign</b>"]])
    n_pathogenic_variants = len([label for label in labels if label in ["<b>Pathogenic</b>", "<b>Likely pathogenic</b>"]])

    n_variants = n_benign_variants + n_pathogenic_variants
    print(f"Number of benign variants: {n_benign_variants}, Number of pathogenic variants: {n_pathogenic_variants}")

    if n_components == 2:
        if min(n_benign_variants, n_pathogenic_variants) < 4:
            print(0)
            n_neighbors = min(n_benign_variants, n_pathogenic_variants)
        
        elif n_benign_variants > 8 * n_pathogenic_variants:
            print(1)
            n_neighbors = n_pathogenic_variants//2
        elif n_benign_variants > 4 * n_pathogenic_variants:
            print(2)
            n_neighbors = n_pathogenic_variants // 2
        elif n_benign_variants > 2 * n_pathogenic_variants:
            print(3)
            n_neighbors = n_benign_variants // 2

        elif n_pathogenic_variants > 8 * n_benign_variants:
            print(4)
            n_neighbors = n_benign_variants // 4
        elif n_pathogenic_variants > 4 * n_benign_variants:
            print(5)
            n_neighbors = n_benign_variants // 2
        elif n_pathogenic_variants > 2 * n_benign_variants:
            print(6)
            n_neighbors = n_pathogenic_variants // 2

        else:
            max_ = max(n_benign_variants, n_pathogenic_variants)
            min_ = min(n_benign_variants, n_pathogenic_variants)
            diff = max_ - min_
            if diff < 10:
                print(8)
                n_neighbors = diff*3-1
            elif min_ < 20:
                print(7)
                n_neighbors = min_ 
            else:
                print(9)
                n_neighbors = max_

        if n_neighbors <= 1:
            n_neighbors = 2
    else:
        n_neighbors = 4

    print(f"Number of neighbors for UMAP: {n_neighbors}")
    emb2d = UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=0.0, metric="euclidean", random_state=42).fit_transform(embeddings_list)

    # Define the color mapping
    color_map = {
        "<b>Pathogenic</b>": "red",
        "<b>Likely pathogenic</b>": "orange",
        "<b>Likely benign</b>": "chartreuse",
        "<b>Benign</b>": "green"
    }

    df = pd.DataFrame({"<b>UMAP-1</b>": emb2d[:,0], "<b>UMAP-2</b>": emb2d[:,1], "Consequence": labels, "Variant": variants})
    df.to_csv(results_path + sep + f"{protein_name}_esm2_umap.csv")
    fig = px.scatter(df, x='<b>UMAP-1</b>', y='<b>UMAP-2</b>', color='Consequence', hover_data='Variant', color_discrete_map=color_map)

    # wild type variant: add text and marker
    if "wt" in variants:
        wt_row = df[df["Variant"] == "wt"]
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

    pio.write_image(fig, results_path + sep + f"umap_plot_{protein_name}.png", format="png", scale=4)  # scale increases resolution
    #fig.show()
    return embeddings_list, variants, labels, df


def predict(protein_name, df_consequences, benign_variants, other_variants, threshold=0.1):

    y_pred = [] 
    y_true = []
    df_umap = pd.read_csv(results_path + sep + f"{protein_name}_esm2_umap.csv")

    distances = []
    for variant in other_variants:
        x_variant = df_umap[df_umap["Variant"] == variant][["<b>UMAP-1</b>", "<b>UMAP-2</b>"]].values.flatten()
        distances_temp = []
        for variant_b in benign_variants:
            x_benign = df_umap[df_umap["Variant"] == variant_b][["<b>UMAP-1</b>", "<b>UMAP-2</b>"]].values.flatten()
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


def compute_esm2_all(protein_name, mutations, consequences):

    embeddings_all = {}
    for mutation in mutations:
        if mutation == "wt":
            consequence = 0
        else:
            consequence = consequences[mutation]
        embeddings = compute_esm2(protein=protein_name, mutation=mutation, consequence=map_consequences[consequence])
        embeddings_all[mutation] = {"consequence": consequence, "embeddings": embeddings}
    return embeddings_all

def optimize_threshold(protein_name, df_consequences, wt, variants):

    distances, _, _ = predict(protein_name, df_consequences, wt, variants, threshold=0.05)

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
    
    print(min_th, max_th, step_size)

    thresholds = np.arange(min_th, max_th, step_size)  # Adjust the range and step size as needed
    best_rocauc = 0.0
    best_threshold = 0.0
    best_preds = None
    
    for threshold in thresholds:
        distances, y_pred, y_true = predict(protein_name, df_consequences, wt, variants, threshold=threshold)
        if len(np.unique(y_pred)) < 1:
            #print(f"Skipping threshold {threshold:.2f} due to insufficient classes in y_pred.")
            continue
        if len(np.unique(y_true)) < 1:
            #print(f"Skipping threshold {threshold:.2f} due to insufficient classes in y_true.")
            continue
        rocauc = roc_auc_score(y_true, y_pred)
        if rocauc > best_rocauc:
            print(f"New best threshold found: {threshold:.2f} with ROCAUC: {rocauc:.4f}")
            best_preds = y_pred
            best_rocauc = rocauc
            best_threshold = threshold
        #print(f"Threshold: {threshold:.2f}, ROCAUC: {rocauc:.4f}")
    
    print(f"Best threshold: {best_threshold:.2f}, Best ROCAUC: {best_rocauc:.4f}")
    return best_threshold, best_preds, y_true

def evaluate(protein_name, df_umap, df_consequences):

    benign_variants = ["wt"]

    #df_consequences_unknown = df_consequences[df_consequences["Clinical Significance"] == "Unknown"]
    df_consequences = df_consequences[df_consequences["Clinical Significance"] != "Unknown"]
    variants = df_consequences.index.tolist()

    best_threshold, best_preds, y_true = optimize_threshold(protein_name, df_consequences, benign_variants, variants)

    cf_matrix = confusion_matrix(y_true, best_preds, labels=[0, 1])
    print("Confusion Matrix:")
    print(cf_matrix)  

    print("Classification Report:")
    print(classification_report(y_true, best_preds, labels=[0, 1], target_names=["Benign", "Pathogenic"]))

    distances_wt = []
    for variant in variants:   
        x_variant = df_umap[df_umap["Variant"] == variant][["<b>UMAP-1</b>", "<b>UMAP-2</b>"]].values.flatten()
        x_wt = df_umap[df_umap["Variant"] == "wt"][["<b>UMAP-1</b>", "<b>UMAP-2</b>"]].values.flatten()
        dist = distance.euclidean(x_variant, x_wt)
        distances_wt.append(dist)
    distances = np.array(distances_wt)
    df_pred = pd.DataFrame({"Mutation": variants, "Pred_class": best_preds, "Distance_wt": distances})
    df_pred.to_csv(results_path + sep + f"{protein_name}_umap_predictions.csv", index=False)

    roc = roc_auc_score(y_true, best_preds)
    print(f"ROCAUC: {roc:.4f}")

    return df_pred, roc
