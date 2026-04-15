import requests
import os 
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve  # [web:16]
    
cwd = os.getcwd()
sep = os.sep
uniprot_consequence_dir = cwd + sep + "uniprot_consequence"


def delong_roc_test(y_true, scores_a, scores_b):
    y_true   = np.asarray(y_true)
    scores_a = np.asarray(scores_a, dtype=float)
    scores_b = np.asarray(scores_b, dtype=float)
    auc_a    = roc_auc_score(y_true, scores_a)
    auc_b    = roc_auc_score(y_true, scores_b)
    n_pos, n_neg = int(y_true.sum()), int((1 - y_true).sum())

    def structural_components(scores):
        pos, neg = scores[y_true == 1], scores[y_true == 0]
        v10 = np.array([np.mean(p > neg) + 0.5 * np.mean(p == neg) for p in pos])
        v01 = np.array([np.mean(n < pos) + 0.5 * np.mean(n == pos) for n in neg])
        return v10, v01

    v10_a, v01_a = structural_components(scores_a)
    v10_b, v01_b = structural_components(scores_b)

    var_a  = np.var(v10_a, ddof=1) / n_pos + np.var(v01_a, ddof=1) / n_neg
    var_b  = np.var(v10_b, ddof=1) / n_pos + np.var(v01_b, ddof=1) / n_neg
    cov_ab = np.cov(v10_a, v10_b)[0, 1] / n_pos + np.cov(v01_a, v01_b)[0, 1] / n_neg

    z      = (auc_a - auc_b) / np.sqrt(var_a + var_b - 2 * cov_ab)
    p      = float(2 * stats.norm.sf(abs(z)))
    return auc_a, auc_b, float(z), p


def get_fasta(protein_id):
    """
    Fetches the FASTA sequence for a given protein ID from UniProt.
    
    Args:
        protein_id (str): The UniProt ID of the protein.
        
    Returns:
        str: The FASTA sequence of the protein.
    """
    base_url = "https://rest.uniprot.org/uniprotkb/"
    url = f"{base_url}search?query=(reviewed:true)%20AND%20(organism_id:9606)%20AND%20(accession_id:{protein_id})&format=fasta"
    print(f"Fetching FASTA from URL: {url}")
    try:
        response = requests.get(url)
        response.raise_for_status()  # Raises an HTTPError for bad responses
        sequence = response.text.strip().replace("\n", "")
        #handle the case of one line file (header and sequence in one line)
        
        if sequence.startswith(">") and "\n" not in sequence:
            header, sequence = sequence.split(" ", 1)
        return sequence
    except requests.RequestException as e:
        print(f"Error fetching protein {protein_id}: {e}")
        return None

def get_only_known_mutations(protein_list):

    consequence_files = os.listdir(uniprot_consequence_dir)
    filtered_files = [f for f in consequence_files if f.startswith("known_mutations_") and f.endswith(".tsv")]   
    consequence_files = [f for f in consequence_files if "_uniprot_consequence.tsv" in f]

    for protein in protein_list:

        filtered_file = f"known_mutations_{protein}.tsv"
        if filtered_file not in filtered_files:
            consequence_file = f"{uniprot_consequence_dir + sep + protein + '_uniprot_consequence.tsv'}"
            df_consequence = pd.read_csv(consequence_file, sep="\t", index_col=0)
            df_protein = df_consequence.loc[protein]
            df_protein = df_protein[df_protein["Clinical Significance"].notna()]
            df_protein = df_protein[df_protein["Clinical Significance"].str.lower() != "unknown"]
            df_protein = df_protein[df_protein["Clinical Significance"].str.lower().isin(["benign", "likely benign", "likely pathogenic", "pathogenic"])]
            df_protein["Clinical Significance"] = df_protein["Clinical Significance"].str.lower().replace({
                "benign": 0,
                "likely benign": 0,
                "likely pathogenic": 1,
                "pathogenic": 1
            })
            # Save the filtered DataFrame to a new file
            df_protein.to_csv(f"{uniprot_consequence_dir + sep + 'known_mutations_' + protein + '.tsv'}", sep="\t", index=True)
        else:
            print(f"Filtered file for {protein} already exists. Skipping...")
            df_protein = pd.read_csv(f"{uniprot_consequence_dir + sep + filtered_file}", sep="\t", index_col=0)

        return df_protein
    

def mutate_fasta(fasta_file, mutation):
    """
    Mutates a FASTA sequence by replacing the first occurrence of a specified mutation.
    
    Args:
        fasta_file (str): Path to the FASTA file.
        mutation (str): Mutation to apply in the format 'position:original->new'.
    
    Returns:
        str: The mutated FASTA sequence.
    """
    with open(fasta_file, "r") as file:
        lines = file.readlines()
        header = lines[0]
        sequence = lines[1].strip()

    original = mutation[0]
    position = mutation[1:-1]
    new = mutation[-1]
    pos = int(position) - 1  # Convert to zero-based index
  
    if sequence[pos] == original:
        sequence = sequence[:pos] + new + sequence[pos + 1:]

    return header + sequence

def expected_calibration_error(y_true, y_prob, n_bins=10):
    """Binary ECE, as in Guo et al. 2017."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins) - 1

    ece = 0.0
    n = len(y_prob)
    for b in range(n_bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        conf = y_prob[mask].mean()
        acc = y_true[mask].mean()
        w   = mask.mean()
        ece += w * abs(acc - conf)
    return ece

def plot_roc_curves(y_probs_dict, y_target_dict, disease_name):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, roc_auc_score

    plt.figure(figsize=(8, 6))
    for method_name, y_prob in y_probs_dict.items():
        y_true = y_target_dict[method_name]
        auc = roc_auc_score(y_true, y_prob)
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        plt.plot(fpr, tpr, label=f"{method_name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves - {disease_name}")
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(f"roc_curves_{disease_name}.png", dpi=600, bbox_inches='tight')
    plt.show()


def plot_calibration(y_true, y_prob, method_name, disease_name, out_dir, n_bins=10, plot=True):
    """Save reliability diagram (optional) and print ECE for a single model."""
    from sklearn.calibration import calibration_curve  # Ensure import
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
    ece = expected_calibration_error(y_true, y_prob, n_bins=n_bins)  # Your custom func

    if plot:
        import matplotlib.pyplot as plt
        import os
        plt.figure(figsize=(4, 4))
        plt.plot(prob_pred, prob_true, marker="o", label=f"{method_name}")  # x=pred, y=true
        plt.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
        plt.xlabel("Predicted probability")
        plt.ylabel("Empirical probability")
        plt.title(f"Calibration curve - {method_name}\nECE={ece:.3f}")
        plt.legend(loc="best")
        plt.tight_layout()
        os.makedirs(out_dir, exist_ok=True)
        saving_path = os.path.join(out_dir, f"calibration_{disease_name}_{method_name}.png")
        print(f"Saving calibration plot to: {saving_path}")
        plt.savefig(saving_path, dpi=300, bbox_inches='tight')
        plt.close('all')  # Close all figs to prevent state issues
    return ece, (prob_pred, prob_true)  # Return STANDARD: x=prob_pred, y=prob_true