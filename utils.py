import requests
import os 
import pandas as pd

cwd = os.getcwd()
sep = os.sep
uniprot_consequence_dir = cwd + sep + "uniprot_consequence"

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
        return response.text.strip().replace("\n", "")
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