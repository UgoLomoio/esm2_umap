import pandas as pd

def three2one(mutation):
    if "." in mutation:
        mutation = mutation.split(".")[1]
    amino_acids = {
        'Ala': 'A', 'Arg': 'R', 'Asn': 'N', 'Asp': 'D', 'Cys': 'C',
        'Gln': 'Q', 'Glu': 'E', 'Gly': 'G', 'His': 'H', 'Ile': 'I',
        'Leu': 'L', 'Lys': 'K', 'Met': 'M', 'Phe': 'F', 'Pro': 'P',
        'Ser': 'S', 'Thr': 'T', 'Trp': 'W', 'Tyr': 'Y', 'Val': 'V',
        # Add more if needed
    }
    org = amino_acids.get(mutation[:3], mutation[:3])
    mutated = amino_acids.get(mutation[-3:], mutation[-3:])
    resi = ''.join(filter(str.isdigit, mutation))
    mutation = org + resi + mutated
    return mutation

def gene2uniprot(gene):
    """
    "P02768",  # alpha-1-antitrypsin
    "P02766",  # transthyretin
    "P02671",  # fibrinogen alpha chain
    "P02647",  # apoliprotein a1
    "P61626",  # lysozyme
    "P61769",  # beta 2 microglobulin
    "P01034"   # cystatin C
    """
    mapper = {
        "TTR": "P02766",
        "FGA": "P02671",
        "APOA1": "P02647",
        "LYZ": "P61626",
        "B2M": "P61769",
        "CST3": "P01034",
        "ALB": "P02768",
        "GCK": 'P35557', 
        "HNF1A": 'P20823', 
        "HNF4A": 'P41235',
        "CFTR": 'P13569', 
    }
    return mapper.get(gene, gene)

filename = "260330-085134_export_variant.tsv"
df = pd.read_csv(filename, sep='\t', skiprows=6)
print("Columns in dataset:", df.columns.tolist())
df = df.rename({"Score": "AlphaMissense", "Score.1": "CADD", "Score.2": "ESM1b", "Score.3": "REVEL"}, axis=1)
df = df[df["Sequence_Ontology"] == "missense_variant"]
df = df[["Gene", "Protein_Change", "AlphaMissense", "CADD", "ESM1b", "REVEL"]]
df["Protein_Change"] = df["Protein_Change"].apply(three2one)
df["Gene"] = df["Gene"].apply(gene2uniprot)
proteins_to_have = ["P02768", "P02766", "P02671", "P02647", "P61626", "P61769", "P01034", "P35557", "P20823", "P41235", "P13569"]
missing_proteins = set(proteins_to_have) - set(df["Gene"].unique())
if missing_proteins:
    print(f"Warning: Missing proteins in dataset: {missing_proteins}")
df = df[df["Gene"].isin(proteins_to_have)]
df.to_csv("scores.csv", index=False)