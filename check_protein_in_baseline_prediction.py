import os 
import pandas as pd

cwd = os.getcwd()
sep = os.sep

proteins = [
    "P02768",  # alpha-1-antitrypsin
    "P02766",  # transthyretin
    "P02671",  # fibrinogen alpha chain
    "P02647",  # apoliprotein a1
    "P61626",  # lysozyme
    "P61769",  # beta 2 microglobulin
    "P01034"   # cystatin C
]



missing_proteins = {}

methods = ["alphamissense", "vesm"]


if __name__ == "__main__":

    for method in methods:
        
        missing_proteins[method] = []
        parquet = False

        if method == "alphamissense":
            skip_rows = 3
        elif method == "vesm":
            parquet = True
        else:
            skip_rows = 0

        files = os.listdir(cwd + sep + method + sep)

        filtered_files = [f for f in files if "filtered" in f]
        if len(filtered_files) > 0:
            filtered_file = filtered_files[0]
        else:
            filtered_file = None
            if parquet:
                files = [f for f in files if f.endswith(".parquet")]
            else:
                files = [f for f in files if f.endswith(".tsv")]

        if filtered_file is not None:
            
            filtered_df = pd.read_csv(cwd + sep + method + sep + filtered_file, sep="\t")

            for protein in proteins:
                #print(f"Checking predictions for protein: {protein}")
                if protein not in filtered_df["uniprot_id"].values:
                   #print(f"Protein {protein} not found in {method} predictions. Skipping...")
                    missing_proteins[method].append(protein)
                    continue

        else:

            prediction_file = files[0] if files else None

            if prediction_file:
                print(f"Using prediction file: {prediction_file}")
            else:
                print(f"No prediction file found for method {method}. Skipping...")
                continue
            if parquet:
                prediction_df = pd.read_parquet(cwd + sep + method + sep + prediction_file)
            else:
                prediction_df = pd.read_csv(cwd + sep + method + sep + prediction_file, sep="\t", skiprows=skip_rows)
            #print(prediction_df.head())

            if "uniprot_id" not in prediction_df.columns:
                print(f"Column 'uniprot_id' not found in {prediction_file}. Skipping...")
                continue
            
            for protein in proteins:
                print(f"Checking predictions for protein: {protein}")
                if protein not in prediction_df["uniprot_id"].values:
                    print(f"Protein {protein} not found in {method} predictions. Skipping...")
                    missing_proteins[method].append(protein)
                    continue
                
                protein_predictions = prediction_df[prediction_df["uniprot_id"] == protein]
                if protein_predictions.empty:
                    print(f"No predictions found for {protein} in {method}.")
                    continue
                
                #print(f"Predictions for {protein} using method {method}:")
                #print(protein_predictions)

            filtered_df = prediction_df[prediction_df["uniprot_id"].isin(proteins)]
            filtered_df.to_csv(cwd + sep + method + sep + "filtered.tsv", sep="\t", index=True)

    # After processing all methods, print the missing proteins
    for method, proteins_missing in missing_proteins.items():
        if proteins_missing:
            print(f"Missing proteins for method {method}: {', '.join(proteins_missing)}")

    completeness = {}
    for method in methods:
        completeness[method] = ((len(proteins) - len(missing_proteins[method])) / len(proteins)) * 100
        print(f"Completeness for method {method}: {completeness[method]:.2f}%")

    for protein in proteins:
        df_consequences = pd.read_csv(cwd + sep + "uniprot_consequence" + sep + f"{protein}_uniprot_consequence.tsv", sep="\t")
        df_consequences.replace({"Clinical Significance": {"Likely benign": "Benign", "Likely pathogenic": "Pathogenic"}}, inplace=True)
        df_consequences.dropna(subset=["Clinical Significance"], inplace=True)
        n_benign = len(df_consequences[df_consequences["Clinical Significance"] == "Benign"])
        n_pathogenic = len(df_consequences[df_consequences["Clinical Significance"] == "Pathogenic"])
        print(f"Protein {protein} has {n_benign} benign and {n_pathogenic} pathogenic variants in the baseline prediction.")