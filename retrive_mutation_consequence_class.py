import os 
import requests
import pandas as pd 
import re

cwd = os.getcwd()
sep = os.sep 

def get_mutation_consequences(uniprot_id: str, fasta_sequence: str) -> pd.DataFrame:
    """
    Fetches the consequence class for multiple mutations using the UniProt API.
    
    :param mutations: List of mutations in the forma "V30M" (Protein-level HGVS notation)
    :return: Dictionary mapping mutations to their consequence class
    """

    url = "https://www.ebi.ac.uk/proteins/api/variation?offset=0&size=100&location={}&accession={}"    
    mutation_consequences = {}
    for i, wt in enumerate(fasta_sequence): 
        location = i + 1  # UniProt uses 1-based indexing
        location = str(location)
        response = requests.get(url.format(location, uniprot_id))
        if response.status_code != 200:
            print("Error fetching data from UniProt")
            return None
        data = response.json()[0]
        features = data.get("features")
        #print(features)
        if not features:
            print(f"No mutations found for {uniprot_id} at position {i+1}.")
            continue
        #else:
        #    print(f"Mutations found for {uniprot_id} at position {i+1}.")

        for feature in features:
            # Extract "mutatedType""
            if "mutatedType" in feature:
                mutatedType = feature.get("mutatedType")
                if len(mutatedType) != 1:
                    continue
                #print(wt, str(i+1), mutatedType)
                mutation = wt + str(i+1) + mutatedType
                clinical_type = feature.get("clinicalSignificances", {})
                if len(clinical_type)>0:
                    clinical_type = clinical_type[0].get("type", "Unknown")
                else:
                    clinical_type = "Unknown"
                mutation_consequences[mutation] = {"Clinical Significance": clinical_type}
    df = pd.DataFrame.from_dict(mutation_consequences, orient="index")
    return df
