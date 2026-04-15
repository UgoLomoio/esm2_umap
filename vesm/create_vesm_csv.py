import os 

cwd = os.getcwd()

calibrated_dir = os.path.join(cwd, "calibrated_scores")
files = os.listdir(calibrated_dir)

for file in files:
    protein_uniprot = file.split("_")[1].split(".")[0]
    if file.endswith(".csv"):
        with open(os.path.join(calibrated_dir, file), "r") as f:
            lines = f.readlines()
        
        with open(os.path.join(cwd, "vesm_scores.csv"), "a") as out_f:
            header = "uniprot_id," + lines[0]  # Add header for the first line
            out_f.write(header)
            for line in lines[1:]:  # Skip header
                new_line = f"{protein_uniprot}," + line 
                out_f.write(new_line.lstrip())  # Remove any trailing newline characters

print("Vesm scores CSV created successfully.")