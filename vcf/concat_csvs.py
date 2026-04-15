import pandas as pd
import os

cwd = os.getcwd()
print(f"Current working directory: {cwd}")

files_to_concat = [os.path.join(cwd, f) for f in os.listdir(cwd) if f.endswith('.csv') and f.startswith('gnomAD')]
print(f"Files to concatenate: {files_to_concat}")

dfs = []
for file in files_to_concat:
    try:
        df = pd.read_csv(file)
        df = df[['Chromosome', 'Position', 'Reference', 'Alternate']]
        dfs.append(df)
        print(f"Successfully read {file}")
    except Exception as e:
        print(f"Error reading {file}: {e}")
    finally:
       print(f"Finished processing {file}")

if dfs:
    concatenated_df = pd.concat(dfs, ignore_index=True)
    output_file = os.path.join(cwd, 'concatenated_output.tsv')
    try:
        concatenated_df.to_csv(output_file, index=False, sep='\t')
        print(f"Successfully saved concatenated DataFrame to {output_file}")
    except Exception as e:
        print(f"Error saving concatenated DataFrame: {e}")
else:
    print("No DataFrames to concatenate.")


