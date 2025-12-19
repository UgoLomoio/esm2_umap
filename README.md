Code for the reproduction of results obtained in "Enhancing Clinical Classification of Protein Variants using ESM2 and UMAP"

Third party softwares needed:
- Anaconda

To prepare the conda enviroment, open the terminal and navigate inside the esm2_umap directory

    conda create -n esm2umap python=3.10.16
    conda activate esm2umap
    pip install -r requirements.txt

For ESM2 embeddings computation we use NVIDIA NIM APIs, embeddings for reproducing our works are already available in the git. To produce new embeddings you need to register and login here, generate your API Key an paste it in line 51 of esm2_umap.py 

To train, validate, and visualize embeddings of ESM2+UMAP, ESM2+ML and ESM2+UMAP+ML models run:
    conda activate esm2umap
    python main.py

VESM++ variant scores predictions for our target proteins were taken from the official VESM++ hugging face repository: https://huggingface.co/datasets/ntranoslab/vesm_scores.
AlphaMissens predictions were computed using the https://alphamissense.hegelab.org/hotspot webtool.


To change target proteins, modify the list in line 17 in main.py: 
    proteins = [
        "P02768",  # alpha-1-antitrypsin
        "P02766",  # transthyretin
        "P02671",  # fibrinogen alpha chain
        "P02647",  # apoliprotein a1
        "P61626",  # lysozyme
        #"P61769",  # beta 2 microglobulin
        #"P01034"   # cystatin C
    ]

Available methods: 
    methods = ["esm2+ml", "esm2+umap+ml", "esm2_umap", "alphamissense", "vesm"]

ROC-curves can be plotted using the roc_curve.ipynb notebook.

