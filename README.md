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

VESM_3B variant scores predictions for our target proteins were taken from the official VESM++ hugging face space: https://huggingface.co/spaces/ntranoslab/vesm-variants. Scores for CADD, REVEL and AlphaMissense were retrieved from the official variant annotation tool OpenCravat.

Available methods: 
    methods = ["esm2+ml", "esm2+umap+ml", "esm2_umap", "alphamissense", "vesm", "cadd", "revel"]

ROC-curves can be plotted using the roc_curve.ipynb notebook.

conda create -n rapids-26.02 -c rapidsai -c conda-forge \
    rapids=26.02 python=3.10 'cuda-version>=12.2,<=12.9'