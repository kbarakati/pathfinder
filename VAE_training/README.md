# VAE Training and Evaluation for PATHFINDER

This directory provides the structural datasets, model training workflow,
and evaluation procedures for the variational autoencoder analysis
associated with PATHFINDER.

## Installation

The workflow was developed using Python 3.12.2.

Install the required dependencies from this directory:

    pip install -r requirements.txt

## Datasets

| Dataset | Image dimensions | Patch size | Stride | Training patches |
|---------|------------------|------------|--------|------------------|
| STEM.npy | 66 × 152 | 12 × 12 | 1 | 7,755 |
| SPM.npy | 256 × 256 | 20 × 20 | 5 | 2,304 |

STEM.npy contains the HAADF image of the plasmonic nanoparticle
dataset. SPM.npy contains the PFM amplitude image of the PbTiO3
thin-film dataset.

## Running the workflow

Open VAE_training.ipynb in Jupyter Notebook, JupyterLab, or VS Code
and execute all cells sequentially.

The notebook includes:

- Structural image visualization
- Patch extraction and normalization
- VAE architecture and training
- Training convergence analysis
- Image reconstruction and quantitative evaluation
- Latent-space similarity evaluation
- Model storage and retrieval

## Model configuration

| Parameter | Value |
|-----------|-------|
| Encoder hidden layers | 512, 512 |
| Decoder hidden layers | 512, 512 |
| Activation | Tanh |
| Latent dimensions | 2 |
| Batch size | 48 |
| Epochs | 100 |
| KL coefficient | 0.25 |
| Initial learning rate | 0.0005 |
| Final learning rate | 0.00001 |
| Optimizer | ClippedAdam |
| Model initialization seed | 0 |

The notebook implements the stabilized beta-VAE configuration
evaluated during manuscript revision. The original experimental
configuration used a KL coefficient of 1 and Adam with a constant
learning rate of 0.001.

## Evaluation

Reconstruction performance is evaluated using mean squared error
and comparison with a mean-patch baseline.

Latent-space similarity is evaluated using five nearest neighbors
and five randomly selected nonoverlapping patches.

All reported reconstruction metrics are calculated on the complete
training patch libraries.

## Outputs

The trained model weights and training histories are stored in the
models directory.

- STEM_VAE.pt
- SPM_VAE.pt
- STEM_loss.npy
- SPM_loss.npy

No microscope connection or instrument control software is required.