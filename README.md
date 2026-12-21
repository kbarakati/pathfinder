# PATHFINDER

### Multi-objective discovery in structural and spectral spaces

PATHFINDER is a framework for autonomous microscopy that combines
structural novelty discovery with functional response optimization
using variational autoencoders (VAEs) and multi-objective Bayesian
optimization (MOBO).

This repository accompanies the manuscript:

**PATHFINDER: Multi-objective discovery in structural and spectral spaces**

Kamyar Barakati, Boris N. Slautin, Utkarsh Pratiush,
Hiroshi Funakubo, and Sergei V. Kalinin.

## Materials and Experiments

### 1. STEM–EELS | Plasmonic Nanoparticles

Fluorine- and tin-co-doped indium oxide nanoparticles exhibiting
near-infrared plasmon resonances were investigated using a
pre-acquired STEM–EELS dataset.

- **Structural input:** HAADF-STEM image.
- **Spectral input:** Spatially resolved EELS spectra.
- **Structural reward:** Novelty of local image patches in VAE latent space.
- **Functional reward:** Spectral intensity within the 0.4–0.5 eV energy window.

The fully acquired dataset provides a benchmark for evaluating
sequential discovery in structural and spectral spaces.

### 2. SPM | Ferroelectric Thin Films

Autonomous scanning probe microscopy experiments were performed
on epitaxial PbTiO₃ thin films grown on (100) KTaO₃ substrates.

- **Structural input:** Surface microscopy image.
- **Functional input:** Local force spectroscopy measurements.
- **Structural reward:** Novelty of local image patches in VAE latent space.
- **Functional reward:** Absolute value of the local nonlinearity coefficient.

Two exploration strategies were investigated:

- **Static:** Structural novelty is computed relative to the entire
  latent-space distribution.
- **Adaptive:** Structural novelty is updated relative to previously
  measured locations.

## Workflow

1. Acquire a structural image.
2. Extract overlapping image patches.
3. Train a VAE and construct the latent representation.
4. Define structural and functional rewards.
5. Perform initial measurements.
6. Select subsequent measurements using multi-objective Bayesian optimization.
7. Update the surrogate models and repeat until the measurement budget is reached.

## VAE Training and Evaluation

The `VAE_training` directory provides the training and evaluation
workflow for both microscopy datasets, including image preprocessing,
model training, latent-space analysis, and reconstruction evaluation.

## Installation

Clone the repository:

```bash
git clone https://github.com/kbarakati/pathfinder.git
cd pathfinder