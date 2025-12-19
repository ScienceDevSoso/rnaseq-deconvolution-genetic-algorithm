# rnaseq-deconvolution-genetic-algorithm
Real-valued Genetic Algorithm for bulk RNA-seq deconvolution (M ≈ H·X): tournament selection, arithmetic crossover, Gaussian mutation, proportion constraints, convergence plots, and stability runs.
# RNA-seq Deconvolution using a Genetic Algorithm (Python)

Estimate immune cell-type proportions from bulk RNA-seq samples by solving:

**M ≈ H · X**

- **M**: gene expression matrix (Genes × Samples)
- **H**: reference expression matrix (Genes × Cell Types)
- **X**: inferred cell-type proportions (Cell Types × Samples or Samples × Cell Types output)

This project implements a **real-valued Genetic Algorithm** (no DEAP / no GA frameworks) with:
- Tournament selection
- Arithmetic crossover
- Gaussian mutation
- Column normalization constraints (valid proportions)
- Elitism
- Convergence tracking + stability runs

## Why this matters
Deconvolution is a common bioinformatics task: bulk RNA-seq mixes signals from multiple cell types. This GA searches for biologically valid proportion vectors that minimize reconstruction error between observed and predicted expression.

## Features
- Robust TSV loading + gene alignment (intersection of genes in M and H)
- Constraint enforcement: proportions are non-negative and sum to 1 per sample
- Convergence plots (best/mean MSE + fitness)
- Stability evaluation (multiple independent runs)
- Output saved in **sample-style format**: rows = samples, columns = cell types

## How it works (high level)
1. Initialize a population of random proportion vectors for each sample
2. Evaluate fitness via MSE between `M_sample` and `H @ X_sample`
3. Select parents (tournament), produce children (crossover + mutation)
4. Apply normalization after every genetic operator
5. Repeat until convergence / max generations
6. Save inferred X + convergence plots

## Setup
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
