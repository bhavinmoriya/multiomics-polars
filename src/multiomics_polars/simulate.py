"""Synthetic multi-omics data generation.

Generates a genomics (SNP genotypes), transcriptomics (RNA-seq-like counts),
proteomics (protein abundance), and clinical metadata layer for the same set
of samples, with a shared latent "phenotype" signal injected into a subset of
features in every layer so that downstream integration has real structure to
recover. This mirrors the shape of real cohort studies (e.g. TCGA-style data)
closely enough to prototype an integration pipeline without needing a network
connection to a public repository.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def _sample_ids(n_samples: int) -> list[str]:
    width = len(str(n_samples))
    return [f"S{str(i).zfill(width)}" for i in range(1, n_samples + 1)]


def simulate_cohort(
    n_samples: int = 200,
    n_genes: int = 500,
    n_proteins: int = 150,
    n_snps: int = 300,
    n_signal_features: int = 25,
    class_balance: float = 0.5,
    missing_rate: float = 0.02,
    seed: int = 42,
) -> dict[str, pl.DataFrame]:
    """Simulate a linked multi-omics cohort.

    Returns a dict with keys 'clinical', 'genomics', 'transcriptomics',
    'proteomics', each a Polars DataFrame indexed by a shared 'sample_id'
    column, plus a 'ground_truth' key with the true class labels used to
    inject signal (useful for validating an analysis pipeline, not something
    a real integration workflow would have access to).
    """
    rng = np.random.default_rng(seed)
    ids = _sample_ids(n_samples)

    # Latent phenotype: e.g. "case" vs "control"
    phenotype = rng.random(n_samples) < class_balance
    phenotype_labels = np.where(phenotype, "case", "control")

    # --- Clinical / metadata layer -----------------------------------
    age = rng.normal(58, 12, n_samples).clip(18, 90).round(1)
    sex = rng.choice(["F", "M"], size=n_samples)
    bmi = rng.normal(26, 4, n_samples).clip(15, 45).round(1)
    clinical = pl.DataFrame(
        {
            "sample_id": ids,
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "phenotype": phenotype_labels,
        }
    )

    # --- Genomics layer: SNP genotypes coded 0/1/2 --------------------
    snp_cols = {f"snp_{i:04d}": rng.integers(0, 3, n_samples) for i in range(n_snps)}
    signal_snps = rng.choice(n_snps, size=min(n_signal_features, n_snps), replace=False)
    for j in signal_snps:
        col = f"snp_{j:04d}"
        base = rng.integers(0, 3, n_samples)
        base[phenotype] = np.clip(base[phenotype] + rng.integers(0, 2, phenotype.sum()), 0, 2)
        snp_cols[col] = base
    genomics = pl.DataFrame({"sample_id": ids, **snp_cols})

    # --- Transcriptomics layer: log-normal RNA-seq-like counts --------
    baseline = rng.lognormal(mean=4.0, sigma=1.0, size=(n_samples, n_genes))
    signal_genes = rng.choice(n_genes, size=min(n_signal_features, n_genes), replace=False)
    fold_change = rng.choice([-1, 1], size=len(signal_genes)) * rng.uniform(0.8, 2.0, len(signal_genes))
    for k, gidx in enumerate(signal_genes):
        baseline[phenotype, gidx] *= 2 ** fold_change[k]
    counts = rng.poisson(baseline).astype(float)
    gene_cols = {f"gene_{i:04d}": counts[:, i] for i in range(n_genes)}
    transcriptomics = pl.DataFrame({"sample_id": ids, **gene_cols})

    # --- Proteomics layer: correlated with a subset of transcript signal
    protein_baseline = rng.normal(10, 2, size=(n_samples, n_proteins))
    signal_proteins = rng.choice(n_proteins, size=min(n_signal_features, n_proteins), replace=False)
    for k, pidx in enumerate(signal_proteins):
        shift = rng.uniform(1.0, 3.0)
        protein_baseline[phenotype, pidx] += shift
    protein_cols = {f"protein_{i:04d}": protein_baseline[:, i] for i in range(n_proteins)}
    proteomics = pl.DataFrame({"sample_id": ids, **protein_cols})

    # --- Inject missingness (common in real omics data) ---------------
    def _inject_missing(df: pl.DataFrame, rate: float) -> pl.DataFrame:
        feature_cols = [c for c in df.columns if c != "sample_id"]
        arr = df.select(feature_cols).to_numpy().astype(float)
        mask = rng.random(arr.shape) < rate
        arr[mask] = np.nan
        out = pl.DataFrame(arr, schema=feature_cols)
        return pl.concat([df.select("sample_id"), out], how="horizontal_extend")

    transcriptomics = _inject_missing(transcriptomics, missing_rate)
    proteomics = _inject_missing(proteomics, missing_rate)

    ground_truth = pl.DataFrame({"sample_id": ids, "phenotype": phenotype_labels})

    return {
        "clinical": clinical,
        "genomics": genomics,
        "transcriptomics": transcriptomics,
        "proteomics": proteomics,
        "ground_truth": ground_truth,
    }


if __name__ == "__main__":
    cohort = simulate_cohort(n_samples=20, n_genes=10, n_proteins=8, n_snps=12)
    for name, df in cohort.items():
        print(f"\n=== {name} ({df.shape}) ===")
        print(df.head(3))
