"""Interactive Gradio dashboard for the multi-omics integration pipeline.

Run with:
    uv run python -m multiomics_polars.app
"""

from __future__ import annotations

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from multiomics_polars.analysis import (
    cross_layer_correlation,
    differential_features,
    run_kmeans,
    run_pca,
)
from multiomics_polars.integration import integrate_layers, preprocess_layer
from multiomics_polars.simulate import simulate_cohort

LAYER_NAMES = ["genomics", "transcriptomics", "proteomics"]


def _pca_figure(pcs_df: pd.DataFrame, color_col: str, title: str) -> go.Figure:
    fig = px.scatter(
        pcs_df,
        x="PC1",
        y="PC2",
        color=color_col,
        hover_data=["sample_id"],
        title=title,
        template="plotly_white",
    )
    fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
    return fig


def _correlation_figure(corr_df: pd.DataFrame) -> go.Figure:
    top = corr_df.head(25)
    fig = go.Figure(
        go.Bar(
            x=top["correlation"],
            y=top["feature_a"] + " ~ " + top["feature_b"],
            orientation="h",
            marker_color=top["correlation"].apply(lambda v: "#4a7fa5" if v > 0 else "#c0392b"),
        )
    )
    fig.update_layout(
        title="Top cross-layer feature correlations",
        template="plotly_white",
        height=600,
        margin=dict(l=250),
    )
    return fig


def run_pipeline(
    n_samples: int,
    n_genes: int,
    n_proteins: int,
    n_snps: int,
    n_signal: int,
    missing_rate: float,
    n_clusters: int,
    seed: int,
    progress: gr.Progress = gr.Progress(),
):
    progress(0.05, desc="Simulating multi-omics cohort")
    cohort = simulate_cohort(
        n_samples=int(n_samples),
        n_genes=int(n_genes),
        n_proteins=int(n_proteins),
        n_snps=int(n_snps),
        n_signal_features=int(n_signal),
        missing_rate=missing_rate,
        seed=int(seed),
    )

    progress(0.3, desc="QC filtering + normalizing each omics layer")
    preprocessed = {
        "genomics": preprocess_layer(cohort["genomics"], log_transform=False),
        "transcriptomics": preprocess_layer(cohort["transcriptomics"]),
        "proteomics": preprocess_layer(cohort["proteomics"]),
    }

    progress(0.5, desc="Joining layers on sample_id")
    integrated = integrate_layers(preprocessed)

    progress(0.65, desc="Running PCA")
    pcs, pca = run_pca(integrated, n_components=2)
    pcs_pd = pcs.join(cohort["ground_truth"], on="sample_id").to_pandas()

    progress(0.75, desc="Running KMeans clustering")
    clusters = run_kmeans(integrated, n_clusters=int(n_clusters))
    pcs_pd = pcs_pd.merge(clusters.to_pandas(), on="sample_id")

    progress(0.85, desc="Ranking differential features by phenotype")
    top_features = differential_features(
        integrated, cohort["ground_truth"], group_col="phenotype", top_n=25
    ).to_pandas()

    progress(0.95, desc="Computing cross-layer correlations")
    corr = cross_layer_correlation(preprocessed, top_k_per_layer=12).to_pandas()

    variance_txt = (
        f"PC1 explains {pca.explained_variance_ratio_[0]*100:.1f}% of variance, "
        f"PC2 explains {pca.explained_variance_ratio_[1]*100:.1f}%."
    )
    summary = (
        f"**Cohort:** {n_samples} samples · "
        f"genomics {int(n_snps)} SNPs → {preprocessed['genomics'].width - 1} passed QC · "
        f"transcriptomics {int(n_genes)} genes → {preprocessed['transcriptomics'].width - 1} passed QC · "
        f"proteomics {int(n_proteins)} proteins → {preprocessed['proteomics'].width - 1} passed QC\n\n"
        f"**Integrated matrix:** {integrated.height} samples × {integrated.width - 1} features\n\n"
        f"**PCA:** {variance_txt}"
    )

    fig_phenotype = _pca_figure(pcs_pd, "phenotype", "PCA — colored by true phenotype (case/control)")
    fig_cluster = _pca_figure(pcs_pd, "cluster", "PCA — colored by KMeans cluster")
    fig_corr = _correlation_figure(corr)

    return summary, fig_phenotype, fig_cluster, top_features, fig_corr


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Multi-Omics Integration Explorer") as demo:
        gr.Markdown(
            "# Multi-Omics Integration Explorer\n"
            "Simulates a linked genomics + transcriptomics + proteomics cohort, runs a "
            "Polars-based QC/normalization pipeline, integrates the layers, and explores "
            "the result with PCA, clustering, differential features, and cross-layer "
            "correlation. Swap `simulate_cohort()` for real Polars-loaded cohort data "
            "to use this on an actual dataset — the rest of the pipeline is unchanged."
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Cohort simulation")
                n_samples = gr.Slider(50, 500, value=200, step=10, label="Samples")
                n_genes = gr.Slider(50, 2000, value=500, step=50, label="Transcriptomic features (genes)")
                n_proteins = gr.Slider(20, 500, value=150, step=10, label="Proteomic features")
                n_snps = gr.Slider(20, 1000, value=300, step=10, label="Genomic features (SNPs)")
                n_signal = gr.Slider(5, 100, value=25, step=5, label="Signal features per layer")
                missing_rate = gr.Slider(0.0, 0.3, value=0.02, step=0.01, label="Missing data rate")
                gr.Markdown("### Analysis")
                n_clusters = gr.Slider(2, 6, value=2, step=1, label="KMeans clusters")
                seed = gr.Number(value=42, label="Random seed", precision=0)
                run_btn = gr.Button("Run pipeline", variant="primary")

            with gr.Column(scale=2):
                summary_md = gr.Markdown()
                with gr.Row():
                    pca_phenotype_plot = gr.Plot(label="PCA by phenotype")
                    pca_cluster_plot = gr.Plot(label="PCA by cluster")
                top_features_table = gr.Dataframe(label="Top differential features (case vs control)")
                corr_plot = gr.Plot(label="Cross-layer correlations")

        run_btn.click(
            fn=run_pipeline,
            inputs=[n_samples, n_genes, n_proteins, n_snps, n_signal, missing_rate, n_clusters, seed],
            outputs=[summary_md, pca_phenotype_plot, pca_cluster_plot, top_features_table, corr_plot],
        )
        demo.load(
            fn=run_pipeline,
            inputs=[n_samples, n_genes, n_proteins, n_snps, n_signal, missing_rate, n_clusters, seed],
            outputs=[summary_md, pca_phenotype_plot, pca_cluster_plot, top_features_table, corr_plot],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch()
