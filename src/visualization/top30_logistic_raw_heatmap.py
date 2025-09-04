#!/usr/bin/env python3

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scanpy as sc
from pathlib import Path
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def create_top50_logistic_heatmap():
    """Create heatmap with TOP 50 LogisticRegression genes using RAW data."""
    
    # Load LogisticRegression top genes
    results_dir = Path("/Users/haley/code/bioinfo/R9_difference/exercise_biomarker_discovery")
    lr_df = pd.read_csv(results_dir / "top_30_genes_logisticregression.csv")
    
    print("="*80)
    print("TOP 50 LOGISTIC REGRESSION GENES - TRAINING DATA VISUALIZATION")
    print("="*80)
    
    # Get top 50 genes (or however many are available)
    n_genes = min(50, len(lr_df))
    top_genes = lr_df['gene'].head(n_genes).tolist()
    top_importance = lr_df['importance'].head(n_genes).tolist()
    
    print(f"Using top {n_genes} LogisticRegression genes:")
    for i, (gene, importance) in enumerate(zip(top_genes[:10], top_importance[:10]), 1):
        direction = "↑" if importance > 0 else "↓"
        print(f"{i:2d}. {gene:<15} {importance:+7.3f} ({direction})")
    if n_genes > 10:
        print(f"... and {n_genes-10} more genes")
    
    # Load RAW data from each sample
    data_path = Path("/Users/haley/code/bioinfo/mini_result/4_model_revised")
    samples = ['a1', 'b1', 'c1', 'd1']
    sample_labels = ['A1 (Control)', 'B1 (Control)', 'C1 (Exercise)', 'D1 (Exercise)']
    
    expression_matrix = []
    found_genes = []
    gene_coefficients = []
    
    # Load first sample to get gene names
    sample_path = data_path / 'a1'
    h5ad_files = list(sample_path.glob("*.h5ad"))
    adata = sc.read_h5ad(h5ad_files[0])
    
    print(f"\n🔍 Using RAW data with {adata.raw.X.shape[1]} genes")
    
    # Check which genes exist in raw data
    raw_gene_names = adata.raw.var.index.tolist()
    gene_to_idx = {gene: idx for idx, gene in enumerate(raw_gene_names)}
    
    for gene, importance in zip(top_genes, top_importance):
        if gene in gene_to_idx:
            found_genes.append(gene)
            gene_coefficients.append(importance)
            print(f"  ✓ {gene} found")
        else:
            print(f"  ✗ {gene} not found")
    
    print(f"\nFound {len(found_genes)}/{n_genes} genes in raw data")
    
    if len(found_genes) < 5:
        print("❌ Too few genes found!")
        return None, None
    
    # Extract expression data for found genes across all samples
    for gene in found_genes:
        gene_row = []
        
        for sample in samples:
            sample_path = data_path / sample
            h5ad_files = list(sample_path.glob("*.h5ad"))
            adata = sc.read_h5ad(h5ad_files[0])
            
            # Use RAW data
            if hasattr(adata.raw.X, 'toarray'):
                raw_matrix = adata.raw.X.toarray()
            else:
                raw_matrix = adata.raw.X
            
            raw_genes = adata.raw.var.index.tolist()
            gene_idx = raw_genes.index(gene)
            
            # Calculate mean expression across all spots in this sample
            mean_expr = np.mean(raw_matrix[:, gene_idx])
            gene_row.append(mean_expr)
        
        expression_matrix.append(gene_row)
    
    # Create DataFrame
    expression_df = pd.DataFrame(expression_matrix, 
                                index=found_genes, 
                                columns=sample_labels)
    
    print(f"Expression matrix shape: {expression_df.shape}")
    
    # Log transform and Z-score normalize
    expression_df_log = np.log1p(expression_df)
    expression_df_zscore = pd.DataFrame(
        stats.zscore(expression_df_log.values, axis=1),
        index=expression_df_log.index,
        columns=expression_df_log.columns
    )
    
    # Calculate fold changes (for display only)
    control_mean = expression_df[['A1 (Control)', 'B1 (Control)']].mean(axis=1)
    exercise_mean = expression_df[['C1 (Exercise)', 'D1 (Exercise)']].mean(axis=1)
    fold_change = np.log2((exercise_mean + 0.1) / (control_mean + 0.1))
    
    # Create heatmap
    plt.figure(figsize=(10, max(12, len(found_genes) * 0.35)))
    
    # Create y-labels with coefficients
    y_labels = []
    for gene, coeff in zip(found_genes, gene_coefficients):
        direction = "↑" if coeff > 0 else "↓"
        y_labels.append(f"{gene} {direction} ({coeff:+.2f})")
    
    # Create the heatmap
    sns.heatmap(expression_df_zscore,
                cmap='RdBu_r',
                center=0,
                xticklabels=sample_labels,
                yticklabels=y_labels,
                cbar_kws={'label': 'Z-score (Log Expression)'},
                linewidths=0.2,
                annot=False)
    
    plt.title(f'TOP {len(found_genes)} LOGISTIC REGRESSION GENES\nExpression Patterns Across Samples', 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Samples', fontsize=13, fontweight='bold')
    plt.ylabel('Genes (Model Coefficient)', fontsize=13, fontweight='bold')
    plt.xticks(rotation=45, fontweight='bold', fontsize=12)
    plt.yticks(rotation=0, fontsize=9)
    
    
    # Add group labels
    plt.text(0.75, len(found_genes) + 1, 'CONTROL', ha='center', 
             fontweight='bold', fontsize=14, color='blue')
    plt.text(2.25, len(found_genes) + 1, 'EXERCISE', ha='center', 
             fontweight='bold', fontsize=14, color='red')
    
    plt.tight_layout()
    
    # Save
    output_file = results_dir / f"top{len(found_genes)}_logistic_regression_heatmap.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nHeatmap saved: {output_file}")
    
    # Basic statistics (for information only)
    print(f"\n" + "="*60)
    print("EXPRESSION SUMMARY")
    print("="*60)
    
    upregulated = (fold_change > 0.2).sum()
    downregulated = (fold_change < -0.2).sum()
    
    print(f"Genes analyzed: {len(found_genes)}")
    print(f"Mean expression changes in exercise vs control:")
    print(f"  Upregulated (>0.2 log2FC): {upregulated}")
    print(f"  Downregulated (<-0.2 log2FC): {downregulated}")
    print(f"  No major change: {len(found_genes) - upregulated - downregulated}")
    
    # Show some top changed genes
    print(f"\nTop upregulated genes:")
    for gene in fold_change.nlargest(5).index:
        fc = fold_change[gene]
        coeff = gene_coefficients[found_genes.index(gene)]
        print(f"  ↑ {gene:<12}: +{fc:.2f} log2FC (coeff: {coeff:+.2f})")
    
    print(f"\nTop downregulated genes:")
    for gene in fold_change.nsmallest(5).index:
        fc = fold_change[gene]
        coeff = gene_coefficients[found_genes.index(gene)]
        print(f"  ↓ {gene:<12}: {fc:.2f} log2FC (coeff: {coeff:+.2f})")
    
    plt.show()
    
    return expression_df, found_genes

if __name__ == "__main__":
    expression_data, genes = create_top50_logistic_heatmap()