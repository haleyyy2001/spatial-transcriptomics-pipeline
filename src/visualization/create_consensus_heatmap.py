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

def create_consensus_gene_heatmap():
    """Create heatmap of consensus gene expression across A1, B1, C1, D1."""
    
    # Load consensus genes
    consensus_file = "/Users/haley/code/bioinfo/R9_difference/exercise_biomarker_discovery/top80_consensus_genes.csv"
    consensus_df = pd.read_csv(consensus_file)
    
    print(f"Loading {len(consensus_df)} consensus genes for heatmap...")
    consensus_genes = consensus_df['gene'].tolist()
    
    # Load spatial transcriptomics data for each sample
    data_path = Path("/Users/haley/code/bioinfo/mini_result/4_model_revised")
    samples = ['a1', 'b1', 'c1', 'd1']
    sample_labels = ['A1 (Control)', 'B1 (Control)', 'C1 (Exercise)', 'D1 (Exercise)']
    
    # Load data and calculate mean expression per sample
    sample_expressions = {}
    
    for sample in samples:
        print(f"Loading {sample}...")
        sample_path = data_path / sample
        h5ad_files = list(sample_path.glob("*.h5ad"))
        
        if h5ad_files:
            h5ad_file = h5ad_files[0]
            adata = sc.read_h5ad(h5ad_file)
            
            # Get raw expression data
            if hasattr(adata.X, 'toarray'):
                expression_matrix = adata.X.toarray()
            else:
                expression_matrix = adata.X
            
            # Create gene-to-index mapping
            gene_names = adata.var.index.tolist()
            gene_to_idx = {gene: idx for idx, gene in enumerate(gene_names)}
            
            # Extract consensus genes and calculate mean expression per sample
            consensus_expressions = []
            valid_genes = []
            
            for gene in consensus_genes:
                if gene in gene_to_idx:
                    gene_idx = gene_to_idx[gene]
                    gene_expression = expression_matrix[:, gene_idx]
                    mean_expression = np.mean(gene_expression)
                    consensus_expressions.append(mean_expression)
                    valid_genes.append(gene)
                else:
                    print(f"Warning: Gene {gene} not found in {sample}")
            
            sample_expressions[sample] = {
                'genes': valid_genes,
                'expressions': consensus_expressions
            }
            
            print(f"  {sample}: {len(valid_genes)} consensus genes found")
    
    # Create expression matrix for heatmap
    # Use the intersection of genes found in all samples
    common_genes = set(sample_expressions['a1']['genes'])
    for sample in samples[1:]:
        common_genes = common_genes.intersection(set(sample_expressions[sample]['genes']))
    
    common_genes = sorted(list(common_genes))
    print(f"\nCreating heatmap with {len(common_genes)} genes common to all samples")
    
    # Build expression matrix: genes x samples
    expression_matrix = []
    
    for gene in common_genes:
        gene_row = []
        for sample in samples:
            gene_idx = sample_expressions[sample]['genes'].index(gene)
            expression = sample_expressions[sample]['expressions'][gene_idx]
            gene_row.append(expression)
        expression_matrix.append(gene_row)
    
    expression_df = pd.DataFrame(expression_matrix, 
                                index=common_genes, 
                                columns=sample_labels)
    
    # Log transform for better visualization
    expression_df_log = np.log1p(expression_df)
    
    # Create the heatmap
    plt.figure(figsize=(10, max(12, len(common_genes) * 0.3)))
    
    # Create heatmap with clustering
    sns.clustermap(expression_df_log,
                   figsize=(10, max(12, len(common_genes) * 0.3)),
                   cmap='RdYlBu_r',
                   center=0,
                   cbar_kws={'label': 'Log(Expression + 1)'},
                   row_cluster=True,
                   col_cluster=False,  # Keep sample order
                   linewidths=0.5,
                   xticklabels=True,
                   yticklabels=True)
    
    plt.suptitle('Consensus Gene Expression Heatmap\nTop 80 Consensus Genes (3+ Methods)', 
                 fontsize=14, fontweight='bold', y=0.95)
    
    # Save the plot
    output_file = "/Users/haley/code/bioinfo/R9_difference/exercise_biomarker_discovery/consensus_genes_heatmap.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nHeatmap saved: {output_file}")
    
    # Also create a simpler version without clustering
    plt.figure(figsize=(8, max(10, len(common_genes) * 0.25)))
    
    # Z-score normalize for better comparison
    expression_df_zscore = stats.zscore(expression_df_log, axis=1)
    
    sns.heatmap(expression_df_zscore,
                cmap='RdBu_r',
                center=0,
                xticklabels=sample_labels,
                yticklabels=common_genes,
                cbar_kws={'label': 'Z-score (Log Expression)'},
                linewidths=0.1)
    
    plt.title('Consensus Gene Expression Z-scores\n(Control: A1,B1 vs Exercise: C1,D1)', 
              fontsize=12, fontweight='bold')
    plt.xlabel('Samples', fontsize=11)
    plt.ylabel('Consensus Genes', fontsize=11)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0, fontsize=8)
    
    # Add vertical line between control and exercise
    plt.axvline(x=1.5, color='black', linestyle='--', alpha=0.7, linewidth=2)
    
    plt.tight_layout()
    
    # Save simple version
    output_file_simple = "/Users/haley/code/bioinfo/R9_difference/exercise_biomarker_discovery/consensus_genes_heatmap_simple.png"
    plt.savefig(output_file_simple, dpi=300, bbox_inches='tight')
    print(f"Simple heatmap saved: {output_file_simple}")
    
    # Print summary statistics
    print(f"\n" + "="*60)
    print("HEATMAP SUMMARY")
    print("="*60)
    print(f"Total consensus genes: {len(consensus_df)}")
    print(f"Genes in heatmap: {len(common_genes)}")
    print(f"Sample order: {' -> '.join(sample_labels)}")
    
    # Calculate some basic stats
    control_mean = expression_df[['A1 (Control)', 'B1 (Control)']].mean(axis=1)
    exercise_mean = expression_df[['C1 (Exercise)', 'D1 (Exercise)']].mean(axis=1)
    
    upregulated = (exercise_mean > control_mean).sum()
    downregulated = (exercise_mean < control_mean).sum()
    
    print(f"\nExpression changes (Exercise vs Control):")
    print(f"  Upregulated genes: {upregulated}")
    print(f"  Downregulated genes: {downregulated}")
    
    # Show top changed genes
    fold_change = np.log2((exercise_mean + 1) / (control_mean + 1))
    top_up = fold_change.nlargest(5)
    top_down = fold_change.nsmallest(5)
    
    print(f"\nTop 5 upregulated genes:")
    for gene, fc in top_up.items():
        print(f"  {gene}: {fc:.2f} log2FC")
    
    print(f"\nTop 5 downregulated genes:")
    for gene, fc in top_down.items():
        print(f"  {gene}: {fc:.2f} log2FC")
    
    plt.show()
    
    return expression_df, common_genes

if __name__ == "__main__":
    expression_data, genes = create_consensus_gene_heatmap()