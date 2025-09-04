#!/usr/bin/env python3
"""
Export Gene Expression Data to Standard Bioinformatics CSV Format
================================================================
Extract gene expression data from spatial transcriptomics files and save in standard formats:
- Gene expression matrix (genes x samples)
- Gene metadata (gene symbols, descriptions)
- Sample metadata (sample IDs, conditions, etc.)
"""

import pandas as pd
import numpy as np
import scanpy as sc
from pathlib import Path
import warnings
import argparse
import logging

warnings.filterwarnings('ignore')
sc.settings.verbosity = 1

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def export_expression_matrices(data_path="/Users/haley/code/bioinfo/mini_result/4_model_revised"):
    """Export gene expression data in standard bioinformatics formats"""
    
    data_path = Path(data_path)
    output_dir = Path("/Users/haley/code/bioinfo/R9_difference/exported_gene_data")
    output_dir.mkdir(exist_ok=True)
    
    samples = ['a1', 'b1', 'c1', 'd1']
    sample_info = {
        'a1': {'condition': 'Control', 'batch': 'Batch_1', 'treatment': 'Control'}, 
        'b1': {'condition': 'Control', 'batch': 'Batch_2', 'treatment': 'Control'},
        'c1': {'condition': 'Exercise', 'batch': 'Batch_1', 'treatment': 'Exercise'},
        'd1': {'condition': 'Exercise', 'batch': 'Batch_2', 'treatment': 'Exercise'}
    }
    
    logger.info("Loading spatial transcriptomics data...")
    
    # First pass: find common genes across all samples
    all_gene_sets = []
    all_adata = {}
    
    for sample_id in samples:
        sample_path = data_path / sample_id
        h5ad_files = list(sample_path.glob("*.h5ad"))
        if not h5ad_files:
            logger.warning(f"No h5ad files found in {sample_path}")
            continue
            
        adata = sc.read_h5ad(h5ad_files[0])
        all_adata[sample_id] = adata
        
        # Use raw data if available
        if adata.raw is not None:
            genes = set(adata.raw.var.index.tolist())
            logger.info(f"  {sample_id}: {adata.shape[0]} spots, {len(genes)} raw genes")
        else:
            genes = set(adata.var.index.tolist())
            logger.info(f"  {sample_id}: {adata.shape[0]} spots, {len(genes)} filtered genes")
        
        all_gene_sets.append(genes)
    
    # Find common genes
    common_genes = all_gene_sets[0]
    for gene_set in all_gene_sets[1:]:
        common_genes = common_genes.intersection(gene_set)
    
    common_genes = sorted(list(common_genes))
    logger.info(f"Common genes across all samples: {len(common_genes)}")
    
    # Export 1: Sample-level mean expression matrix (genes x samples)
    logger.info("Creating sample-level expression matrix...")
    sample_expressions = []
    sample_metadata = []
    
    for sample_id in samples:
        if sample_id not in all_adata:
            continue
            
        adata = all_adata[sample_id]
        
        # Use raw data if available
        if adata.raw is not None:
            X_sample = adata.raw.X
            genes = adata.raw.var.index.tolist()
        else:
            X_sample = adata.X
            genes = adata.var.index.tolist()
        
        # Convert to dense
        if hasattr(X_sample, 'toarray'):
            X_sample = X_sample.toarray()
        
        # Extract common genes only
        gene_indices = [genes.index(gene) for gene in common_genes if gene in genes]
        X_common = X_sample[:, gene_indices]
        
        # Calculate mean expression per gene
        mean_expression = np.mean(X_common, axis=0)
        sample_expressions.append(mean_expression)
        
        # Sample metadata
        info = sample_info.get(sample_id, {})
        sample_metadata.append({
            'sample_id': sample_id,
            'condition': info.get('condition', 'Unknown'),
            'batch': info.get('batch', 'Unknown'),
            'treatment': info.get('treatment', 'Unknown'),
            'n_spots': adata.shape[0],
            'n_genes_total': len(genes),
            'n_genes_common': len(gene_indices)
        })
    
    # Create expression matrix DataFrame (genes as rows, samples as columns)
    expression_df = pd.DataFrame(
        np.array(sample_expressions).T,  # Transpose to get genes x samples
        index=common_genes[:len(gene_indices)],  # Gene names as row index
        columns=[s['sample_id'] for s in sample_metadata]  # Sample IDs as columns
    )
    
    # Save expression matrix
    expr_file = output_dir / "gene_expression_matrix.csv"
    expression_df.to_csv(expr_file, index=True)
    logger.info(f"Expression matrix saved: {expr_file}")
    logger.info(f"  Shape: {expression_df.shape} (genes x samples)")
    
    # Export 2: Sample metadata
    metadata_df = pd.DataFrame(sample_metadata)
    metadata_file = output_dir / "sample_metadata.csv"
    metadata_df.to_csv(metadata_file, index=False)
    logger.info(f"Sample metadata saved: {metadata_file}")
    
    # Export 3: Gene metadata (basic)
    gene_metadata = pd.DataFrame({
        'gene_symbol': common_genes[:len(gene_indices)],
        'gene_id': common_genes[:len(gene_indices)],  # Same as symbol for mouse
        'description': [''] * len(gene_indices),  # Empty, could be filled with annotations
        'biotype': ['protein_coding'] * len(gene_indices),  # Default assumption
    })
    gene_meta_file = output_dir / "gene_metadata.csv"
    gene_metadata.to_csv(gene_meta_file, index=False)
    logger.info(f"Gene metadata saved: {gene_meta_file}")
    
    # Export 4: Top 30 Logistic Regression genes from biomarker analysis
    try:
        lr_file = Path("/Users/haley/code/bioinfo/R9_difference/exercise_biomarker_discovery/top_30_genes_logisticregression.csv")
        if lr_file.exists():
            lr_df = pd.read_csv(lr_file)
            
            # Filter for genes that exist in our expression matrix
            lr_genes_available = lr_df[lr_df['gene'].isin(expression_df.index)].copy()
            
            # Extract expression data for these genes
            lr_expression = expression_df.loc[lr_genes_available['gene']]
            
            # Add coefficient information
            lr_expression_annotated = lr_expression.copy()
            lr_expression_annotated.insert(0, 'logistic_coefficient', 
                                         lr_genes_available.set_index('gene')['importance'])
            lr_expression_annotated.insert(1, 'direction',
                                         lr_genes_available.set_index('gene')['importance'].apply(
                                             lambda x: 'UP' if x > 0 else 'DOWN'))
            
            # Save top LogisticRegression biomarkers
            lr_expr_file = output_dir / "top30_logistic_biomarkers_expression.csv"
            lr_expression_annotated.to_csv(lr_expr_file, index=True)
            logger.info(f"Top 30 LogisticRegression biomarkers saved: {lr_expr_file}")
            logger.info(f"  Found {len(lr_genes_available)}/30 genes in expression data")
    
    except Exception as e:
        logger.warning(f"Could not export LogisticRegression biomarkers: {e}")
    
    # Export 5: Exercise vs Control comparison summary
    if len(sample_metadata) >= 2:
        control_samples = [s['sample_id'] for s in sample_metadata if s['condition'] == 'Control']
        exercise_samples = [s['sample_id'] for s in sample_metadata if s['condition'] == 'Exercise']
        
        if control_samples and exercise_samples:
            logger.info("Calculating exercise vs control fold changes...")
            
            # Calculate mean expression per group
            control_mean = expression_df[control_samples].mean(axis=1)
            exercise_mean = expression_df[exercise_samples].mean(axis=1)
            
            # Calculate fold change (log2)
            fold_change = np.log2((exercise_mean + 0.1) / (control_mean + 0.1))
            
            # Create comparison DataFrame
            comparison_df = pd.DataFrame({
                'gene_symbol': expression_df.index,
                'control_mean_expression': control_mean.values,
                'exercise_mean_expression': exercise_mean.values,
                'log2_fold_change': fold_change.values,
                'absolute_fold_change': np.abs(fold_change.values),
                'direction': fold_change.apply(lambda x: 'UP' if x > 0.2 else 'DOWN' if x < -0.2 else 'UNCHANGED')
            })
            
            # Sort by absolute fold change
            comparison_df = comparison_df.sort_values('absolute_fold_change', ascending=False)
            
            # Save comparison
            comparison_file = output_dir / "exercise_vs_control_comparison.csv"
            comparison_df.to_csv(comparison_file, index=False)
            logger.info(f"Exercise vs Control comparison saved: {comparison_file}")
            
            # Save top changed genes
            top_changed = comparison_df.head(50)
            top_changed_file = output_dir / "top50_changed_genes.csv"
            top_changed.to_csv(top_changed_file, index=False)
            logger.info(f"Top 50 changed genes saved: {top_changed_file}")
    
    # Summary
    print(f"\\n✅ Gene expression data exported successfully!")
    print(f"\\n📁 FILES CREATED:")
    print(f"   📊 Expression Matrix: {expr_file}")
    print(f"   📝 Sample Metadata: {metadata_file}")
    print(f"   🧬 Gene Metadata: {gene_meta_file}")
    
    if lr_file.exists():
        print(f"   🎯 Top 30 Biomarkers: {lr_expr_file}")
    print(f"   📈 Exercise Comparison: {comparison_file}")
    print(f"   🔝 Top 50 Changed: {top_changed_file}")
    
    print(f"\\n📊 SUMMARY:")
    print(f"   • Expression matrix: {expression_df.shape[0]} genes × {expression_df.shape[1]} samples")
    print(f"   • Common genes across samples: {len(common_genes)}")
    print(f"   • Standard bioinformatics format (CSV)")
    print(f"   • Ready for R, Python, or other analysis tools")
    
    return output_dir

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Export gene expression data to standard bioinformatics CSV format'
    )
    parser.add_argument('--data-path',
                       default='/Users/haley/code/bioinfo/mini_result/4_model_revised',
                       help='Directory with spatial transcriptomics data')
    
    args = parser.parse_args()
    
    try:
        output_dir = export_expression_matrices(args.data_path)
        logger.info(f"Export completed successfully to {output_dir}")
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        print(f"\\n❌ Error: {e}")
        raise

if __name__ == "__main__":
    main()