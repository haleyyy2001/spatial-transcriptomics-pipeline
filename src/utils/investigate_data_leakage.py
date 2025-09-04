#!/usr/bin/env python3
"""
Data Leakage Investigation
Diagnose why we're getting perfect 1.000 AUC scores
"""

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.sparse import issparse
from scipy.stats import ttest_ind
import warnings
warnings.filterwarnings('ignore')

def to_dense_optimized(mat):
    """Convert sparse matrix to dense efficiently."""
    if hasattr(mat, 'A'):
        return mat.A
    if hasattr(mat, 'toarray'):
        return mat.toarray()
    if issparse(mat):
        return mat.toarray()
    return np.asarray(mat)

def load_sample_data():
    """Load all sample data for investigation."""
    print("🔍 Loading sample data for leakage investigation...")
    
    base_path = "/Users/haley/code/bioinfo/mini_result/4_model_revised"
    samples = ['a1', 'b1', 'c1', 'd1']
    
    sample_data = {}
    sample_metadata = {}
    
    for sample in samples:
        print(f"  Loading {sample}...")
        path = f"{base_path}/{sample}/{sample}_clustered_liver_optimized.h5ad"
        adata = sc.read_h5ad(path)
        
        # Store both raw and processed data
        sample_data[sample] = adata.raw if adata.raw is not None else adata
        
        # Extract metadata
        metadata = {
            'n_obs': adata.n_obs,
            'n_vars': adata.n_vars,
            'obs_columns': list(adata.obs.columns) if adata.obs is not None else [],
            'var_columns': list(adata.var.columns) if adata.var is not None else [],
            'uns_keys': list(adata.uns.keys()) if adata.uns is not None else [],
            'obsm_keys': list(adata.obsm.keys()) if adata.obsm is not None else []
        }
        
        # Check for suspicious metadata
        if adata.obs is not None:
            metadata['obs_head'] = adata.obs.head().to_dict()
            
        sample_metadata[sample] = metadata
        print(f"    ✓ {sample}: {metadata['n_obs']} spots, {metadata['n_vars']} genes")
        print(f"      Obs cols: {len(metadata['obs_columns'])}, Var cols: {len(metadata['var_columns'])}")
    
    return sample_data, sample_metadata

def analyze_metadata_leakage(sample_data, sample_metadata):
    """Check for metadata that could cause leakage."""
    print("\n🕵️ ANALYZING METADATA FOR POTENTIAL LEAKAGE")
    print("-" * 60)
    
    leakage_issues = []
    
    for sample_name, metadata in sample_metadata.items():
        print(f"\n📊 Sample {sample_name}:")
        print(f"  Observation columns: {metadata['obs_columns']}")
        print(f"  Variable columns: {metadata['var_columns']}")
        print(f"  Unstructured keys: {metadata['uns_keys']}")
        print(f"  Obsm keys: {metadata['obsm_keys']}")
        
        # Check for suspicious obs columns
        suspicious_cols = []
        for col in metadata['obs_columns']:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in ['batch', 'sample', 'group', 'condition', 'treatment', 'exercise', 'control']):
                suspicious_cols.append(col)
        
        if suspicious_cols:
            leakage_issues.append(f"{sample_name}: Suspicious obs columns: {suspicious_cols}")
            print(f"  ⚠️ SUSPICIOUS: {suspicious_cols}")
        
        # Look at actual obs data if available
        if 'obs_head' in metadata and metadata['obs_head']:
            print(f"  📋 Sample obs data:")
            for col, values in metadata['obs_head'].items():
                print(f"    {col}: {values}")
                
                # Check if any column perfectly correlates with sample identity
                unique_vals = set(str(v) for v in values.values())
                if len(unique_vals) == 1 or any(sample_name in str(v) for v in unique_vals):
                    leakage_issues.append(f"{sample_name}: Column '{col}' contains sample identifier")
    
    return leakage_issues

def analyze_gene_expression_patterns(sample_data):
    """Analyze gene expression patterns for technical artifacts."""
    print("\n🧬 ANALYZING GENE EXPRESSION PATTERNS")
    print("-" * 60)
    
    # Get common genes
    sample_gene_sets = [set(map(str, ad.var_names)) for ad in sample_data.values()]
    common_genes = list(set.intersection(*sample_gene_sets))
    print(f"Common genes: {len(common_genes)}")
    
    # Sample subset for analysis (first 1000 genes to speed up)
    analysis_genes = common_genes[:1000]
    print(f"Analyzing first {len(analysis_genes)} genes...")
    
    # Extract expression data
    sample_expressions = {}
    sample_labels = []
    all_expressions = []
    
    for sample_name, adata in sample_data.items():
        gene_names = list(map(str, adata.var_names))
        gene_indices = [gene_names.index(gene) for gene in analysis_genes if gene in gene_names]
        
        if len(gene_indices) > 0:
            X_sample = to_dense_optimized(adata.X[:, gene_indices])
            sample_expressions[sample_name] = X_sample
            
            # Labels: a1,b1=0 (control), c1,d1=1 (exercise)
            label = 0 if sample_name in ['a1', 'b1'] else 1
            sample_labels.extend([label] * X_sample.shape[0])
            
            # Add sample ID as additional info
            sample_ids = [sample_name] * X_sample.shape[0]
            
            if len(all_expressions) == 0:
                all_expressions = X_sample
                all_sample_ids = sample_ids
            else:
                all_expressions = np.vstack([all_expressions, X_sample])
                all_sample_ids.extend(sample_ids)
    
    sample_labels = np.array(sample_labels)
    all_sample_ids = np.array(all_sample_ids)
    
    print(f"Combined expression matrix: {all_expressions.shape}")
    print(f"Label distribution: {np.bincount(sample_labels)} [control, exercise]")
    
    return all_expressions, sample_labels, all_sample_ids, analysis_genes

def analyze_sample_separability(expressions, labels, sample_ids, genes):
    """Check how well samples separate in expression space."""
    print("\n📈 ANALYZING SAMPLE SEPARABILITY")
    print("-" * 60)
    
    # PCA analysis
    print("Running PCA...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(expressions)
    
    pca = PCA(n_components=10)
    X_pca = pca.fit_transform(X_scaled)
    
    print(f"PCA explained variance ratio: {pca.explained_variance_ratio_[:5]}")
    print(f"Cumulative variance explained: {np.cumsum(pca.explained_variance_ratio_[:5])}")
    
    # Check separation in PC space
    control_pca = X_pca[labels == 0]
    exercise_pca = X_pca[labels == 1]
    
    separability_scores = []
    for i in range(min(5, X_pca.shape[1])):
        # t-test between control and exercise on each PC
        t_stat, p_val = ttest_ind(control_pca[:, i], exercise_pca[:, i])
        separability_scores.append((i+1, abs(t_stat), p_val))
        print(f"PC{i+1}: t-stat={abs(t_stat):.4f}, p-val={p_val:.2e}")
    
    # Extreme separability is suspicious
    max_t_stat = max(score[1] for score in separability_scores)
    if max_t_stat > 100:  # Extremely high t-statistic suggests perfect separation
        print(f"⚠️ SUSPICIOUS: Extremely high t-statistic ({max_t_stat:.2f}) suggests perfect separation")
    
    return X_pca, separability_scores

def check_within_sample_vs_between_sample_variation(sample_data, analysis_genes):
    """Compare within-sample vs between-sample variation."""
    print("\n📊 WITHIN-SAMPLE vs BETWEEN-SAMPLE VARIATION")
    print("-" * 60)
    
    sample_means = {}
    sample_stds = {}
    
    for sample_name, adata in sample_data.items():
        gene_names = list(map(str, adata.var_names))
        gene_indices = [gene_names.index(gene) for gene in analysis_genes if gene in gene_names]
        
        if len(gene_indices) > 0:
            X_sample = to_dense_optimized(adata.X[:, gene_indices])
            sample_means[sample_name] = np.mean(X_sample, axis=0)
            sample_stds[sample_name] = np.std(X_sample, axis=0)
    
    # Calculate between-sample variation
    all_means = np.array(list(sample_means.values()))  # shape: (n_samples, n_genes)
    between_sample_var = np.var(all_means, axis=0)  # variance across samples for each gene
    
    # Calculate average within-sample variation
    all_stds = np.array(list(sample_stds.values()))
    avg_within_sample_var = np.mean(all_stds**2, axis=0)  # average variance within samples
    
    # Ratio of between/within variation
    var_ratio = between_sample_var / (avg_within_sample_var + 1e-8)
    
    print(f"Average between-sample variance: {np.mean(between_sample_var):.4f}")
    print(f"Average within-sample variance: {np.mean(avg_within_sample_var):.4f}")
    print(f"Average ratio (between/within): {np.mean(var_ratio):.4f}")
    
    # High ratio suggests samples are very different from each other
    high_ratio_genes = np.sum(var_ratio > 10)
    print(f"Genes with high between/within ratio (>10): {high_ratio_genes}/{len(var_ratio)}")
    
    if np.mean(var_ratio) > 5:
        print("⚠️ SUSPICIOUS: Very high between-sample variation suggests strong batch effects")
    
    return var_ratio

def create_diagnostic_plots(expressions, labels, sample_ids, X_pca, genes, output_dir="results"):
    """Create diagnostic plots."""
    print("\n📊 CREATING DIAGNOSTIC PLOTS")
    print("-" * 60)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. PCA plot colored by condition
    ax1 = axes[0, 0]
    control_mask = labels == 0
    exercise_mask = labels == 1
    
    ax1.scatter(X_pca[control_mask, 0], X_pca[control_mask, 1], 
               alpha=0.6, c='red', label='Control (a1,b1)', s=1)
    ax1.scatter(X_pca[exercise_mask, 0], X_pca[exercise_mask, 1], 
               alpha=0.6, c='blue', label='Exercise (c1,d1)', s=1)
    ax1.set_xlabel(f'PC1 ({X_pca.shape[0]} cells)')
    ax1.set_ylabel('PC2')
    ax1.set_title('PCA: Control vs Exercise')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # 2. PCA plot colored by sample
    ax2 = axes[0, 1]
    colors = {'a1': 'red', 'b1': 'orange', 'c1': 'blue', 'd1': 'purple'}
    for sample in ['a1', 'b1', 'c1', 'd1']:
        mask = sample_ids == sample
        if np.sum(mask) > 0:
            ax2.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                       alpha=0.6, c=colors[sample], label=sample, s=1)
    ax2.set_xlabel('PC1')
    ax2.set_ylabel('PC2')
    ax2.set_title('PCA: By Sample ID')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    # 3. First few genes distribution
    ax3 = axes[0, 2]
    for i, sample in enumerate(['a1', 'b1', 'c1', 'd1']):
        mask = sample_ids == sample
        if np.sum(mask) > 0:
            sample_expr = expressions[mask, 0]  # First gene
            ax3.hist(sample_expr, bins=50, alpha=0.6, label=sample, density=True)
    ax3.set_xlabel(f'{genes[0]} Expression')
    ax3.set_ylabel('Density')
    ax3.set_title(f'Expression Distribution: {genes[0]}')
    ax3.legend()
    ax3.grid(alpha=0.3)
    
    # 4. PC1 vs PC3
    ax4 = axes[1, 0]
    ax4.scatter(X_pca[control_mask, 0], X_pca[control_mask, 2] if X_pca.shape[1] > 2 else X_pca[control_mask, 1], 
               alpha=0.6, c='red', label='Control', s=1)
    ax4.scatter(X_pca[exercise_mask, 0], X_pca[exercise_mask, 2] if X_pca.shape[1] > 2 else X_pca[exercise_mask, 1], 
               alpha=0.6, c='blue', label='Exercise', s=1)
    ax4.set_xlabel('PC1')
    ax4.set_ylabel('PC3' if X_pca.shape[1] > 2 else 'PC2')
    ax4.set_title('PCA: PC1 vs PC3')
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    # 5. Sample means correlation
    ax5 = axes[1, 1]
    # Calculate correlation between sample mean expressions
    sample_mean_data = []
    sample_names = []
    for sample in ['a1', 'b1', 'c1', 'd1']:
        mask = sample_ids == sample
        if np.sum(mask) > 0:
            sample_mean_data.append(np.mean(expressions[mask], axis=0))
            sample_names.append(sample)
    
    if len(sample_mean_data) > 0:
        corr_matrix = np.corrcoef(sample_mean_data)
        im = ax5.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)
        ax5.set_xticks(range(len(sample_names)))
        ax5.set_yticks(range(len(sample_names)))
        ax5.set_xticklabels(sample_names)
        ax5.set_yticklabels(sample_names)
        ax5.set_title('Sample Mean Expression Correlation')
        
        # Add correlation values
        for i in range(len(sample_names)):
            for j in range(len(sample_names)):
                text = ax5.text(j, i, f'{corr_matrix[i, j]:.3f}',
                               ha="center", va="center", color="black", fontsize=10)
        plt.colorbar(im, ax=ax5)
    
    # 6. Top discriminative genes
    ax6 = axes[1, 2]
    # Calculate fold change between exercise and control
    control_mean = np.mean(expressions[control_mask], axis=0)
    exercise_mean = np.mean(expressions[exercise_mask], axis=0)
    fold_change = np.log2((exercise_mean + 1) / (control_mean + 1))
    
    top_up_idx = np.argsort(fold_change)[-10:]  # Top 10 upregulated
    top_down_idx = np.argsort(fold_change)[:10]  # Top 10 downregulated
    
    y_pos = np.arange(20)
    top_genes = [genes[i] for i in top_down_idx] + [genes[i] for i in top_up_idx]
    fold_changes = list(fold_change[top_down_idx]) + list(fold_change[top_up_idx])
    colors = ['blue'] * 10 + ['red'] * 10
    
    ax6.barh(y_pos, fold_changes, color=colors, alpha=0.7)
    ax6.set_yticks(y_pos)
    ax6.set_yticklabels([gene[:10] + '...' if len(gene) > 10 else gene for gene in top_genes], fontsize=8)
    ax6.set_xlabel('Log2 Fold Change (Exercise/Control)')
    ax6.set_title('Top Discriminative Genes')
    ax6.grid(axis='x', alpha=0.3)
    ax6.axvline(0, color='black', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/data_leakage_diagnostics.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"💾 Saved diagnostic plots: {output_dir}/data_leakage_diagnostics.png")

def main():
    """Main diagnostic analysis."""
    print("🔍 DATA LEAKAGE INVESTIGATION")
    print("=" * 80)
    
    # Load data
    sample_data, sample_metadata = load_sample_data()
    
    # Check metadata for leakage
    leakage_issues = analyze_metadata_leakage(sample_data, sample_metadata)
    
    # Analyze gene expression patterns
    expressions, labels, sample_ids, genes = analyze_gene_expression_patterns(sample_data)
    
    # Check separability
    X_pca, separability_scores = analyze_sample_separability(expressions, labels, sample_ids, genes)
    
    # Check variation patterns
    var_ratio = check_within_sample_vs_between_sample_variation(sample_data, genes)
    
    # Create diagnostic plots
    create_diagnostic_plots(expressions, labels, sample_ids, X_pca, genes)
    
    # Summary report
    print("\n" + "="*80)
    print("🎯 DATA LEAKAGE INVESTIGATION SUMMARY")
    print("="*80)
    
    print(f"\n📋 METADATA ISSUES:")
    if leakage_issues:
        for issue in leakage_issues:
            print(f"  ❌ {issue}")
    else:
        print("  ✅ No obvious metadata leakage detected")
    
    print(f"\n📈 SEPARABILITY ANALYSIS:")
    max_t_stat = max(score[1] for score in separability_scores)
    if max_t_stat > 100:
        print(f"  ❌ EXTREME separability (t-stat: {max_t_stat:.2f}) - likely data leakage")
    elif max_t_stat > 20:
        print(f"  ⚠️ Very high separability (t-stat: {max_t_stat:.2f}) - investigate further")
    else:
        print(f"  ✅ Reasonable separability (t-stat: {max_t_stat:.2f})")
    
    print(f"\n📊 VARIATION ANALYSIS:")
    avg_ratio = np.mean(var_ratio)
    if avg_ratio > 10:
        print(f"  ❌ Extreme between-sample variation (ratio: {avg_ratio:.2f}) - strong batch effects")
    elif avg_ratio > 5:
        print(f"  ⚠️ High between-sample variation (ratio: {avg_ratio:.2f}) - possible batch effects")
    else:
        print(f"  ✅ Reasonable variation pattern (ratio: {avg_ratio:.2f})")
    
    print(f"\n💡 RECOMMENDATIONS:")
    if max_t_stat > 50 or avg_ratio > 10:
        print("  1. Use cross-sample validation (train on a1,b1 -> test on c1,d1)")
        print("  2. Check for technical batch effects in sample processing")
        print("  3. Investigate if perfect separation is biologically plausible")
    elif max_t_stat > 20 or avg_ratio > 5:
        print("  1. Apply more stringent batch correction")
        print("  2. Use bootstrap validation to confirm results")
    else:
        print("  1. Results appear legitimate - strong biological signal")
        print("  2. Consider validating with independent dataset")
    
    print(f"\n📁 Diagnostic plots saved to: results/data_leakage_diagnostics.png")

if __name__ == "__main__":
    main()