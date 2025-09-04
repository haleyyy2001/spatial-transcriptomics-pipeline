#!/usr/bin/env python3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scanpy as sc
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.sparse import issparse
import warnings
warnings.filterwarnings('ignore')

def create_pca_batch_correction_plots():
    """
    Create PCA plots before and after batch correction to verify 
    that samples cluster by biological condition rather than batch effects.
    """
    
    # Load data
    data_path = Path("/Users/haley/code/bioinfo/mini_result/4_model_revised")
    samples = ['a1', 'b1', 'c1', 'd1']
    
    sample_info = {
        'a1': {'condition': 'Control', 'batch': 'Batch_1', 'color': 'lightblue'},
        'b1': {'condition': 'Control', 'batch': 'Batch_2', 'color': 'darkblue'}, 
        'c1': {'condition': 'Exercise', 'batch': 'Batch_1', 'color': 'lightcoral'},
        'd1': {'condition': 'Exercise', 'batch': 'Batch_2', 'color': 'darkred'}
    }
    
    print("Loading spatial transcriptomics data...")
    
    # First pass: collect all gene sets to find intersection
    all_gene_sets = []
    all_adata = {}
    
    for sample_id in samples:
        sample_path = data_path / sample_id
        h5ad_files = list(sample_path.glob("*.h5ad"))
        adata = sc.read_h5ad(h5ad_files[0])
        all_adata[sample_id] = adata
        
        # Use raw data
        if adata.raw is not None:
            genes = set(adata.raw.var.index.tolist())
        else:
            genes = set(adata.var.index.tolist())
        
        all_gene_sets.append(genes)
        print(f"  {sample_id}: {adata.shape[0]} spots, {len(genes)} genes")
    
    # Find common genes across all samples
    common_genes = all_gene_sets[0]
    for gene_set in all_gene_sets[1:]:
        common_genes = common_genes.intersection(gene_set)
    
    common_genes = sorted(list(common_genes))
    print(f"\nCommon genes across all samples: {len(common_genes)}")
    
    # Second pass: extract data for common genes only
    all_data = []
    all_labels_condition = []
    all_labels_batch = []
    all_sample_ids = []
    
    for sample_id in samples:
        adata = all_adata[sample_id]
        
        # Use raw data
        if adata.raw is not None:
            X_sample = adata.raw.X
            genes = adata.raw.var.index.tolist()
        else:
            X_sample = adata.X
            genes = adata.var.index.tolist()
        
        # Convert to dense
        if issparse(X_sample):
            X_sample = X_sample.toarray()
        
        # Extract only common genes
        gene_indices = [genes.index(gene) for gene in common_genes if gene in genes]
        X_sample_common = X_sample[:, gene_indices]
        
        all_data.append(X_sample_common)
        
        # Create labels
        n_spots = X_sample_common.shape[0]
        all_labels_condition.extend([sample_info[sample_id]['condition']] * n_spots)
        all_labels_batch.extend([sample_info[sample_id]['batch']] * n_spots)
        all_sample_ids.extend([sample_id] * n_spots)
        
        print(f"  {sample_id} filtered: {n_spots} spots, {X_sample_common.shape[1]} genes")
    
    # Combine all data (now with same number of genes)
    X_combined = np.vstack(all_data)
    labels_condition = np.array(all_labels_condition)
    labels_batch = np.array(all_labels_batch)
    sample_ids = np.array(all_sample_ids)
    
    print(f"\nCombined data shape: {X_combined.shape}")
    print(f"Conditions: {np.unique(labels_condition)}")
    print(f"Batches: {np.unique(labels_batch)}")
    
    # Filter genes with sufficient variation
    gene_variances = np.var(X_combined, axis=0)
    high_var_mask = gene_variances > np.percentile(gene_variances, 75)  # Top 25% most variable
    X_filtered = X_combined[:, high_var_mask]
    filtered_genes = [common_genes[i] for i in range(len(common_genes)) if high_var_mask[i]]
    
    print(f"Using {X_filtered.shape[1]} high-variance genes for PCA")
    
    # Apply batch correction (same as your code)
    def apply_batch_correction(X, samples):
        """Apply robust scaling per sample."""
        X_corrected = X.copy()
        
        for sample in np.unique(samples):
            mask = samples == sample
            sample_data = X_corrected[mask]
            
            # Robust scaling using median and MAD
            median_vals = np.median(sample_data, axis=0, keepdims=True)
            mad_vals = np.median(np.abs(sample_data - median_vals), axis=0, keepdims=True)
            mad_vals = np.where(mad_vals < 1e-8, 1.0, mad_vals)
            
            X_corrected[mask] = (sample_data - median_vals) / (1.4826 * mad_vals)
        
        return X_corrected
    
    # Before batch correction: apply basic scaling
    scaler = StandardScaler()
    X_before = scaler.fit_transform(X_filtered)
    
    # After batch correction
    X_after = apply_batch_correction(X_filtered, sample_ids)
    
    # Perform PCA
    pca = PCA(n_components=50)
    
    # PCA before batch correction
    X_pca_before = pca.fit_transform(X_before)
    explained_var_before = pca.explained_variance_ratio_
    
    # PCA after batch correction  
    X_pca_after = pca.fit_transform(X_after)
    explained_var_after = pca.explained_variance_ratio_
    
    # Create comprehensive plots
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    
    # Plot 1: PCA before batch correction - colored by condition
    ax1 = axes[0, 0]
    for sample_id in samples:
        mask = sample_ids == sample_id
        info = sample_info[sample_id]
        ax1.scatter(X_pca_before[mask, 0], X_pca_before[mask, 1], 
                   c=info['color'], label=f"{sample_id} ({info['condition']})", 
                   alpha=0.6, s=20)
    
    ax1.set_xlabel(f'PC1 ({explained_var_before[0]:.1%} variance)')
    ax1.set_ylabel(f'PC2 ({explained_var_before[1]:.1%} variance)')
    ax1.set_title('Before Batch Correction\n(Colored by Condition)', fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: PCA before batch correction - colored by batch
    ax2 = axes[0, 1]
    batch_colors = {'Batch_1': 'orange', 'Batch_2': 'purple'}
    for batch in ['Batch_1', 'Batch_2']:
        mask = labels_batch == batch
        ax2.scatter(X_pca_before[mask, 0], X_pca_before[mask, 1], 
                   c=batch_colors[batch], label=batch, alpha=0.6, s=20)
    
    ax2.set_xlabel(f'PC1 ({explained_var_before[0]:.1%} variance)')
    ax2.set_ylabel(f'PC2 ({explained_var_before[1]:.1%} variance)')
    ax2.set_title('Before Batch Correction\n(Colored by Batch)', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Variance explained before
    ax3 = axes[0, 2]
    ax3.plot(range(1, 11), explained_var_before[:10] * 100, 'o-', color='red', linewidth=2)
    ax3.set_xlabel('Principal Component')
    ax3.set_ylabel('Variance Explained (%)')
    ax3.set_title('Variance Explained\n(Before Correction)', fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: PCA after batch correction - colored by condition
    ax4 = axes[1, 0]
    for sample_id in samples:
        mask = sample_ids == sample_id
        info = sample_info[sample_id]
        ax4.scatter(X_pca_after[mask, 0], X_pca_after[mask, 1], 
                   c=info['color'], label=f"{sample_id} ({info['condition']})", 
                   alpha=0.6, s=20)
    
    ax4.set_xlabel(f'PC1 ({explained_var_after[0]:.1%} variance)')
    ax4.set_ylabel(f'PC2 ({explained_var_after[1]:.1%} variance)')
    ax4.set_title('After Batch Correction\n(Colored by Condition)', fontweight='bold')
    ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax4.grid(True, alpha=0.3)
    
    # Plot 5: PCA after batch correction - colored by batch
    ax5 = axes[1, 1]
    for batch in ['Batch_1', 'Batch_2']:
        mask = labels_batch == batch
        ax5.scatter(X_pca_after[mask, 0], X_pca_after[mask, 1], 
                   c=batch_colors[batch], label=batch, alpha=0.6, s=20)
    
    ax5.set_xlabel(f'PC1 ({explained_var_after[0]:.1%} variance)')
    ax5.set_ylabel(f'PC2 ({explained_var_after[1]:.1%} variance)')
    ax5.set_title('After Batch Correction\n(Colored by Batch)', fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Plot 6: Variance explained after
    ax6 = axes[1, 2]
    ax6.plot(range(1, 11), explained_var_after[:10] * 100, 'o-', color='blue', linewidth=2)
    ax6.set_xlabel('Principal Component')
    ax6.set_ylabel('Variance Explained (%)')
    ax6.set_title('Variance Explained\n(After Correction)', fontweight='bold')
    ax6.grid(True, alpha=0.3)
    
    plt.suptitle('PCA Analysis: Batch Correction Effectiveness', 
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    # Calculate and print batch effect metrics
    print("\n" + "="*60)
    print("BATCH CORRECTION ANALYSIS")
    print("="*60)
    
    # Calculate separation metrics
    def calculate_separation_metrics(X_pca, labels_condition, labels_batch):
        """Calculate how well conditions vs batches separate in PCA space."""
        
        # Distance between condition centroids
        control_mask = labels_condition == 'Control'
        exercise_mask = labels_condition == 'Exercise'
        
        control_centroid = np.mean(X_pca[control_mask, :2], axis=0)
        exercise_centroid = np.mean(X_pca[exercise_mask, :2], axis=0)
        condition_distance = np.linalg.norm(control_centroid - exercise_centroid)
        
        # Distance between batch centroids
        batch1_mask = labels_batch == 'Batch_1'
        batch2_mask = labels_batch == 'Batch_2'
        
        batch1_centroid = np.mean(X_pca[batch1_mask, :2], axis=0)
        batch2_centroid = np.mean(X_pca[batch2_mask, :2], axis=0)
        batch_distance = np.linalg.norm(batch1_centroid - batch2_centroid)
        
        return condition_distance, batch_distance
    
    # Before correction
    cond_dist_before, batch_dist_before = calculate_separation_metrics(
        X_pca_before, labels_condition, labels_batch)
    
    # After correction
    cond_dist_after, batch_dist_after = calculate_separation_metrics(
        X_pca_after, labels_condition, labels_batch)
    
    print("CENTROID DISTANCES (PC1-PC2 space):")
    print(f"  Before correction:")
    print(f"    Control vs Exercise:  {cond_dist_before:.3f}")
    print(f"    Batch 1 vs Batch 2:   {batch_dist_before:.3f}")
    print(f"    Condition/Batch ratio: {cond_dist_before/batch_dist_before:.2f}")
    
    print(f"  After correction:")
    print(f"    Control vs Exercise:  {cond_dist_after:.3f}")
    print(f"    Batch 1 vs Batch 2:   {batch_dist_after:.3f}")
    print(f"    Condition/Batch ratio: {cond_dist_after/batch_dist_after:.2f}")
    
    print(f"\nBATCH CORRECTION EFFECTIVENESS:")
    batch_reduction = (batch_dist_before - batch_dist_after) / batch_dist_before * 100
    condition_preservation = (cond_dist_after / cond_dist_before) * 100
    
    print(f"  Batch effect reduction:     {batch_reduction:+.1f}%")
    print(f"  Condition signal preserved: {condition_preservation:.1f}%")
    
    # Interpretation
    print(f"\nINTERPRETation:")
    if condition_preservation > 90 and batch_reduction > 0:
        print("  ✓ Batch correction successful:")
        print("    - Biological signal preserved")
        print("    - Batch effects reduced")
    elif condition_preservation > 70:
        print("  ~ Batch correction partially successful:")
        print("    - Some biological signal preserved")
        print("    - Some batch effect reduction")
    else:
        print("  ✗ Batch correction may have issues:")
        print("    - Biological signal may be affected")
        print("    - Check batch correction parameters")
    
    # Calculate within-condition vs between-condition distances
    print(f"\nCLUSTERING ANALYSIS:")
    
    def calculate_within_between_distances(X_pca, labels):
        """Calculate within-group vs between-group distances."""
        unique_labels = np.unique(labels)
        
        # Within-group distances
        within_distances = []
        for label in unique_labels:
            mask = labels == label
            group_data = X_pca[mask, :2]
            if len(group_data) > 1:
                centroid = np.mean(group_data, axis=0)
                distances = [np.linalg.norm(point - centroid) for point in group_data]
                within_distances.extend(distances)
        
        # Between-group distances
        between_distances = []
        for i, label1 in enumerate(unique_labels):
            for j, label2 in enumerate(unique_labels):
                if i < j:
                    mask1 = labels == label1
                    mask2 = labels == label2
                    
                    data1 = X_pca[mask1, :2]
                    data2 = X_pca[mask2, :2]
                    
                    for point1 in data1:
                        for point2 in data2:
                            between_distances.append(np.linalg.norm(point1 - point2))
        
        return np.mean(within_distances), np.mean(between_distances)
    
    # Before correction
    within_cond_before, between_cond_before = calculate_within_between_distances(
        X_pca_before, labels_condition)
    within_batch_before, between_batch_before = calculate_within_between_distances(
        X_pca_before, labels_batch)
    
    # After correction
    within_cond_after, between_cond_after = calculate_within_between_distances(
        X_pca_after, labels_condition)
    within_batch_after, between_batch_after = calculate_within_between_distances(
        X_pca_after, labels_batch)
    
    print(f"  Condition clustering (before): {between_cond_before/within_cond_before:.2f}")
    print(f"  Condition clustering (after):  {between_cond_after/within_cond_after:.2f}")
    print(f"  Batch clustering (before):     {between_batch_before/within_batch_before:.2f}")
    print(f"  Batch clustering (after):      {between_batch_after/within_batch_after:.2f}")
    
    # Higher ratio = better separation
    if (between_cond_after/within_cond_after) > (between_batch_after/within_batch_after):
        print("  ✓ Data clusters more by CONDITION than by batch")
    else:
        print("  ⚠ Data still shows batch clustering")
    
    # Save plot
    output_file = Path("/Users/haley/code/bioinfo/R9_difference/exercise_biomarker_discovery/pca_batch_correction_analysis.png")
    output_file.parent.mkdir(exist_ok=True, parents=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nPCA plots saved: {output_file}")
    
    plt.show()
    
    return X_pca_before, X_pca_after, labels_condition, labels_batch

def create_sample_mean_pca():
    """
    Alternative approach: Calculate mean expression per sample, then PCA.
    This shows if samples cluster properly by condition vs batch.
    """
    
    print("\n" + "="*60)
    print("SAMPLE-LEVEL PCA ANALYSIS")
    print("="*60)
    
    data_path = Path("/Users/haley/code/bioinfo/mini_result/4_model_revised")
    samples = ['a1', 'b1', 'c1', 'd1']
    
    sample_info = {
        'a1': {'condition': 'Control', 'batch': 'Batch_1'},
        'b1': {'condition': 'Control', 'batch': 'Batch_2'}, 
        'c1': {'condition': 'Exercise', 'batch': 'Batch_1'},
        'd1': {'condition': 'Exercise', 'batch': 'Batch_2'}
    }
    
    # First pass: find common genes
    all_gene_sets = []
    all_adata = {}
    
    for sample_id in samples:
        sample_path = data_path / sample_id
        h5ad_files = list(sample_path.glob("*.h5ad"))
        adata = sc.read_h5ad(h5ad_files[0])
        all_adata[sample_id] = adata
        
        # Use raw data
        if adata.raw is not None:
            genes = set(adata.raw.var.index.tolist())
        else:
            genes = set(adata.var.index.tolist())
        
        all_gene_sets.append(genes)
    
    # Find common genes
    common_genes = all_gene_sets[0]
    for gene_set in all_gene_sets[1:]:
        common_genes = common_genes.intersection(gene_set)
    
    common_genes = sorted(list(common_genes))
    print(f"Common genes for sample-level analysis: {len(common_genes)}")
    
    # Calculate mean expression per sample for common genes only
    sample_means = []
    sample_labels = []
    
    for sample_id in samples:
        adata = all_adata[sample_id]
        
        # Use raw data
        if adata.raw is not None:
            X_sample = adata.raw.X
            genes = adata.raw.var.index.tolist()
        else:
            X_sample = adata.X
            genes = adata.var.index.tolist()
        
        # Convert to dense
        if issparse(X_sample):
            X_sample = X_sample.toarray()
        
        # Extract only common genes
        gene_indices = [genes.index(gene) for gene in common_genes if gene in genes]
        X_sample_common = X_sample[:, gene_indices]
        
        mean_expression = np.mean(X_sample_common, axis=0)
        sample_means.append(mean_expression)
        sample_labels.append(sample_id)
    
    # Convert to DataFrame
    sample_means = np.array(sample_means)
    print(f"Sample mean expression matrix: {sample_means.shape}")
    
    # Apply batch correction at sample level
    def apply_batch_correction_samples(X, sample_ids):
        """Apply robust scaling per sample."""
        X_corrected = X.copy()
        
        for i, sample_id in enumerate(sample_ids):
            sample_data = X_corrected[i:i+1, :]  # Single sample
            
            # Robust scaling
            median_vals = np.median(sample_data, axis=0, keepdims=True)
            mad_vals = np.median(np.abs(sample_data - median_vals), axis=0, keepdims=True)
            mad_vals = np.where(mad_vals < 1e-8, 1.0, mad_vals)
            
            X_corrected[i:i+1, :] = (sample_data - median_vals) / (1.4826 * mad_vals)
        
        return X_corrected
    
    # Before and after batch correction
    sample_means_before = StandardScaler().fit_transform(sample_means)
    sample_means_after = apply_batch_correction_samples(sample_means, sample_labels)
    
    # PCA on sample means
    pca_samples = PCA(n_components=4)
    
    pca_before = pca_samples.fit_transform(sample_means_before)
    explained_var_before = pca_samples.explained_variance_ratio_
    
    pca_after = pca_samples.fit_transform(sample_means_after)
    explained_var_after = pca_samples.explained_variance_ratio_
    
    # Plot sample-level PCA
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Before correction
    ax1 = axes[0]
    for i, sample_id in enumerate(sample_labels):
        info = sample_info[sample_id]
        condition_color = 'blue' if info['condition'] == 'Control' else 'red'
        batch_marker = 'o' if info['batch'] == 'Batch_1' else 's'
        
        ax1.scatter(pca_before[i, 0], pca_before[i, 1], 
                   c=condition_color, marker=batch_marker, s=200, 
                   edgecolors='black', linewidth=2,
                   label=f"{sample_id} ({info['condition']}, {info['batch']})")
    
    ax1.set_xlabel(f'PC1 ({explained_var_before[0]:.1%})')
    ax1.set_ylabel(f'PC2 ({explained_var_before[1]:.1%})')
    ax1.set_title('Sample PCA - Before Correction\n(Circle=Batch1, Square=Batch2)', fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # After correction
    ax2 = axes[1]
    for i, sample_id in enumerate(sample_labels):
        info = sample_info[sample_id]
        condition_color = 'blue' if info['condition'] == 'Control' else 'red'
        batch_marker = 'o' if info['batch'] == 'Batch_1' else 's'
        
        ax2.scatter(pca_after[i, 0], pca_after[i, 1], 
                   c=condition_color, marker=batch_marker, s=200, 
                   edgecolors='black', linewidth=2,
                   label=f"{sample_id} ({info['condition']}, {info['batch']})")
    
    ax2.set_xlabel(f'PC1 ({explained_var_after[0]:.1%})')
    ax2.set_ylabel(f'PC2 ({explained_var_after[1]:.1%})')
    ax2.set_title('Sample PCA - After Correction\n(Circle=Batch1, Square=Batch2)', fontweight='bold')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Calculate sample distances
    print("SAMPLE-LEVEL DISTANCES:")
    
    def sample_distance_analysis(pca_data, sample_labels):
        """Analyze distances between samples."""
        
        # Control samples (a1, b1)
        control_samples = ['a1', 'b1']
        exercise_samples = ['c1', 'd1']
        
        control_indices = [sample_labels.index(s) for s in control_samples]
        exercise_indices = [sample_labels.index(s) for s in exercise_samples]
        
        # Distance between control samples
        control_dist = np.linalg.norm(pca_data[control_indices[0], :2] - pca_data[control_indices[1], :2])
        
        # Distance between exercise samples  
        exercise_dist = np.linalg.norm(pca_data[exercise_indices[0], :2] - pca_data[exercise_indices[1], :2])
        
        # Distance between conditions (average)
        control_center = np.mean(pca_data[control_indices, :2], axis=0)
        exercise_center = np.mean(pca_data[exercise_indices, :2], axis=0)
        condition_dist = np.linalg.norm(control_center - exercise_center)
        
        return control_dist, exercise_dist, condition_dist
    
    ctrl_before, ex_before, cond_before = sample_distance_analysis(pca_before, sample_labels)
    ctrl_after, ex_after, cond_after = sample_distance_analysis(pca_after, sample_labels)
    
    print(f"  Before correction:")
    print(f"    Control samples distance:   {ctrl_before:.3f}")
    print(f"    Exercise samples distance:  {ex_before:.3f}")
    print(f"    Condition separation:       {cond_before:.3f}")
    
    print(f"  After correction:")
    print(f"    Control samples distance:   {ctrl_after:.3f}")
    print(f"    Exercise samples distance:  {ex_after:.3f}")
    print(f"    Condition separation:       {cond_after:.3f}")
    
    # Assessment
    print(f"\nASSESSMENT:")
    if cond_after > max(ctrl_after, ex_after):
        print("  ✓ Condition separation > within-condition distances")
        print("  ✓ Samples cluster by biological condition")
    else:
        print("  ⚠ Limited separation between conditions")
        print("  ⚠ May need stronger batch correction")
    
    # Save sample-level plot
    output_file = Path("/Users/haley/code/bioinfo/R9_difference/exercise_biomarker_discovery/pca_sample_level.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Sample-level PCA saved: {output_file}")
    
    plt.show()

if __name__ == "__main__":
    # Run spot-level analysis
    X_before, X_after, conditions, batches = create_pca_batch_correction_plots()
    
    # Run sample-level analysis
    create_sample_mean_pca()