#!/usr/bin/env python3
"""
BIOMARKER DISCOVERY: EXERCISE RESPONSE IN SPATIAL TRANSCRIPTOMICS
Focus on feature importance with all 4 mice - No train/test splits

STRATEGY: With n=4, we prioritize biomarker discovery over predictive performance
- Train all models on complete dataset (4 mice)
- Extract top 30 genes from 4 different methods
- Look for consensus genes across methods
- Generate biological hypotheses rather than predictive models

METHODS: SVC, Random Forest, XGBoost, Logistic Regression
"""

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy import stats
from scipy.sparse import issparse
from pathlib import Path
import warnings
import logging
from typing import Dict, List, Tuple, Optional, Union
import json
from datetime import datetime
import platform
import gc

# Machine Learning imports
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
import xgboost as xgb

# GPU Support Detection
try:
    import torch
    if torch.backends.mps.is_available() and platform.system() == 'Darwin':
        DEVICE = torch.device('mps')
        USE_GPU = True
        GPU_TYPE = 'Metal (MPS)'
    elif torch.cuda.is_available():
        DEVICE = torch.device('cuda')
        USE_GPU = True
        GPU_TYPE = 'CUDA'
    else:
        DEVICE = torch.device('cpu')
        USE_GPU = False
        GPU_TYPE = 'CPU'
except ImportError:
    DEVICE = None
    USE_GPU = False
    GPU_TYPE = 'CPU (PyTorch not available)'

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

# Statistics
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings('ignore')

class ExerciseBiomarkerDiscovery:
    """
    Biomarker discovery pipeline for exercise response with small sample sizes.
    Focuses on feature importance rather than predictive performance.
    """
    
    def __init__(self, output_dir: str = "./exercise_biomarker_discovery"):
        """Initialize biomarker discovery analyzer."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        # Set up logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.output_dir / 'analysis.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        # GPU Setup
        self.use_gpu = USE_GPU
        self.device = DEVICE
        self.gpu_type = GPU_TYPE
        
        self.logger.info(f"Biomarker Discovery Analyzer initialized")
        self.logger.info(f"GPU Setup: {self.gpu_type}")
        self.logger.info(f"Output: {self.output_dir}")
        
        # Initialize data containers
        self.sample_data = {}
        self.X = None
        self.y = None
        self.samples = None
        self.genes = None
        
        # Feature selection parameters - USE ALL GENES
        self.max_features = None  # No limit, use all genes
        self.top_genes_per_method = 30
        
        # Results storage
        self.results = {
            'metadata': {
                'timestamp': datetime.now().isoformat(),
                'analysis_type': 'biomarker_discovery_exercise_response',
                'gpu_enabled': self.use_gpu,
                'gpu_type': self.gpu_type,
                'strategy': 'train_on_all_samples',
                'sample_size': 4,
                'top_genes_per_method': self.top_genes_per_method
            }
        }
        
        self.logger.info("Strategy: Biomarker discovery using all 4 mice")
    
    def load_spatial_data(self, base_path: str) -> bool:
        """Load spatial transcriptomics data."""
        self.logger.info(f"Loading spatial transcriptomics data from {base_path}")
        
        base_path = Path(base_path)
        if not base_path.exists():
            self.logger.error(f"Base path does not exist: {base_path}")
            return False
        
        # Define expected samples and conditions
        sample_info = {
            'a1': {'condition': 'control', 'batch': 1},
            'b1': {'condition': 'control', 'batch': 2}, 
            'c1': {'condition': 'exercise', 'batch': 1},
            'd1': {'condition': 'exercise', 'batch': 2}
        }
        
        loaded_samples = 0
        
        for sample_id, info in sample_info.items():
            sample_path = base_path / sample_id / f"{sample_id}_clustered_liver_optimized.h5ad"
            
            try:
                if not sample_path.exists():
                    self.logger.warning(f"Sample file not found: {sample_path}")
                    continue
                
                self.logger.info(f"  Loading {sample_id} ({info['condition']})...")
                adata = sc.read_h5ad(sample_path)
                
                # Add metadata
                adata.obs['condition'] = info['condition']
                adata.obs['batch'] = info['batch']
                adata.obs['sample_id'] = sample_id
                
                # Use raw data if available
                if adata.raw is not None:
                    self.logger.info(f"    Using raw expression data")
                    adata_to_use = sc.AnnData(X=adata.raw.X.copy(), 
                                            obs=adata.obs.copy(), 
                                            var=adata.raw.var.copy())
                else:
                    adata_to_use = adata
                    self.logger.info(f"    Using processed data")
                
                self.sample_data[sample_id] = adata_to_use
                loaded_samples += 1
                
                self.logger.info(f"    ✓ {sample_id}: {adata_to_use.n_obs} spots, "
                               f"{adata_to_use.n_vars} genes")
                
            except Exception as e:
                self.logger.error(f"Failed to load {sample_id}: {str(e)}")
                continue
        
        if loaded_samples < 4:
            self.logger.error(f"Only loaded {loaded_samples}/4 samples. "
                            f"Need all samples for biomarker discovery.")
            return False
        
        self.logger.info(f"Successfully loaded {loaded_samples}/4 samples")
        return True
    
    def prepare_expression_matrix(self, 
                                min_spots_per_gene: int = 20,
                                min_expression_level: float = 0.1,
                                variance_threshold: float = 0.01) -> bool:
        """Prepare gene expression matrix with intelligent feature selection."""
        
        self.logger.info("Preparing expression matrix for biomarker discovery...")
        
        if not self.sample_data:
            self.logger.error("No sample data loaded. Call load_spatial_data() first.")
            return False
        
        # Find common genes across all samples
        gene_sets_per_sample = [set(map(str, adata.var_names)) 
                               for adata in self.sample_data.values()]
        common_genes = set.intersection(*gene_sets_per_sample)
        self.logger.info(f"  Common genes across samples: {len(common_genes)}")
        
        # Quality filter genes
        self.logger.info("  Applying quality filters...")
        
        genes_to_use = []
        for gene in common_genes:
            total_expressing_spots = 0
            total_expression = 0
            total_spots = 0
            expression_values = []
            
            for adata in self.sample_data.values():
                gene_idx = list(map(str, adata.var_names)).index(gene)
                expr_vector = self._to_dense(adata.X[:, gene_idx])
                
                expressing_spots = np.sum(expr_vector > 0)
                total_expressing_spots += expressing_spots
                total_expression += np.sum(expr_vector)
                total_spots += len(expr_vector)
                expression_values.extend(expr_vector)
            
            mean_expression = total_expression / total_spots
            variance = np.var(expression_values)
            
            # Quality criteria
            meets_expression = (total_expressing_spots >= min_spots_per_gene and 
                              mean_expression >= min_expression_level)
            meets_variance = variance >= variance_threshold
            
            if meets_expression and meets_variance:
                genes_to_use.append(gene)
        
        self.logger.info(f"  Quality filtered genes: {len(genes_to_use)}")
        
        # Build expression matrix
        X_list = []
        y_list = []
        sample_list = []
        
        for sample_id, adata in self.sample_data.items():
            self.logger.info(f"  Processing {sample_id}...")
            
            # Get gene indices
            gene_names = list(map(str, adata.var_names))
            gene_indices = [gene_names.index(g) for g in genes_to_use if g in gene_names]
            
            # Extract expression matrix
            X_sample = self._to_dense(adata.X[:, gene_indices])
            X_list.append(X_sample)
            
            # Labels: control=0, exercise=1
            condition = adata.obs['condition'].iloc[0]
            label = 0 if condition == 'control' else 1
            y_list.extend([label] * adata.n_obs)
            sample_list.extend([sample_id] * adata.n_obs)
            
        # Combine all samples
        X_combined = np.vstack(X_list)
        y_combined = np.array(y_list)
        samples_combined = np.array(sample_list)
        
        # Feature selection if specified (skip if max_features is None)
        if self.max_features is not None and len(genes_to_use) > self.max_features:
            self.logger.info(f"  Applying feature selection: {len(genes_to_use)} -> {self.max_features}")
            selected_genes, selected_indices = self._feature_selection(
                X_combined, y_combined, genes_to_use, self.max_features
            )
            self.X = X_combined[:, selected_indices]
            self.genes = selected_genes
        else:
            self.logger.info(f"  Using ALL {len(genes_to_use)} genes (no feature selection)")
            self.X = X_combined
            self.genes = genes_to_use
        
        self.y = y_combined
        self.samples = samples_combined
        
        # Apply batch correction
        self.X = self._apply_batch_correction(self.X, self.samples)
        
        # Store data quality metrics
        self.results['data_quality'] = {
            'n_spots_total': len(self.y),
            'n_genes_initial': len(common_genes),
            'n_genes_final': len(self.genes),
            'n_control_spots': np.sum(self.y == 0),
            'n_exercise_spots': np.sum(self.y == 1),
            'samples': list(np.unique(self.samples))
        }
        
        self.logger.info(f"  Final expression matrix: {self.X.shape}")
        self.logger.info(f"  Control spots: {np.sum(self.y == 0)}, Exercise spots: {np.sum(self.y == 1)}")
        
        return True
    
    def _feature_selection(self, X: np.ndarray, y: np.ndarray, 
                         gene_names: List[str], n_features: int) -> Tuple[List[str], np.ndarray]:
        """Feature selection using F-test."""
        
        # Remove low-variance genes
        variance_selector = VarianceThreshold(threshold=0.01)
        X_var_filtered = variance_selector.fit_transform(X)
        var_mask = variance_selector.get_support()
        genes_after_variance = [gene_names[i] for i in range(len(gene_names)) if var_mask[i]]
        
        if len(genes_after_variance) <= n_features:
            selected_indices = np.where(var_mask)[0]
            return genes_after_variance, selected_indices
        
        # F-test selection
        selector = SelectKBest(score_func=f_classif, k=n_features)
        selector.fit(X_var_filtered, y)
        
        selected_mask = selector.get_support()
        selected_genes = [genes_after_variance[i] for i in range(len(genes_after_variance)) if selected_mask[i]]
        
        # Map back to original indices
        var_indices = np.where(var_mask)[0]
        selected_var_indices = var_indices[selected_mask]
        
        return selected_genes, selected_var_indices
    
    def _to_dense(self, matrix):
        """Convert sparse matrix to dense efficiently."""
        if issparse(matrix):
            return matrix.toarray()
        return np.asarray(matrix)
    
    def _apply_batch_correction(self, X: np.ndarray, samples: np.ndarray) -> np.ndarray:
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
    
    def train_all_models_for_biomarkers(self) -> Dict:
        """
        Train all 4 methods on complete dataset and extract feature importance.
        Methods: Logistic Regression, Random Forest, XGBoost, SVM
        """
        
        self.logger.info("Training all models on complete dataset for biomarker discovery...")
        
        # Prepare models
        models = {
            'LogisticRegression': LogisticRegression(
                penalty='l1', 
                solver='liblinear', 
                C=1.0, 
                random_state=42,
                max_iter=1000
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42,
                n_jobs=-1
            ),
            'XGBoost': xgb.XGBClassifier(
                max_depth=4,
                learning_rate=0.1,
                n_estimators=200,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=0.1,
                random_state=42,
                verbosity=0
            ),
            'SVC': SVC(
                kernel='linear',
                C=1.0,
                random_state=42
            )
        }
        
        biomarker_results = {}
        
        for model_name, model in models.items():
            self.logger.info(f"  Training {model_name}...")
            
            try:
                # Train on full dataset
                model.fit(self.X, self.y)
                
                # Get accuracy on training data (for reference only)
                y_pred = model.predict(self.X)
                train_accuracy = accuracy_score(self.y, y_pred)
                
                # Extract feature importance
                feature_importance = self._extract_feature_importance(model, model_name)
                
                if feature_importance is not None:
                    # Create feature importance dataframe
                    feature_df = pd.DataFrame({
                        'gene': self.genes,
                        'importance': feature_importance,
                        'abs_importance': np.abs(feature_importance)
                    }).sort_values('abs_importance', ascending=False).reset_index(drop=True)
                    
                    feature_df['rank'] = range(1, len(feature_df) + 1)
                    
                    # Get top genes
                    top_genes = feature_df.head(self.top_genes_per_method)
                    
                    biomarker_results[model_name] = {
                        'train_accuracy': train_accuracy,
                        'feature_table': feature_df,
                        'top_genes': top_genes['gene'].tolist(),
                        'top_importances': top_genes['importance'].tolist(),
                        'top_abs_importances': top_genes['abs_importance'].tolist(),
                        'model_type': type(model).__name__
                    }
                    
                    # Save top genes to file
                    top_genes_file = self.output_dir / f'top_{self.top_genes_per_method}_genes_{model_name.lower()}.csv'
                    top_genes.to_csv(top_genes_file, index=False)
                    
                    self.logger.info(f"    {model_name}: Train accuracy = {train_accuracy:.3f}")
                    self.logger.info(f"    Top gene: {top_genes.iloc[0]['gene']} (importance: {top_genes.iloc[0]['importance']:.4f})")
                    
                else:
                    self.logger.warning(f"    Could not extract feature importance for {model_name}")
                    
            except Exception as e:
                self.logger.error(f"    Failed to train {model_name}: {str(e)}")
                continue
        
        self.results['biomarker_discovery'] = biomarker_results
        
        # Analyze consensus genes
        self._analyze_consensus_genes(biomarker_results)
        
        return biomarker_results
    
    def _extract_feature_importance(self, model, model_name: str) -> Optional[np.ndarray]:
        """Extract feature importance from different model types."""
        
        if hasattr(model, 'feature_importances_'):
            # Tree-based models (RandomForest, XGBoost)
            return model.feature_importances_
            
        elif hasattr(model, 'coef_'):
            # Linear models (LogisticRegression, SVM)
            if len(model.coef_.shape) == 1:
                return model.coef_
            else:
                return model.coef_[0]  # For multi-class, take first class
                
        else:
            # Use permutation importance as fallback
            self.logger.info(f"    Using permutation importance for {model_name}")
            try:
                perm_importance = permutation_importance(
                    model, self.X, self.y, n_repeats=10, random_state=42, n_jobs=-1
                )
                return perm_importance.importances_mean
            except Exception as e:
                self.logger.warning(f"    Permutation importance failed: {e}")
                return None
    
    def _analyze_consensus_genes(self, biomarker_results: Dict) -> None:
        """Analyze consensus genes across all methods."""
        
        self.logger.info("Analyzing consensus genes across methods...")
        
        if len(biomarker_results) < 2:
            self.logger.warning("Need at least 2 methods for consensus analysis")
            return
        
        # Get top genes from each method
        all_top_genes = {}
        for method_name, results in biomarker_results.items():
            all_top_genes[method_name] = set(results['top_genes'])
        
        # Find intersection across different numbers of methods
        method_names = list(all_top_genes.keys())
        consensus_analysis = {}
        
        # All methods consensus
        if len(method_names) >= 2:
            consensus_all = set.intersection(*all_top_genes.values())
            consensus_analysis['all_methods'] = {
                'genes': list(consensus_all),
                'count': len(consensus_all),
                'methods': method_names
            }
            
            # 3 out of 4 methods consensus
            if len(method_names) == 4:
                consensus_3of4 = set()
                for i in range(len(method_names)):
                    remaining_methods = [method_names[j] for j in range(len(method_names)) if j != i]
                    intersection_3 = set.intersection(*[all_top_genes[m] for m in remaining_methods])
                    consensus_3of4.update(intersection_3)
                
                consensus_analysis['three_of_four'] = {
                    'genes': list(consensus_3of4),
                    'count': len(consensus_3of4),
                    'methods': method_names
                }
            
            # Pairwise consensus
            pairwise_consensus = {}
            for i in range(len(method_names)):
                for j in range(i+1, len(method_names)):
                    method1, method2 = method_names[i], method_names[j]
                    intersection = all_top_genes[method1].intersection(all_top_genes[method2])
                    pairwise_consensus[f"{method1}_vs_{method2}"] = {
                        'genes': list(intersection),
                        'count': len(intersection)
                    }
            
            consensus_analysis['pairwise'] = pairwise_consensus
        
        # Gene ranking analysis - how consistently are genes ranked across methods
        gene_rankings = {}
        for method_name, results in biomarker_results.items():
            feature_table = results['feature_table']
            for _, row in feature_table.iterrows():
                gene = row['gene']
                rank = row['rank']
                if gene not in gene_rankings:
                    gene_rankings[gene] = {}
                gene_rankings[gene][method_name] = rank
        
        # Calculate consensus ranking metrics
        consensus_genes_detailed = []
        for gene, rankings in gene_rankings.items():
            if len(rankings) >= 2:  # Gene appears in at least 2 method rankings
                ranks = list(rankings.values())
                mean_rank = np.mean(ranks)
                std_rank = np.std(ranks) if len(ranks) > 1 else 0
                methods_count = len(rankings)
                
                # Check if gene is in top N for multiple methods
                top_10_count = sum(1 for rank in ranks if rank <= 10)
                top_30_count = sum(1 for rank in ranks if rank <= 30)
                
                consensus_genes_detailed.append({
                    'gene': gene,
                    'mean_rank': mean_rank,
                    'std_rank': std_rank,
                    'methods_count': methods_count,
                    'top_10_appearances': top_10_count,
                    'top_30_appearances': top_30_count,
                    'methods': list(rankings.keys()),
                    'individual_ranks': rankings
                })
        
        # Sort by consensus strength (low mean rank, high method count)
        consensus_genes_detailed.sort(key=lambda x: (x['mean_rank'], -x['methods_count']))
        
        consensus_analysis['detailed_ranking'] = consensus_genes_detailed[:50]  # Top 50
        
        self.results['consensus_analysis'] = consensus_analysis
        
        # Save consensus results
        if consensus_all := consensus_analysis.get('all_methods', {}).get('genes'):
            self.logger.info(f"  Genes in ALL methods' top {self.top_genes_per_method}: {len(consensus_all)}")
            for gene in consensus_all[:10]:
                self.logger.info(f"    {gene}")
        
        # Save detailed consensus ranking
        consensus_df = pd.DataFrame(consensus_genes_detailed)
        consensus_file = self.output_dir / 'consensus_gene_rankings.csv'
        consensus_df.to_csv(consensus_file, index=False)
        
        self.logger.info(f"  Consensus analysis saved: {consensus_file}")
    
    def statistical_analysis(self) -> Dict:
        """Conduct basic statistical analysis for comparison with ML results."""
        
        self.logger.info("Conducting statistical analysis...")
        
        # Simple t-tests for each gene
        control_mask = self.y == 0
        exercise_mask = self.y == 1
        
        gene_stats = []
        
        for i, gene in enumerate(self.genes):
            control_expr = self.X[control_mask, i]
            exercise_expr = self.X[exercise_mask, i]
            
            try:
                # Welch's t-test
                t_stat, p_value = stats.ttest_ind(control_expr, exercise_expr, 
                                                equal_var=False, alternative='two-sided')
                
                # Effect size (Cohen's d)
                pooled_std = np.sqrt((np.var(control_expr, ddof=1) + 
                                    np.var(exercise_expr, ddof=1)) / 2)
                if pooled_std > 0:
                    cohens_d = (np.mean(exercise_expr) - np.mean(control_expr)) / pooled_std
                else:
                    cohens_d = 0
                
                # Fold change
                control_mean = np.mean(control_expr)
                exercise_mean = np.mean(exercise_expr)
                if control_mean > 0:
                    fold_change = exercise_mean / control_mean
                else:
                    fold_change = np.inf if exercise_mean > 0 else 1
                
                gene_stats.append({
                    'gene': gene,
                    't_statistic': t_stat,
                    'p_value': p_value,
                    'cohens_d': cohens_d,
                    'fold_change': fold_change,
                    'control_mean': control_mean,
                    'exercise_mean': exercise_mean,
                    'control_std': np.std(control_expr, ddof=1),
                    'exercise_std': np.std(exercise_expr, ddof=1)
                })
                
            except Exception:
                gene_stats.append({
                    'gene': gene, 't_statistic': np.nan, 'p_value': 1.0,
                    'cohens_d': 0, 'fold_change': 1, 'control_mean': 0,
                    'exercise_mean': 0, 'control_std': 0, 'exercise_std': 0
                })
        
        # Convert to DataFrame and apply FDR correction
        stats_df = pd.DataFrame(gene_stats)
        valid_pvals = ~stats_df['p_value'].isna()
        stats_df.loc[valid_pvals, 'p_fdr'] = multipletests(
            stats_df.loc[valid_pvals, 'p_value'], method='fdr_bh'
        )[1]
        
        # Sort by absolute effect size
        stats_df = stats_df.sort_values('cohens_d', key=abs, ascending=False)
        
        # Get top genes by statistical criteria
        top_stats_genes = stats_df.head(self.top_genes_per_method)
        
        statistical_results = {
            'gene_statistics': stats_df.to_dict('records'),
            'top_genes_by_effect_size': top_stats_genes['gene'].tolist(),
            'top_effect_sizes': top_stats_genes['cohens_d'].tolist(),
            'significant_genes_fdr05': stats_df[stats_df['p_fdr'] < 0.05]['gene'].tolist()
        }
        
        self.results['statistical_analysis'] = statistical_results
        
        # Save statistical results
        stats_file = self.output_dir / 'statistical_analysis_results.csv'
        stats_df.to_csv(stats_file, index=False)
        
        self.logger.info(f"  Statistical analysis complete")
        self.logger.info(f"  Significant genes (FDR < 0.05): {len(statistical_results['significant_genes_fdr05'])}")
        
        return statistical_results
    
    def create_comprehensive_visualization(self) -> None:
        """Create comprehensive visualization of biomarker discovery results."""
        
        self.logger.info("Creating comprehensive biomarker discovery visualization...")
        
        fig = plt.figure(figsize=(28, 20))
        gs = fig.add_gridspec(4, 6, height_ratios=[1, 1, 1, 0.8], hspace=0.3, wspace=0.3)
        
        # Row 1: Model performance and top genes
        ax1 = fig.add_subplot(gs[0, 0:2])
        self._plot_model_training_accuracy(ax1)
        
        ax2 = fig.add_subplot(gs[0, 2:4])
        self._plot_top_genes_heatmap(ax2)
        
        ax3 = fig.add_subplot(gs[0, 4:6])
        self._plot_consensus_genes_venn(ax3)
        
        # Row 2: Feature importance comparisons
        ax4 = fig.add_subplot(gs[1, 0:3])
        self._plot_feature_importance_comparison(ax4)
        
        ax5 = fig.add_subplot(gs[1, 3:6])
        self._plot_rank_correlation_matrix(ax5)
        
        # Row 3: Statistical vs ML comparison
        ax6 = fig.add_subplot(gs[2, 0:3])
        self._plot_ml_vs_statistical_comparison(ax6)
        
        ax7 = fig.add_subplot(gs[2, 3:4])
        self._plot_effect_size_distribution(ax7)
        
        ax8 = fig.add_subplot(gs[2, 4:6])
        self._plot_gene_expression_patterns(ax8)
        
        # Row 4: Summary and conclusions
        ax9 = fig.add_subplot(gs[3, 0:4])
        self._plot_biomarker_summary_table(ax9)
        
        ax10 = fig.add_subplot(gs[3, 4:6])
        self._plot_method_comparison_summary(ax10)
        
        plt.suptitle('Exercise Response Biomarker Discovery (n=4 mice)\nComplete Dataset Training Strategy', 
                    fontsize=20, fontweight='bold', y=0.98)
        
        # Save the figure
        output_file = self.output_dir / 'biomarker_discovery_comprehensive.png'
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        self.logger.info(f"Comprehensive visualization saved: {output_file}")
    
    def _plot_model_training_accuracy(self, ax):
        """Plot training accuracy for all models."""
        biomarker_results = self.results.get('biomarker_discovery', {})
        if not biomarker_results:
            return
        
        methods = list(biomarker_results.keys())
        accuracies = [biomarker_results[method]['train_accuracy'] for method in methods]
        
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        bars = ax.bar(methods, accuracies, color=colors, alpha=0.8)
        
        ax.set_ylabel('Training Accuracy')
        ax.set_title('Model Training Performance\n(All 4 Mice)', fontweight='bold')
        ax.set_ylim(0, 1.1)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    
    def _plot_top_genes_heatmap(self, ax):
        """Plot heatmap of top genes across methods."""
        biomarker_results = self.results.get('biomarker_discovery', {})
        if not biomarker_results:
            return
        
        # Get all unique top genes
        all_top_genes = set()
        for results in biomarker_results.values():
            all_top_genes.update(results['top_genes'][:15])  # Top 15 from each
        
        all_top_genes = list(all_top_genes)[:20]  # Limit to 20 for visualization
        
        # Create presence matrix
        presence_matrix = []
        method_names = list(biomarker_results.keys())
        
        for gene in all_top_genes:
            row = []
            for method in method_names:
                if gene in biomarker_results[method]['top_genes']:
                    # Get rank
                    rank = biomarker_results[method]['top_genes'].index(gene) + 1
                    row.append(rank)
                else:
                    row.append(0)  # Not in top genes
            presence_matrix.append(row)
        
        presence_matrix = np.array(presence_matrix)
        
        # Create heatmap
        im = ax.imshow(presence_matrix, cmap='RdYlBu_r', aspect='auto')
        
        ax.set_xticks(range(len(method_names)))
        ax.set_xticklabels(method_names, rotation=45, ha='right')
        ax.set_yticks(range(len(all_top_genes)))
        ax.set_yticklabels(all_top_genes, fontsize=9)
        
        ax.set_title('Top Gene Rankings Across Methods', fontweight='bold')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Rank (0 = Not in top genes)')
    
    def _plot_consensus_genes_venn(self, ax):
        """Plot consensus genes summary."""
        consensus_analysis = self.results.get('consensus_analysis', {})
        if not consensus_analysis:
            ax.text(0.5, 0.5, 'No Consensus\nAnalysis', ha='center', va='center', transform=ax.transAxes)
            return
        
        ax.axis('off')
        
        # Get consensus counts
        all_methods_count = len(consensus_analysis.get('all_methods', {}).get('genes', []))
        three_of_four_count = len(consensus_analysis.get('three_of_four', {}).get('genes', []))
        
        # Display consensus information
        consensus_text = f"""
CONSENSUS GENE ANALYSIS
{'='*25}

All 4 Methods: {all_methods_count} genes
3 of 4 Methods: {three_of_four_count} genes

TOP CONSENSUS GENES:
"""
        
        # Add top consensus genes
        if consensus_analysis.get('detailed_ranking'):
            for i, gene_info in enumerate(consensus_analysis['detailed_ranking'][:8]):
                gene = gene_info['gene']
                methods_count = gene_info['methods_count']
                mean_rank = gene_info['mean_rank']
                consensus_text += f"{i+1:2d}. {gene} ({methods_count}/4 methods, rank={mean_rank:.1f})\n"
        
        ax.text(0.05, 0.95, consensus_text, transform=ax.transAxes,
               fontsize=11, verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle="round,pad=0.4", facecolor='lightgreen', alpha=0.3))
    
    def _plot_feature_importance_comparison(self, ax):
        """Plot feature importance comparison across top genes."""
        biomarker_results = self.results.get('biomarker_discovery', {})
        if not biomarker_results:
            return
        
        # Get consensus top genes
        consensus_analysis = self.results.get('consensus_analysis', {})
        if consensus_analysis and consensus_analysis.get('detailed_ranking'):
            top_consensus_genes = [g['gene'] for g in consensus_analysis['detailed_ranking'][:10]]
        else:
            # Fallback: use top genes from first method
            top_consensus_genes = list(biomarker_results.values())[0]['top_genes'][:10]
        
        # Create comparison plot
        method_names = list(biomarker_results.keys())
        x_pos = np.arange(len(top_consensus_genes))
        width = 0.2
        
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        
        for i, method in enumerate(method_names):
            importances = []
            for gene in top_consensus_genes:
                feature_table = biomarker_results[method]['feature_table']
                gene_row = feature_table[feature_table['gene'] == gene]
                if not gene_row.empty:
                    importance = gene_row.iloc[0]['abs_importance']
                else:
                    importance = 0
                importances.append(importance)
            
            ax.bar(x_pos + i*width, importances, width, label=method, 
                  color=colors[i % len(colors)], alpha=0.8)
        
        ax.set_xlabel('Top Consensus Genes')
        ax.set_ylabel('Absolute Feature Importance')
        ax.set_title('Feature Importance: Top Consensus Genes', fontweight='bold')
        ax.set_xticks(x_pos + width * 1.5)
        ax.set_xticklabels(top_consensus_genes, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
    
    def _plot_rank_correlation_matrix(self, ax):
        """Plot correlation matrix of gene rankings across methods."""
        biomarker_results = self.results.get('biomarker_discovery', {})
        if not biomarker_results:
            return
        
        method_names = list(biomarker_results.keys())
        
        # Get common genes and their ranks
        all_genes = set()
        for results in biomarker_results.values():
            all_genes.update(results['feature_table']['gene'])
        
        rank_matrix = []
        for method in method_names:
            feature_table = biomarker_results[method]['feature_table']
            gene_to_rank = dict(zip(feature_table['gene'], feature_table['rank']))
            ranks = [gene_to_rank.get(gene, len(all_genes)+1) for gene in all_genes]
            rank_matrix.append(ranks)
        
        rank_matrix = np.array(rank_matrix)
        
        # Calculate correlation matrix
        correlation_matrix = np.corrcoef(rank_matrix)
        
        # Plot heatmap
        im = ax.imshow(correlation_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
        
        ax.set_xticks(range(len(method_names)))
        ax.set_xticklabels(method_names, rotation=45, ha='right')
        ax.set_yticks(range(len(method_names)))
        ax.set_yticklabels(method_names)
        
        # Add correlation values
        for i in range(len(method_names)):
            for j in range(len(method_names)):
                text = ax.text(j, i, f'{correlation_matrix[i, j]:.2f}',
                             ha="center", va="center", color="black", fontweight='bold')
        
        ax.set_title('Gene Ranking Correlation\nBetween Methods', fontweight='bold')
        
        # Add colorbar
        plt.colorbar(im, ax=ax, shrink=0.8)
    
    def _plot_ml_vs_statistical_comparison(self, ax):
        """Compare ML feature importance with statistical significance."""
        biomarker_results = self.results.get('biomarker_discovery', {})
        statistical_results = self.results.get('statistical_analysis', {})
        
        if not biomarker_results or not statistical_results:
            return
        
        # Get genes from best ML method (highest training accuracy)
        best_method = max(biomarker_results.keys(), 
                         key=lambda k: biomarker_results[k]['train_accuracy'])
        ml_top_genes = set(biomarker_results[best_method]['top_genes'])
        
        # Get genes from statistical analysis
        stats_top_genes = set(statistical_results['top_genes_by_effect_size'])
        stats_sig_genes = set(statistical_results['significant_genes_fdr05'])
        
        # Create Venn diagram data
        ml_only = len(ml_top_genes - stats_top_genes)
        stats_only = len(stats_top_genes - ml_top_genes)
        both = len(ml_top_genes.intersection(stats_top_genes))
        
        # Create bar plot
        categories = ['ML Only', 'Both', 'Stats Only']
        counts = [ml_only, both, stats_only]
        colors = ['lightblue', 'lightgreen', 'lightcoral']
        
        bars = ax.bar(categories, counts, color=colors, alpha=0.8)
        
        ax.set_ylabel('Number of Genes')
        ax.set_title(f'ML ({best_method}) vs Statistical\nTop {self.top_genes_per_method} Gene Comparison', 
                    fontweight='bold')
        
        # Add value labels
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                   str(count), ha='center', va='bottom', fontweight='bold')
        
        # Add statistical significance info
        ax.text(0.02, 0.98, f'Statistically significant\ngenes (FDR<0.05): {len(stats_sig_genes)}',
               transform=ax.transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
               verticalalignment='top', fontsize=10)
    
    def _plot_effect_size_distribution(self, ax):
        """Plot distribution of effect sizes."""
        statistical_results = self.results.get('statistical_analysis', {})
        if not statistical_results:
            return
        
        gene_stats = pd.DataFrame(statistical_results['gene_statistics'])
        effect_sizes = gene_stats['cohens_d'].dropna()
        
        ax.hist(effect_sizes, bins=30, alpha=0.7, color='lightblue', edgecolor='black')
        
        # Add effect size thresholds
        ax.axvline(x=0, color='black', linestyle='-', alpha=0.7, linewidth=2)
        ax.axvline(x=0.2, color='orange', linestyle='--', alpha=0.7, label='Small (0.2)')
        ax.axvline(x=0.5, color='blue', linestyle='--', alpha=0.7, label='Medium (0.5)')
        ax.axvline(x=0.8, color='red', linestyle='--', alpha=0.7, label='Large (0.8)')
        ax.axvline(x=-0.2, color='orange', linestyle='--', alpha=0.7)
        ax.axvline(x=-0.5, color='blue', linestyle='--', alpha=0.7)
        ax.axvline(x=-0.8, color='red', linestyle='--', alpha=0.7)
        
        ax.set_xlabel("Effect Size (Cohen's d)")
        ax.set_ylabel('Gene Count')
        ax.set_title('Effect Size Distribution', fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    def _plot_gene_expression_patterns(self, ax):
        """Plot expression patterns of top consensus genes."""
        consensus_analysis = self.results.get('consensus_analysis', {})
        if not consensus_analysis or not consensus_analysis.get('detailed_ranking'):
            return
        
        # Get top 5 consensus genes
        top_genes = [g['gene'] for g in consensus_analysis['detailed_ranking'][:5]]
        
        # Calculate mean expression per condition per gene
        control_mask = self.y == 0
        exercise_mask = self.y == 1
        
        gene_means = []
        gene_names_plot = []
        
        for gene in top_genes:
            if gene in self.genes:
                gene_idx = self.genes.index(gene)
                
                control_mean = np.mean(self.X[control_mask, gene_idx])
                exercise_mean = np.mean(self.X[exercise_mask, gene_idx])
                
                gene_means.append([control_mean, exercise_mean])
                gene_names_plot.append(gene)
        
        if not gene_means:
            return
        
        gene_means = np.array(gene_means)
        
        # Create grouped bar plot
        x_pos = np.arange(len(gene_names_plot))
        width = 0.35
        
        bars1 = ax.bar(x_pos - width/2, gene_means[:, 0], width, label='Control', 
                      color='lightblue', alpha=0.8)
        bars2 = ax.bar(x_pos + width/2, gene_means[:, 1], width, label='Exercise', 
                      color='lightcoral', alpha=0.8)
        
        ax.set_xlabel('Top Consensus Genes')
        ax.set_ylabel('Mean Expression (normalized)')
        ax.set_title('Expression Patterns\nTop Consensus Genes', fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(gene_names_plot, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
    
    def _plot_biomarker_summary_table(self, ax):
        """Plot summary table of biomarker discovery results."""
        ax.axis('off')
        
        # Compile summary data
        data_quality = self.results.get('data_quality', {})
        biomarker_results = self.results.get('biomarker_discovery', {})
        consensus_analysis = self.results.get('consensus_analysis', {})
        statistical_results = self.results.get('statistical_analysis', {})
        
        summary_data = []
        
        # Dataset info
        summary_data.extend([
            ['Dataset', 'Total Spots', f"{data_quality.get('n_spots_total', 0):,}"],
            ['', 'Total Genes', f"{data_quality.get('n_genes_final', 0):,}"],
            ['', 'Strategy', 'Train on all 4 mice'],
            ['', 'Control/Exercise', f"{data_quality.get('n_control_spots', 0):,} / {data_quality.get('n_exercise_spots', 0):,}"]
        ])
        
        # Model performance
        if biomarker_results:
            best_method = max(biomarker_results.keys(), 
                             key=lambda k: biomarker_results[k]['train_accuracy'])
            best_accuracy = biomarker_results[best_method]['train_accuracy']
            
            summary_data.extend([
                ['Performance', 'Best Method', best_method],
                ['', 'Training Accuracy', f"{best_accuracy:.3f}"],
                ['', 'Methods Tested', str(len(biomarker_results))]
            ])
        
        # Consensus results
        if consensus_analysis:
            all_methods_genes = len(consensus_analysis.get('all_methods', {}).get('genes', []))
            summary_data.extend([
                ['Consensus', 'All Methods Agreement', str(all_methods_genes)],
                ['', 'Top Genes per Method', str(self.top_genes_per_method)]
            ])
        
        # Statistical results
        if statistical_results:
            sig_genes = len(statistical_results.get('significant_genes_fdr05', []))
            summary_data.extend([
                ['Statistics', 'Significant Genes (FDR<0.05)', str(sig_genes)]
            ])
        
        # Create table
        if summary_data:
            table = ax.table(cellText=summary_data,
                           colLabels=['Category', 'Metric', 'Value'],
                           cellLoc='left',
                           loc='center',
                           bbox=[0, 0, 1, 1])
            
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1, 2)
            
            # Style the table
            for i in range(len(summary_data) + 1):
                for j in range(3):
                    cell = table[i, j]
                    if i == 0:  # Header
                        cell.set_facecolor('#4CAF50')
                        cell.set_text_props(weight='bold', color='white')
                    elif j == 0 and summary_data[i-1][0]:  # Category
                        cell.set_facecolor('#E8F5E8')
                        cell.set_text_props(weight='bold')
                    else:
                        cell.set_facecolor('#F9F9F9')
        
        ax.set_title('Biomarker Discovery Summary', fontweight='bold', fontsize=14, pad=20)
    
    def _plot_method_comparison_summary(self, ax):
        """Plot method comparison and recommendations."""
        ax.axis('off')
        
        biomarker_results = self.results.get('biomarker_discovery', {})
        consensus_analysis = self.results.get('consensus_analysis', {})
        
        if not biomarker_results:
            return
        
        # Analyze method performance and agreement
        method_scores = {}
        for method, results in biomarker_results.items():
            method_scores[method] = results['train_accuracy']
        
        best_method = max(method_scores, key=method_scores.get)
        
        # Count consensus genes
        consensus_count = len(consensus_analysis.get('all_methods', {}).get('genes', []))
        
        # Generate recommendations
        if consensus_count >= 5:
            recommendation = "Strong consensus detected across methods"
            confidence = "High"
            next_steps = "• Validate top consensus genes\n• Pathway analysis\n• Independent validation"
        elif consensus_count >= 2:
            recommendation = "Moderate consensus detected"
            confidence = "Medium"  
            next_steps = "• Focus on consensus genes\n• Expand sample size\n• Validate with qPCR"
        else:
            recommendation = "Limited consensus across methods"
            confidence = "Low"
            next_steps = "• Increase sample size\n• Consider different approaches\n• Validate experimentally"
        
        summary_text = f"""
METHOD COMPARISON
{'='*20}

Best Performing Method:
{best_method} ({method_scores[best_method]:.3f})

Consensus Results:
• All methods agree: {consensus_count} genes
• Confidence level: {confidence}

RECOMMENDATION:
{recommendation}

NEXT STEPS:
{next_steps}

STUDY LIMITATIONS:
• Very small sample size (n=4)
• No independent validation
• Single time point
• Biological replication needed

This is exploratory analysis for
hypothesis generation, not prediction.
"""
        
        ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
               fontsize=11, verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle="round,pad=0.4", facecolor='lightyellow', alpha=0.8))
    
    def save_all_results(self) -> None:
        """Save all analysis results to files."""
        
        self.logger.info("Saving all biomarker discovery results...")
        
        # Save main results as JSON
        results_file = self.output_dir / 'biomarker_discovery_results.json'
        json_results = self._prepare_results_for_json(self.results)
        
        with open(results_file, 'w') as f:
            json.dump(json_results, f, indent=2)
        
        # Save consensus genes
        consensus_analysis = self.results.get('consensus_analysis', {})
        if consensus_analysis and consensus_analysis.get('all_methods', {}).get('genes'):
            consensus_genes = consensus_analysis['all_methods']['genes']
            consensus_df = pd.DataFrame({'consensus_gene': consensus_genes})
            consensus_file = self.output_dir / 'consensus_genes_all_methods.csv'
            consensus_df.to_csv(consensus_file, index=False)
        
        # Save method comparison summary
        biomarker_results = self.results.get('biomarker_discovery', {})
        if biomarker_results:
            method_summary = []
            for method, results in biomarker_results.items():
                method_summary.append({
                    'method': method,
                    'training_accuracy': results['train_accuracy'],
                    'top_gene': results['top_genes'][0] if results['top_genes'] else 'N/A',
                    'top_importance': results['top_importances'][0] if results['top_importances'] else 0
                })
            
            method_df = pd.DataFrame(method_summary)
            method_file = self.output_dir / 'method_comparison_summary.csv'
            method_df.to_csv(method_file, index=False)
        
        self.logger.info(f"All results saved to: {self.output_dir}")
    
    def _prepare_results_for_json(self, obj):
        """Prepare results for JSON serialization."""
        if isinstance(obj, dict):
            return {str(key): self._prepare_results_for_json(value) 
                   for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._prepare_results_for_json(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict('records')
        elif pd.isna(obj):
            return None
        else:
            return obj
    
    def run_complete_biomarker_discovery(self, base_path: str) -> Dict:
        """
        Run complete biomarker discovery pipeline.
        Focus on gene importance rather than predictive performance.
        """
        
        self.logger.info("="*80)
        self.logger.info("STARTING BIOMARKER DISCOVERY FOR EXERCISE RESPONSE")
        self.logger.info("="*80)
        self.logger.info(f"Data path: {base_path}")
        self.logger.info(f"Strategy: Train all models on complete dataset (n=4 mice)")
        self.logger.info(f"Goal: Identify exercise-responsive genes, not build predictor")
        
        # Step 1: Load data
        if not self.load_spatial_data(base_path):
            self.logger.error("Failed to load data. Analysis terminated.")
            return {}
        
        # Step 2: Prepare expression matrix
        if not self.prepare_expression_matrix():
            self.logger.error("Failed to prepare expression matrix. Analysis terminated.")
            return {}
        
        # Step 3: Statistical analysis
        self.statistical_analysis()
        
        # Step 4: Train all models for biomarker discovery
        self.train_all_models_for_biomarkers()
        
        # Step 5: Create visualizations
        try:
            self.create_comprehensive_visualization()
        except Exception as e:
            self.logger.warning(f"Visualization creation failed: {e}")
        
        # Step 6: Save all results
        self.save_all_results()
        
        # Step 7: Generate final report
        self._generate_final_report()
        
        self.logger.info("="*80)
        self.logger.info("BIOMARKER DISCOVERY ANALYSIS COMPLETE!")
        self.logger.info(f"Results saved to: {self.output_dir}")
        self.logger.info("="*80)
        
        return self.results
    
    def _generate_final_report(self):
        """Generate comprehensive final report."""
        
        report_file = self.output_dir / 'biomarker_discovery_report.txt'
        
        with open(report_file, 'w') as f:
            f.write("EXERCISE RESPONSE BIOMARKER DISCOVERY REPORT\n")
            f.write("="*60 + "\n\n")
            
            # Study design
            f.write("STUDY DESIGN:\n")
            f.write("-"*30 + "\n")
            f.write("Strategy: Train on complete dataset (n=4 mice)\n")
            f.write("Goal: Biomarker discovery, not predictive modeling\n")
            f.write("Methods: Logistic Regression, Random Forest, XGBoost, SVM\n")
            f.write(f"Top genes extracted per method: {self.top_genes_per_method}\n\n")
            
            # Dataset summary
            data_quality = self.results.get('data_quality', {})
            f.write("DATASET SUMMARY:\n")
            f.write("-"*30 + "\n")
            f.write(f"Total spots: {data_quality.get('n_spots_total', 'N/A'):,}\n")
            f.write(f"Total genes: {data_quality.get('n_genes_final', 'N/A'):,}\n")
            f.write(f"Control spots: {data_quality.get('n_control_spots', 'N/A'):,}\n")
            f.write(f"Exercise spots: {data_quality.get('n_exercise_spots', 'N/A'):,}\n\n")
            
            # Model performance
            biomarker_results = self.results.get('biomarker_discovery', {})
            if biomarker_results:
                f.write("MODEL TRAINING RESULTS:\n")
                f.write("-"*30 + "\n")
                for method, results in biomarker_results.items():
                    f.write(f"{method}: {results['train_accuracy']:.3f} training accuracy\n")
                f.write("\n")
            
            # Consensus results
            consensus_analysis = self.results.get('consensus_analysis', {})
            if consensus_analysis:
                f.write("CONSENSUS GENE ANALYSIS:\n")
                f.write("-"*30 + "\n")
                
                all_methods_genes = consensus_analysis.get('all_methods', {}).get('genes', [])
                f.write(f"Genes agreed upon by ALL methods: {len(all_methods_genes)}\n")
                
                if all_methods_genes:
                    f.write("Top consensus genes (all methods agree):\n")
                    for i, gene in enumerate(all_methods_genes[:10]):
                        f.write(f"  {i+1:2d}. {gene}\n")
                
                # Top ranked consensus genes
                if consensus_analysis.get('detailed_ranking'):
                    f.write("\nTop consensus genes by average ranking:\n")
                    for i, gene_info in enumerate(consensus_analysis['detailed_ranking'][:15]):
                        gene = gene_info['gene']
                        methods_count = gene_info['methods_count']
                        mean_rank = gene_info['mean_rank']
                        f.write(f"  {i+1:2d}. {gene} ({methods_count}/4 methods, avg rank: {mean_rank:.1f})\n")
                
                f.write("\n")
            
            # Statistical results comparison
            statistical_results = self.results.get('statistical_analysis', {})
            if statistical_results:
                f.write("STATISTICAL ANALYSIS COMPARISON:\n")
                f.write("-"*30 + "\n")
                sig_genes = statistical_results.get('significant_genes_fdr05', [])
                f.write(f"Statistically significant genes (FDR < 0.05): {len(sig_genes)}\n")
                
                if sig_genes:
                    f.write("Top significant genes by statistical analysis:\n")
                    for i, gene in enumerate(sig_genes[:10]):
                        f.write(f"  {i+1:2d}. {gene}\n")
                
                f.write("\n")
            
            # Method-specific top genes
            if biomarker_results:
                f.write("TOP GENES BY METHOD:\n")
                f.write("-"*30 + "\n")
                for method, results in biomarker_results.items():
                    f.write(f"\n{method} - Top 10 genes:\n")
                    for i, gene in enumerate(results['top_genes'][:10]):
                        importance = results['top_importances'][i] if i < len(results['top_importances']) else 'N/A'
                        f.write(f"  {i+1:2d}. {gene} (importance: {importance})\n")
            
            # Conclusions and recommendations
            f.write("\nCONCLUSIONS AND RECOMMENDATIONS:\n")
            f.write("-"*40 + "\n")
            
            if consensus_analysis and len(consensus_analysis.get('all_methods', {}).get('genes', [])) >= 3:
                f.write("✓ STRONG consensus detected across all methods\n")
                f.write("✓ Multiple genes show consistent exercise response signal\n")
                f.write("RECOMMENDATION: Focus validation on consensus genes\n")
            elif consensus_analysis and len(consensus_analysis.get('detailed_ranking', [])) >= 5:
                f.write("~ MODERATE consensus detected across methods\n") 
                f.write("~ Some genes show consistent patterns\n")
                f.write("RECOMMENDATION: Validate top-ranked genes, expand sample size\n")
            else:
                f.write("△ LIMITED consensus between methods\n")
                f.write("△ Results may be influenced by small sample size\n")
                f.write("RECOMMENDATION: Increase sample size before conclusions\n")
            
            f.write("\nSTUDY STRENGTHS:\n")
            f.write("• Multiple ML methods provide convergent evidence\n")
            f.write("• Unbiased approach using complete transcriptome\n")
            f.write("• Focus on biomarker discovery rather than prediction\n")
            f.write("• Comparison with traditional statistical methods\n")
            
            f.write("\nSTUDY LIMITATIONS:\n")
            f.write("• Very small biological sample size (n=4 mice)\n")
            f.write("• No independent validation cohort\n")
            f.write("• Single time point post-exercise\n")
            f.write("• Potential overfitting due to small sample size\n")
            f.write("• Results should be considered hypothesis-generating\n")
            
            f.write("\nNEXT STEPS:\n")
            f.write("1. Validate consensus genes with qPCR\n")
            f.write("2. Expand to larger sample size\n")
            f.write("3. Include multiple time points\n")
            f.write("4. Pathway and functional analysis\n")
            f.write("5. Independent validation cohort\n")
        
        self.logger.info(f"Final report saved: {report_file}")

# Main execution function
def main():
    """Main function for biomarker discovery analysis."""
    
    print("="*80)
    print("EXERCISE RESPONSE BIOMARKER DISCOVERY")
    print("="*80)
    print(f"Strategy: Train on all 4 mice, focus on gene importance")
    print(f"Methods: Logistic Regression, Random Forest, XGBoost, SVM")
    print(f"GPU Status: {USE_GPU} ({GPU_TYPE})")
    
    # Initialize analyzer
    analyzer = ExerciseBiomarkerDiscovery()
    
    # Update this path to match your data location
    base_path = "/Users/haley/code/bioinfo/mini_result/4_model_revised"
    
    # Check if path exists
    if not Path(base_path).exists():
        print(f"\nERROR: Data path does not exist: {base_path}")
        print("Please update the base_path variable to point to your data directory")
        return
    
    print(f"\nStarting biomarker discovery analysis...")
    print(f"Data location: {base_path}")
    print("This will train 4 different ML methods on all available data")
    print("to identify the most important exercise-responsive genes.")
    
    # Run complete analysis
    try:
        results = analyzer.run_complete_biomarker_discovery(base_path)
        
        if results:
            print("\n" + "="*80)
            print("BIOMARKER DISCOVERY COMPLETE!")
            print("="*80)
            
            # Print key findings
            biomarker_results = results.get('biomarker_discovery', {})
            if biomarker_results:
                best_method = max(biomarker_results.keys(), 
                                 key=lambda k: biomarker_results[k]['train_accuracy'])
                print(f"Best performing method: {best_method}")
                print(f"Training accuracy: {biomarker_results[best_method]['train_accuracy']:.3f}")
            
            consensus_analysis = results.get('consensus_analysis', {})
            if consensus_analysis:
                all_methods_consensus = len(consensus_analysis.get('all_methods', {}).get('genes', []))
                print(f"Genes agreed by ALL methods: {all_methods_consensus}")
                
                if all_methods_consensus > 0:
                    print("✓ Strong consensus detected!")
                    top_consensus = consensus_analysis['all_methods']['genes'][:5]
                    print("Top consensus genes:", ', '.join(top_consensus))
                elif consensus_analysis.get('detailed_ranking'):
                    top_ranked = [g['gene'] for g in consensus_analysis['detailed_ranking'][:3]]
                    print("Top ranked genes:", ', '.join(top_ranked))
            
            statistical_results = results.get('statistical_analysis', {})
            if statistical_results:
                n_sig = len(statistical_results.get('significant_genes_fdr05', []))
                print(f"Statistically significant genes: {n_sig}")
            
            print(f"\nDetailed results saved to: {analyzer.output_dir}")
            print("\nKey output files:")
            print("  • biomarker_discovery_comprehensive.png (main visualization)")
            print("  • top_30_genes_[method].csv (top genes per method)")
            print("  • consensus_genes_all_methods.csv (consensus genes)")
            print("  • biomarker_discovery_report.txt (detailed report)")
            print("  • method_comparison_summary.csv (method comparison)")
            
            print("\nThis analysis is exploratory and hypothesis-generating.")
            print("Validate consensus genes with independent methods!")
            
        else:
            print("Analysis failed. Check the log for details.")
            
    except Exception as e:
        print(f"Analysis failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()