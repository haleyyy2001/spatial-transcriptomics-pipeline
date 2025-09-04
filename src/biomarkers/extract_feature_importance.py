#!/usr/bin/env python3

import pandas as pd
import numpy as np
import scanpy as sc
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data():
    """Load the spatial transcriptomics data."""
    logger.info("Loading data...")
    
    data_path = Path("/Users/haley/code/bioinfo/mini_result/4_model_revised")
    samples = ['a1', 'b1', 'c1', 'd1']
    
    adata_list = []
    sample_labels = []
    
    for sample in samples:
        sample_path = data_path / sample
        h5ad_files = list(sample_path.glob("*.h5ad"))
        
        if h5ad_files:
            h5ad_file = h5ad_files[0]
            adata = sc.read_h5ad(h5ad_file)
            adata_list.append(adata)
            
            # Assign labels: a1, b1 = control (0), c1, d1 = exercise (1)
            if sample in ['a1', 'b1']:
                labels = np.zeros(adata.shape[0])
            else:
                labels = np.ones(adata.shape[0])
            sample_labels.append(labels)
            
            logger.info(f"  Loaded {sample}: {adata.shape[0]} spots, {adata.shape[1]} genes")
    
    # Combine data
    X_list = [adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X for adata in adata_list]
    y_list = sample_labels
    
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    
    # Get gene names from first dataset
    gene_names = adata_list[0].var.index.tolist()
    
    logger.info(f"Combined data: {X.shape[0]} spots, {X.shape[1]} genes")
    logger.info(f"Control spots: {np.sum(y == 0)}, Exercise spots: {np.sum(y == 1)}")
    
    return X, y, gene_names

def extract_feature_importance(X, y, gene_names, output_dir):
    """Extract and save feature importance for RandomForest and XGBoost."""
    
    logger.info("Applying feature selection and scaling...")
    
    # Select top 5000 features
    selector = SelectKBest(score_func=f_classif, k=min(5000, X.shape[1]))
    X_selected = selector.fit_transform(X, y)
    
    # Get selected feature names
    selected_mask = selector.get_support()
    selected_genes = [gene_names[i] for i in range(len(gene_names)) if selected_mask[i]]
    
    # Apply robust scaling
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_selected)
    
    logger.info(f"Selected {len(selected_genes)} features for training")
    
    # Train RandomForest
    logger.info("Training RandomForest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_scaled, y)
    
    # Extract RandomForest feature importance
    rf_importance = pd.DataFrame({
        'gene': selected_genes,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    rf_file = output_dir / 'feature_importance_randomforest.csv'
    rf_importance.to_csv(rf_file, index=False)
    logger.info(f"RandomForest feature importance saved: {rf_file}")
    
    # Train XGBoost
    logger.info("Training XGBoost...")
    xgb_model = XGBClassifier(random_state=42, eval_metric='logloss', verbosity=0)
    xgb_model.fit(X_scaled, y)
    
    # Extract XGBoost feature importance
    xgb_importance = pd.DataFrame({
        'gene': selected_genes,
        'importance': xgb_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    xgb_file = output_dir / 'feature_importance_xgboost.csv'
    xgb_importance.to_csv(xgb_file, index=False)
    logger.info(f"XGBoost feature importance saved: {xgb_file}")
    
    # Display top 10 for each
    logger.info("Top 10 RandomForest features:")
    for i, row in rf_importance.head(10).iterrows():
        logger.info(f"  {row['gene']}: {row['importance']:.4f}")
    
    logger.info("Top 10 XGBoost features:")
    for i, row in xgb_importance.head(10).iterrows():
        logger.info(f"  {row['gene']}: {row['importance']:.4f}")

def main():
    """Main function."""
    output_dir = Path("/Users/haley/code/bioinfo/R9_difference/exercise_analysis_results_fullgene")
    output_dir.mkdir(exist_ok=True)
    
    # Load data
    X, y, gene_names = load_data()
    
    # Extract feature importance
    extract_feature_importance(X, y, gene_names, output_dir)
    
    logger.info("Feature importance extraction completed!")

if __name__ == "__main__":
    main()