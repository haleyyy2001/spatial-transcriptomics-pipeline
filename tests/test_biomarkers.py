"""
Tests for biomarker discovery functionality
"""
import pytest
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from biomarkers.test_fullgene_analysis import load_data, split_data


@pytest.fixture
def sample_spatial_data():
    """Create sample spatial data for biomarker testing"""
    n_obs, n_vars = 200, 100
    X = sparse.csr_matrix(np.random.poisson(2, (n_obs, n_vars)).astype(float))
    
    # Create control vs exercise samples
    obs = pd.DataFrame({
        'sample': ['control'] * 100 + ['exercise'] * 100,
        'condition': [0] * 100 + [1] * 100,  # 0=control, 1=exercise
        'x_coord': np.random.rand(n_obs) * 100,
        'y_coord': np.random.rand(n_obs) * 100
    })
    
    var = pd.DataFrame(
        {'gene_symbol': [f'Gene_{i}' for i in range(n_vars)]}, 
        index=[f'Gene_{i}' for i in range(n_vars)]
    )
    
    # Add spatial coordinates
    spatial = np.column_stack([obs['x_coord'], obs['y_coord']])
    obs_m = {'spatial': spatial}
    
    adata = ad.AnnData(X=X, obs=obs, var=var, obsm=obs_m)
    return adata


class TestBiomarkerAnalysis:
    """Test biomarker discovery methods"""
    
    def test_data_loading(self, sample_spatial_data):
        """Test data loading functionality"""
        # Save temporary test file
        test_path = '/tmp/test_spatial_data.h5ad'
        sample_spatial_data.write(test_path)
        
        # Test loading
        try:
            loaded_data = load_data(test_path)
            assert loaded_data is not None
            assert loaded_data.n_obs == 200
            assert loaded_data.n_vars == 100
        finally:
            if os.path.exists(test_path):
                os.remove(test_path)
    
    def test_data_splitting(self, sample_spatial_data):
        """Test train/test data splitting"""
        X_train, X_test, y_train, y_test = split_data(
            sample_spatial_data.X.toarray(), 
            sample_spatial_data.obs['condition'].values
        )
        
        assert X_train.shape[0] > 0
        assert X_test.shape[0] > 0
        assert len(y_train) == X_train.shape[0]
        assert len(y_test) == X_test.shape[0]
        
        # Check that we have both classes
        assert len(np.unique(y_train)) == 2
        assert len(np.unique(y_test)) == 2
    
    def test_ml_models_structure(self):
        """Test that ML models are properly structured"""
        from biomarkers.test_fullgene_analysis import train_logistic_regression
        from biomarkers.test_fullgene_analysis import train_xgboost
        from biomarkers.test_fullgene_analysis import train_random_forest
        from biomarkers.test_fullgene_analysis import train_svm
        
        # Test that all ML methods exist
        assert callable(train_logistic_regression)
        assert callable(train_xgboost)
        assert callable(train_random_forest)
        assert callable(train_svm)
    
    def test_feature_importance_extraction(self, sample_spatial_data):
        """Test feature importance extraction"""
        # Create simple test model results
        from sklearn.linear_model import LogisticRegression
        
        X = sample_spatial_data.X.toarray()[:100]  # Smaller sample for speed
        y = sample_spatial_data.obs['condition'].values[:100]
        
        model = LogisticRegression(max_iter=100)
        model.fit(X, y)
        
        # Test that feature importance can be extracted
        importance = model.coef_[0]
        assert len(importance) == X.shape[1]
        assert isinstance(importance, np.ndarray)


class TestConsensusAnalysis:
    """Test consensus gene analysis"""
    
    def test_consensus_gene_identification(self):
        """Test consensus gene identification across models"""
        # Mock results from different models
        mock_results = {
            'logistic': ['Gene_1', 'Gene_2', 'Gene_3', 'Gene_4', 'Gene_5'],
            'xgboost': ['Gene_1', 'Gene_3', 'Gene_5', 'Gene_6', 'Gene_7'],
            'random_forest': ['Gene_1', 'Gene_2', 'Gene_5', 'Gene_8', 'Gene_9'],
            'svm': ['Gene_1', 'Gene_5', 'Gene_10', 'Gene_11', 'Gene_12']
        }
        
        # Find consensus genes (appearing in at least 3 models)
        gene_counts = {}
        for model_genes in mock_results.values():
            for gene in model_genes:
                gene_counts[gene] = gene_counts.get(gene, 0) + 1
        
        consensus_genes = [gene for gene, count in gene_counts.items() if count >= 3]
        
        assert 'Gene_1' in consensus_genes  # Appears in all 4 models
        assert 'Gene_5' in consensus_genes  # Appears in all 4 models
        assert len(consensus_genes) >= 2


class TestPipelineIntegration:
    """Test biomarker pipeline integration"""
    
    def test_pipeline_components_exist(self):
        """Test that all pipeline components exist"""
        components = [
            'biomarkers.test_fullgene_analysis',
            'biomarkers.find_consensus_genes',
            'biomarkers.extract_feature_importance'
        ]
        
        for component in components:
            try:
                __import__(component)
            except ImportError:
                pytest.fail(f"Component {component} not available")


if __name__ == '__main__':
    pytest.main([__file__])