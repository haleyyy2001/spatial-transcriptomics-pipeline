"""
Tests for spatial clustering functionality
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

from clustering.cluster import SpatialMethodsRunner


@pytest.fixture
def sample_adata():
    """Create sample spatial transcriptomics data for testing"""
    n_obs, n_vars = 100, 50
    X = sparse.csr_matrix(np.random.poisson(1, (n_obs, n_vars)).astype(float))
    obs = pd.DataFrame({
        'sample': ['test'] * n_obs,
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


class TestSpatialMethodsRunner:
    """Test spatial clustering runner"""
    
    def test_runner_initialization(self, sample_adata):
        """Test runner can be initialized"""
        runner = SpatialMethodsRunner(results_dir="/tmp/test_results", sample_name="test")
        assert runner is not None
        assert hasattr(runner, 'results_dir')
        assert hasattr(runner, 'sample_name')
    
    def test_leiden_clustering(self, sample_adata):
        """Test Leiden clustering method"""
        runner = SpatialMethodsRunner(results_dir="/tmp/test_results", sample_name="test")
        result = runner.run_leiden_clustering(sample_adata)
        
        assert result is not None
        assert 'success' in result
        assert 'labels' in result
        assert 'n_clusters' in result
    
    def test_spagcn_clustering_setup(self, sample_adata):
        """Test SpaGCN clustering method setup (without full execution)"""
        runner = SpatialMethodsRunner(results_dir="/tmp/test_results", sample_name="test")
        
        # Test that the method exists and can be called
        assert hasattr(runner, 'run_spagcn_clustering')
        
        # Test preprocessing steps
        preprocessed = runner.preprocess_data(sample_adata)
        assert preprocessed is not None
    
    def test_banksy_clustering_setup(self, sample_adata):
        """Test BANKSY clustering method setup"""
        runner = SpatialMethodsRunner(results_dir="/tmp/test_results", sample_name="test")
        
        # Test that the method exists
        assert hasattr(runner, 'run_banksy_clustering')
    
    def test_covet_clustering_setup(self, sample_adata):
        """Test COVET clustering method setup"""
        runner = SpatialMethodsRunner(results_dir="/tmp/test_results", sample_name="test")
        
        # Test that the method exists
        assert hasattr(runner, 'run_covet_clustering')
    
    def test_preprocess_data(self, sample_adata):
        """Test data preprocessing"""
        runner = SpatialMethodsRunner(results_dir="/tmp/test_results", sample_name="test")
        preprocessed = runner.preprocess_data(sample_adata)
        
        # Check that preprocessing worked
        assert preprocessed is not None
        assert preprocessed.X.max() > 0


class TestClusteringPipeline:
    """Test complete clustering pipeline"""
    
    def test_full_pipeline_structure(self, sample_adata):
        """Test that full pipeline can be structured"""
        runner = SpatialMethodsRunner(results_dir="/tmp/test_results", sample_name="test")
        
        # Test all four methods are available
        methods = ['leiden', 'spagcn', 'banksy', 'covet']
        for method in methods:
            assert hasattr(runner, f'run_{method}_clustering')
    
    def test_results_storage(self, sample_adata):
        """Test that results are properly stored"""
        runner = SpatialMethodsRunner(results_dir="/tmp/test_results", sample_name="test")
        result = runner.run_leiden_clustering(sample_adata)
        
        # Check results are returned
        assert result is not None
        assert 'labels' in result


if __name__ == '__main__':
    pytest.main([__file__])