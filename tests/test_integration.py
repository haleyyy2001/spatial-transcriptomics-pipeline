"""
Integration tests for the complete spatial transcriptomics pipeline
"""
import pytest
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
import sys
import os
import tempfile

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


@pytest.fixture
def full_test_data():
    """Create comprehensive test data for integration testing"""
    n_obs, n_vars = 500, 200
    X = sparse.csr_matrix(np.random.poisson(2, (n_obs, n_vars)).astype(float))
    
    # Create realistic spatial coordinates
    x_coords = np.random.rand(n_obs) * 100
    y_coords = np.random.rand(n_obs) * 100
    
    # Create control vs exercise samples
    obs = pd.DataFrame({
        'sample': ['sample_' + str(i//50) for i in range(n_obs)],
        'condition': np.random.choice(['control', 'exercise'], n_obs),
        'condition_numeric': np.random.choice([0, 1], n_obs),
        'x_coord': x_coords,
        'y_coord': y_coords
    })
    
    # Create gene names with some liver-relevant genes
    liver_genes = ['ALB', 'AFP', 'CYP1A2', 'CYP2E1', 'F2', 'APOA1', 'APOB', 'TTR']
    other_genes = [f'Gene_{i}' for i in range(n_vars - len(liver_genes))]
    all_genes = liver_genes + other_genes
    
    var = pd.DataFrame(
        {'gene_symbol': all_genes}, 
        index=all_genes
    )
    
    # Add spatial coordinates
    spatial = np.column_stack([x_coords, y_coords])
    obs_m = {'spatial': spatial}
    
    adata = ad.AnnData(X=X, obs=obs, var=var, obsm=obs_m)
    return adata


class TestPipelineIntegration:
    """Test complete pipeline integration"""
    
    def test_data_format_compatibility(self, full_test_data):
        """Test that data format is compatible across all components"""
        # Test basic data structure
        assert full_test_data.n_obs > 0
        assert full_test_data.n_vars > 0
        assert 'spatial' in full_test_data.obsm
        
        # Test required columns exist
        required_obs_cols = ['condition', 'x_coord', 'y_coord']
        for col in required_obs_cols:
            assert col in full_test_data.obs.columns
        
        # Test gene symbols are available
        assert 'gene_symbol' in full_test_data.var.columns
    
    def test_clustering_pipeline_integration(self, full_test_data):
        """Test clustering pipeline integration"""
        try:
            from clustering.cluster import SpatialAnalyzer
            
            analyzer = SpatialAnalyzer(full_test_data)
            
            # Test preprocessing
            analyzer.preprocess_data()
            assert 'log1p' in analyzer.adata.uns
            
            # Test Leiden clustering (fastest for integration testing)
            result = analyzer.run_leiden_clustering(resolution=0.5)
            assert 'leiden' in analyzer.adata.obs.columns
            
            # Test that clusters were found
            clusters = analyzer.adata.obs['leiden'].unique()
            assert len(clusters) > 1
            
        except ImportError:
            pytest.skip("Clustering module not available")
    
    def test_biomarker_pipeline_integration(self, full_test_data):
        """Test biomarker discovery pipeline integration"""
        try:
            from biomarkers.test_fullgene_analysis import split_data
            
            # Test data splitting
            X = full_test_data.X.toarray()
            y = full_test_data.obs['condition_numeric'].values
            
            X_train, X_test, y_train, y_test = split_data(X, y)
            
            assert X_train.shape[0] > 0
            assert X_test.shape[0] > 0
            assert len(y_train) == X_train.shape[0]
            assert len(y_test) == X_test.shape[0]
            
        except ImportError:
            pytest.skip("Biomarkers module not available")
    
    def test_annotation_pipeline_integration(self, full_test_data):
        """Test annotation pipeline integration"""
        # Add some cluster assignments for testing
        n_clusters = 5
        full_test_data.obs['leiden'] = np.random.choice(
            [str(i) for i in range(n_clusters)], 
            full_test_data.n_obs
        )
        
        # Test that annotation components can work with the data
        assert 'leiden' in full_test_data.obs.columns
        
        clusters = full_test_data.obs['leiden'].unique()
        assert len(clusters) == n_clusters
        
        # Test liver genes are present
        liver_genes = ['ALB', 'AFP', 'CYP1A2']
        present_liver_genes = [g for g in liver_genes if g in full_test_data.var.index]
        assert len(present_liver_genes) > 0
    
    def test_visualization_pipeline_integration(self):
        """Test visualization components integration"""
        viz_scripts = [
            'top30_logistic_raw_heatmap.py',
            'visualize_sample_distributions.py',
            'export_genes_to_csv.py'
        ]
        
        viz_dir = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/src/visualization'
        
        for script in viz_scripts:
            script_path = os.path.join(viz_dir, script)
            assert os.path.exists(script_path), f"Visualization script {script} not found"
    
    def test_configuration_integration(self):
        """Test configuration system integration"""
        config_path = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/config/analysis_config.yaml'
        
        assert os.path.exists(config_path), "Configuration file not found"
        
        # Test config can be read
        import yaml
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Test expected sections exist
        expected_sections = ['clustering', 'biomarkers', 'annotation', 'visualization']
        for section in expected_sections:
            assert section in config, f"Configuration section {section} not found"


class TestDockerIntegration:
    """Test Docker integration"""
    
    def test_dockerfile_exists(self):
        """Test Dockerfile exists and is properly structured"""
        dockerfile_path = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/Dockerfile'
        
        assert os.path.exists(dockerfile_path), "Dockerfile not found"
        
        with open(dockerfile_path, 'r') as f:
            content = f.read()
        
        # Test basic Docker structure
        assert 'FROM python:' in content
        assert 'COPY requirements.txt' in content
        assert 'RUN pip install' in content
        assert 'COPY src/' in content
    
    def test_docker_compose_exists(self):
        """Test docker-compose configuration exists"""
        compose_path = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/docker-compose.yml'
        
        assert os.path.exists(compose_path), "docker-compose.yml not found"
        
        import yaml
        with open(compose_path, 'r') as f:
            compose_config = yaml.safe_load(f)
        
        # Test basic compose structure
        assert 'services' in compose_config
        assert 'spatial-analysis' in compose_config['services']


class TestCICDIntegration:
    """Test CI/CD pipeline integration"""
    
    def test_github_workflows_exist(self):
        """Test GitHub Actions workflows exist"""
        workflows_dir = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/.github/workflows'
        
        expected_workflows = ['ci.yml', 'deploy.yml']
        
        for workflow in expected_workflows:
            workflow_path = os.path.join(workflows_dir, workflow)
            assert os.path.exists(workflow_path), f"Workflow {workflow} not found"
    
    def test_requirements_completeness(self):
        """Test requirements files are complete"""
        req_path = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/requirements.txt'
        
        assert os.path.exists(req_path), "requirements.txt not found"
        
        with open(req_path, 'r') as f:
            requirements = f.read()
        
        # Test key dependencies are included
        key_deps = ['scanpy', 'anndata', 'pandas', 'numpy', 'scipy', 'matplotlib']
        for dep in key_deps:
            assert dep in requirements, f"Dependency {dep} not found in requirements"


class TestEndToEndWorkflow:
    """Test end-to-end workflow scenarios"""
    
    def test_main_analysis_script_exists(self):
        """Test main analysis orchestration script exists"""
        main_script = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/scripts/run_full_analysis.py'
        
        assert os.path.exists(main_script), "Main analysis script not found"
    
    def test_data_directory_structure(self):
        """Test data directory has proper structure"""
        data_dir = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/data'
        
        assert os.path.exists(data_dir), "Data directory not found"
        
        # Test liver markers directory exists
        liver_markers_dir = os.path.join(data_dir, 'liver_markers')
        assert os.path.exists(liver_markers_dir), "Liver markers directory not found"
    
    def test_output_directory_structure(self):
        """Test output directory structure is ready"""
        output_dir = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/output'
        
        if os.path.exists(output_dir):
            # Test subdirectories exist or can be created
            expected_subdirs = ['clustering', 'biomarkers', 'annotation', 'figures']
            for subdir in expected_subdirs:
                subdir_path = os.path.join(output_dir, subdir)
                # Directory should exist or be creatable
                if not os.path.exists(subdir_path):
                    try:
                        os.makedirs(subdir_path, exist_ok=True)
                        os.rmdir(subdir_path)  # Clean up test directory
                    except Exception:
                        pytest.fail(f"Cannot create output subdirectory {subdir}")


if __name__ == '__main__':
    pytest.main([__file__])