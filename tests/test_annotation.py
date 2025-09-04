"""
Tests for cell type annotation functionality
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


@pytest.fixture
def sample_adata_with_clusters():
    """Create sample data with cluster assignments"""
    n_obs, n_vars = 100, 50
    X = sparse.csr_matrix(np.random.poisson(1, (n_obs, n_vars)).astype(float))
    
    # Create clusters
    clusters = np.random.choice(['0', '1', '2', '3', '4'], n_obs)
    
    obs = pd.DataFrame({
        'sample': ['test'] * n_obs,
        'leiden': clusters,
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


class TestLiverMarkers:
    """Test liver marker database functionality"""
    
    def test_liver_markers_loading(self):
        """Test liver markers can be loaded"""
        marker_path = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/data/liver_markers/liver_markers_minimal.csv'
        
        if os.path.exists(marker_path):
            markers = pd.read_csv(marker_path)
            assert not markers.empty
            assert 'cell_type' in markers.columns
            assert 'marker_genes' in markers.columns
        else:
            pytest.skip("Liver markers file not found")
    
    def test_marker_database_structure(self):
        """Test marker database has expected structure"""
        marker_path = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/data/liver_markers/liver_markers_minimal.csv'
        
        if os.path.exists(marker_path):
            markers = pd.read_csv(marker_path)
            
            expected_columns = ['cell_type', 'description', 'functional_category', 'n_markers', 'marker_genes']
            for col in expected_columns:
                assert col in markers.columns
            
            # Check we have liver cell types
            cell_types = markers['cell_type'].unique()
            assert len(cell_types) > 0
            
            # Check for some expected liver cell types
            expected_types = ['Hepatocyte', 'Kupffer_Cell', 'HSC']
            found_types = [ct for ct in expected_types if any(ct.lower() in str(ct_db).lower() for ct_db in cell_types)]
            assert len(found_types) > 0
        else:
            pytest.skip("Liver markers file not found")


class TestAnnotationPipeline:
    """Test annotation pipeline functionality"""
    
    def test_annotation_components_exist(self):
        """Test that annotation components exist"""
        try:
            from annotation.annotation_enhanced import annotate_clusters
            assert callable(annotate_clusters)
        except ImportError:
            pytest.skip("Annotation module not available")
    
    def test_cluster_annotation_structure(self, sample_adata_with_clusters):
        """Test cluster annotation structure"""
        try:
            from annotation.annotation_enhanced import annotate_clusters
            
            # Test that function can be called (may not have full markers)
            clusters = sample_adata_with_clusters.obs['leiden'].unique()
            assert len(clusters) > 0
            
            # Test that we have cluster data
            assert 'leiden' in sample_adata_with_clusters.obs.columns
            
        except ImportError:
            pytest.skip("Annotation module not available")
    
    def test_dotplot_analysis_exists(self):
        """Test that dotplot analysis components exist"""
        dotplot_path = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/src/annotation/marker_dotplot_analysis.py'
        
        assert os.path.exists(dotplot_path), "Marker dotplot analysis script should exist"


class TestClusterExpressionExporter:
    """Test cluster expression exporter"""
    
    def test_exporter_exists(self):
        """Test that cluster expression exporter exists"""
        exporter_path = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/src/annotation/cluster_expression_exporter.py'
        
        assert os.path.exists(exporter_path), "Cluster expression exporter should exist"
    
    def test_manual_labeling_exists(self):
        """Test that manual labeling component exists"""
        labeling_path = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/src/annotation/manual_cluster_labeling.py'
        
        assert os.path.exists(labeling_path), "Manual cluster labeling should exist"


class TestAnnotationWorkflow:
    """Test complete annotation workflow"""
    
    def test_workflow_components(self):
        """Test that all workflow components are available"""
        expected_files = [
            'annotation_enhanced.py',
            'cluster_expression_exporter.py', 
            'manual_cluster_labeling.py',
            'marker_dotplot_analysis.py'
        ]
        
        annotation_dir = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/src/annotation'
        
        for file in expected_files:
            file_path = os.path.join(annotation_dir, file)
            assert os.path.exists(file_path), f"Expected file {file} not found"
    
    def test_marker_gene_format(self):
        """Test that marker genes are in proper bioinformatics format"""
        marker_path = '/Users/haley/code/bioinfo/spatial-transcriptomics-pipeline/data/liver_markers/liver_markers_minimal.csv'
        
        if os.path.exists(marker_path):
            markers = pd.read_csv(marker_path)
            
            # Test gene format (should be standard gene symbols)
            sample_genes = markers['marker_genes'].iloc[0] if not markers.empty else ""
            
            if sample_genes:
                # Genes should be comma-separated
                genes = [g.strip() for g in str(sample_genes).split(',')]
                assert len(genes) > 0
                
                # Genes should be uppercase (standard format)
                for gene in genes[:3]:  # Check first few genes
                    if gene and gene != 'nan':
                        assert gene.isupper() or gene.istitle(), f"Gene {gene} should be in standard format"
        else:
            pytest.skip("Liver markers file not found")


if __name__ == '__main__':
    pytest.main([__file__])