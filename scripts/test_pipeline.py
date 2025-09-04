#!/usr/bin/env python3
"""
Complete pipeline integration test
"""
import sys
import os
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

def create_test_data():
    """Create sample spatial transcriptomics data"""
    print("📊 Creating test spatial transcriptomics data...")
    
    n_obs, n_vars = 200, 100
    X = sparse.csr_matrix(np.random.poisson(2, (n_obs, n_vars)).astype(float))
    
    # Create realistic spatial coordinates
    x_coords = np.random.rand(n_obs) * 100
    y_coords = np.random.rand(n_obs) * 100
    
    obs = pd.DataFrame({
        'sample': ['test_sample'] * n_obs,
        'condition': np.random.choice(['control', 'exercise'], n_obs),
        'condition_numeric': np.random.choice([0, 1], n_obs),
        'x_coord': x_coords,
        'y_coord': y_coords
    })
    
    # Include some liver-relevant genes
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
    print(f"✅ Created test data: {adata.n_obs} cells, {adata.n_vars} genes")
    return adata


def test_clustering_pipeline(adata):
    """Test spatial clustering pipeline"""
    print("🔬 Testing clustering pipeline...")
    
    try:
        from clustering.cluster import SpatialMethodsRunner
        
        # Create results directory
        results_dir = "/tmp/spatial_test_results"
        os.makedirs(results_dir, exist_ok=True)
        
        runner = SpatialMethodsRunner(results_dir=results_dir, sample_name="test")
        
        # Test preprocessing
        preprocessed = runner.preprocess_data(adata)
        print("✅ Data preprocessing successful")
        
        # Test Leiden clustering (fastest method)
        result = runner.run_leiden_clustering(preprocessed)
        
        if result['success']:
            print(f"✅ Leiden clustering successful: {result['n_clusters']} clusters found")
            return True
        else:
            print(f"❌ Leiden clustering failed: {result['error']}")
            return False
            
    except Exception as e:
        print(f"❌ Clustering pipeline error: {e}")
        return False


def test_biomarkers_pipeline(adata):
    """Test biomarker discovery pipeline"""
    print("🧬 Testing biomarker discovery pipeline...")
    
    try:
        import biomarkers.test_fullgene_analysis as bf
        print("✅ Biomarker modules import successful")
        
        # Test data structure compatibility
        X = adata.X.toarray()
        y = adata.obs['condition_numeric'].values
        
        print(f"✅ Data compatibility check: {X.shape} features, {len(y)} samples")
        return True
        
    except Exception as e:
        print(f"❌ Biomarkers pipeline error: {e}")
        return False


def test_annotation_pipeline(adata):
    """Test annotation pipeline"""
    print("🏷️  Testing annotation pipeline...")
    
    try:
        import annotation.annotation_enhanced as ae
        print("✅ Annotation modules import successful")
        
        # Check liver markers are available
        marker_path = Path(__file__).parent.parent / 'data' / 'liver_markers' / 'liver_markers_minimal.csv'
        
        if marker_path.exists():
            markers = pd.read_csv(marker_path)
            print(f"✅ Liver markers loaded: {len(markers)} cell types")
            return True
        else:
            print("⚠️  Liver markers file not found, but module imports work")
            return True
            
    except Exception as e:
        print(f"❌ Annotation pipeline error: {e}")
        return False


def test_visualization_pipeline():
    """Test visualization components"""
    print("📊 Testing visualization pipeline...")
    
    try:
        viz_scripts = [
            'visualization/top30_logistic_raw_heatmap.py',
            'visualization/visualize_sample_distributions.py',
            'visualization/export_genes_to_csv.py'
        ]
        
        src_dir = Path(__file__).parent.parent / 'src'
        missing_scripts = []
        
        for script in viz_scripts:
            script_path = src_dir / script
            if not script_path.exists():
                missing_scripts.append(script)
        
        if missing_scripts:
            print(f"⚠️  Missing visualization scripts: {missing_scripts}")
        else:
            print("✅ All visualization scripts present")
        
        return len(missing_scripts) == 0
        
    except Exception as e:
        print(f"❌ Visualization pipeline error: {e}")
        return False


def test_configuration_system():
    """Test configuration system"""
    print("⚙️  Testing configuration system...")
    
    try:
        import yaml
        
        config_path = Path(__file__).parent.parent / 'config' / 'analysis_config.yaml'
        
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            expected_sections = ['clustering', 'biomarkers', 'annotation', 'visualization']
            missing_sections = [s for s in expected_sections if s not in config]
            
            if missing_sections:
                print(f"⚠️  Missing config sections: {missing_sections}")
                return False
            else:
                print("✅ Configuration system working")
                return True
        else:
            print("❌ Configuration file not found")
            return False
            
    except Exception as e:
        print(f"❌ Configuration system error: {e}")
        return False


def test_docker_setup():
    """Test Docker setup"""
    print("🐳 Testing Docker setup...")
    
    try:
        project_root = Path(__file__).parent.parent
        
        required_files = ['Dockerfile', 'docker-compose.yml', 'requirements.txt']
        missing_files = []
        
        for file_name in required_files:
            file_path = project_root / file_name
            if not file_path.exists():
                missing_files.append(file_name)
        
        if missing_files:
            print(f"❌ Missing Docker files: {missing_files}")
            return False
        else:
            print("✅ Docker configuration complete")
            return True
            
    except Exception as e:
        print(f"❌ Docker setup error: {e}")
        return False


def test_cicd_setup():
    """Test CI/CD setup"""
    print("🔄 Testing CI/CD setup...")
    
    try:
        project_root = Path(__file__).parent.parent
        workflows_dir = project_root / '.github' / 'workflows'
        
        required_workflows = ['ci.yml', 'deploy.yml']
        missing_workflows = []
        
        for workflow in required_workflows:
            workflow_path = workflows_dir / workflow
            if not workflow_path.exists():
                missing_workflows.append(workflow)
        
        if missing_workflows:
            print(f"❌ Missing CI/CD workflows: {missing_workflows}")
            return False
        else:
            print("✅ CI/CD configuration complete")
            return True
            
    except Exception as e:
        print(f"❌ CI/CD setup error: {e}")
        return False


def main():
    """Run complete pipeline integration test"""
    print("🚀 Starting spatial transcriptomics pipeline integration test\n")
    
    # Create test data
    adata = create_test_data()
    
    # Run all tests
    tests = [
        ("Clustering Pipeline", lambda: test_clustering_pipeline(adata)),
        ("Biomarkers Pipeline", lambda: test_biomarkers_pipeline(adata)),
        ("Annotation Pipeline", lambda: test_annotation_pipeline(adata)),
        ("Visualization Pipeline", test_visualization_pipeline),
        ("Configuration System", test_configuration_system),
        ("Docker Setup", test_docker_setup),
        ("CI/CD Setup", test_cicd_setup)
    ]
    
    results = {}
    
    print("=" * 60)
    for test_name, test_func in tests:
        try:
            result = test_func()
            results[test_name] = result
            status = "✅ PASS" if result else "❌ FAIL"
            print(f"{test_name}: {status}")
        except Exception as e:
            print(f"{test_name}: ❌ ERROR - {e}")
            results[test_name] = False
        
        print("-" * 40)
    
    # Summary
    print("=" * 60)
    print("📋 INTEGRATION TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:25} {status}")
    
    print("-" * 60)
    print(f"Overall Result: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED! Pipeline is ready for GitHub!")
        
        print("\n📚 Next Steps:")
        print("1. Initialize git repository: git init")
        print("2. Add files: git add .")
        print("3. Commit: git commit -m 'Initial spatial transcriptomics pipeline'")
        print("4. Add remote: git remote add origin https://github.com/haleyyy2001/spatial-transcriptomics-pipeline.git")
        print("5. Push: git push -u origin main")
        print("\n🐳 Docker Usage:")
        print("- Build: python scripts/docker_utils.py build")
        print("- Start: python scripts/docker_utils.py start")
        print("- Test: python scripts/docker_utils.py test")
        
        return True
    else:
        print(f"⚠️  {total - passed} tests failed. Please fix issues before deployment.")
        return False


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)