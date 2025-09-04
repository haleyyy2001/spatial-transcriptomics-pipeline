#!/usr/bin/env python3
"""
Full Spatial Transcriptomics Analysis Pipeline
=============================================
Main script to run the complete analysis pipeline including:
- Multi-method clustering (SpaGCN, Leiden, BANKSY, COVET)
- Exercise biomarker discovery
- Cell type annotation
- Visualization and reporting
"""

import argparse
import sys
from pathlib import Path
import yaml
import logging

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from clustering.cluster import SpatialClusteringPipeline
from biomarkers.test_fullgene_analysis import ExerciseBiomarkerAnalyzer  
from annotation.annotation_enhanced import LiverSpatialAnnotationTool
from visualization.export_genes_to_csv import export_expression_matrices

def setup_logging(config):
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, config.get('logging', {}).get('level', 'INFO')),
        format=config.get('logging', {}).get('format', '%(asctime)s - %(levelname)s - %(message)s'),
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(config.get('logging', {}).get('log_file', 'analysis.log'))
        ]
    )
    return logging.getLogger(__name__)

def load_config(config_path):
    """Load analysis configuration from YAML file"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def run_clustering_analysis(config, samples, logger):
    """Run multi-method clustering analysis"""
    logger.info("Starting clustering analysis...")
    
    clustering_config = config.get('clustering', {})
    methods = clustering_config.get('methods', ['leiden'])
    
    results = {}
    for sample in samples:
        logger.info(f"Processing sample: {sample}")
        
        # Initialize clustering pipeline
        pipeline = SpatialClusteringPipeline(
            sample_name=sample,
            base_dir=config['data']['base_path']
        )
        
        # Run all clustering methods
        sample_results = pipeline.run_all_methods(methods)
        results[sample] = sample_results
        
        logger.info(f"Completed clustering for {sample}")
    
    logger.info("Clustering analysis completed")
    return results

def run_biomarker_discovery(config, logger):
    """Run exercise biomarker discovery"""
    logger.info("Starting biomarker discovery...")
    
    biomarker_config = config.get('biomarkers', {})
    
    # Initialize analyzer
    analyzer = ExerciseBiomarkerAnalyzer(
        results_dir=config['data']['base_path'],
        output_dir=config['data']['output_dir']
    )
    
    # Run ML analysis
    ml_methods = biomarker_config.get('ml_methods', ['logistic'])
    biomarkers = analyzer.discover_biomarkers(methods=ml_methods)
    
    logger.info("Biomarker discovery completed")
    return biomarkers

def run_cell_annotation(config, samples, logger):
    """Run cell type annotation"""
    logger.info("Starting cell type annotation...")
    
    annotation_config = config.get('annotation', {})
    
    results = {}
    for sample in samples:
        logger.info(f"Annotating sample: {sample}")
        
        # Initialize annotator
        annotator = LiverSpatialAnnotationTool(
            results_dir=config['data']['base_path'],
            target_sample=sample,
            **annotation_config.get('thresholds', {})
        )
        
        # Run annotation
        output_file = annotator.process_sample(sample)
        results[sample] = output_file
        
        logger.info(f"Completed annotation for {sample}")
    
    logger.info("Cell type annotation completed")
    return results

def generate_final_report(results, config, logger):
    """Generate comprehensive final report"""
    logger.info("Generating final report...")
    
    output_dir = Path(config['data']['output_dir'])
    report_file = output_dir / "analysis_summary_report.txt"
    
    with open(report_file, 'w') as f:
        f.write("SPATIAL TRANSCRIPTOMICS ANALYSIS REPORT\\n")
        f.write("="*50 + "\\n\\n")
        
        f.write("CONFIGURATION:\\n")
        f.write(f"- Samples: {config['data']['samples']}\\n")
        f.write(f"- Clustering methods: {config['clustering']['methods']}\\n")
        f.write(f"- ML methods: {config['biomarkers']['ml_methods']}\\n\\n")
        
        f.write("RESULTS SUMMARY:\\n")
        for analysis_type, analysis_results in results.items():
            f.write(f"\\n{analysis_type.upper()}:\\n")
            if isinstance(analysis_results, dict):
                for key, value in analysis_results.items():
                    f.write(f"  - {key}: {value}\\n")
            else:
                f.write(f"  - Results: {analysis_results}\\n")
    
    logger.info(f"Final report saved: {report_file}")

def main():
    """Main analysis pipeline"""
    parser = argparse.ArgumentParser(
        description="Run complete spatial transcriptomics analysis pipeline"
    )
    parser.add_argument(
        '--config', 
        default='config/analysis_config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--sample',
        help='Run analysis for specific sample only'
    )
    parser.add_argument(
        '--skip-clustering',
        action='store_true',
        help='Skip clustering analysis'
    )
    parser.add_argument(
        '--skip-biomarkers',
        action='store_true', 
        help='Skip biomarker discovery'
    )
    parser.add_argument(
        '--skip-annotation',
        action='store_true',
        help='Skip cell type annotation'
    )
    
    args = parser.parse_args()
    
    try:
        # Load configuration
        config = load_config(args.config)
        logger = setup_logging(config)
        
        logger.info("Starting spatial transcriptomics analysis pipeline")
        
        # Determine samples to process
        if args.sample:
            samples = [args.sample]
        else:
            all_samples = config['data']['samples']
            samples = all_samples['control'] + all_samples['exercise']
        
        logger.info(f"Processing samples: {samples}")
        
        # Store all results
        results = {}
        
        # 1. Clustering Analysis
        if not args.skip_clustering:
            clustering_results = run_clustering_analysis(config, samples, logger)
            results['clustering'] = clustering_results
        
        # 2. Biomarker Discovery
        if not args.skip_biomarkers:
            biomarker_results = run_biomarker_discovery(config, logger)
            results['biomarkers'] = biomarker_results
        
        # 3. Cell Type Annotation  
        if not args.skip_annotation:
            annotation_results = run_cell_annotation(config, samples, logger)
            results['annotation'] = annotation_results
        
        # 4. Export data
        logger.info("Exporting expression matrices...")
        export_expression_matrices(config['data']['base_path'])
        
        # 5. Generate final report
        generate_final_report(results, config, logger)
        
        logger.info("✅ Analysis pipeline completed successfully!")
        print(f"\\n✅ Analysis complete! Results saved to: {config['data']['output_dir']}")
        
    except Exception as e:
        logger.error(f"❌ Pipeline failed: {e}")
        print(f"\\n❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()