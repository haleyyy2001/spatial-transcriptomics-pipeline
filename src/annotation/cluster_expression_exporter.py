#!/usr/bin/env python3
"""
Cluster Expression Data Exporter for LLM Analysis
===============================================
Extracts detailed numerical data for each cluster that can be used
by LLM tools to predict tissue types based on gene expression patterns.

Output: Detailed JSON with mean expression and percentage expressing 
for each gene in each cluster across all methods.
"""

import scanpy as sc
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
import json
from datetime import datetime
import anndata as ad
import logging
import argparse
from collections import defaultdict
from typing import Dict, List, Tuple

# Configure environment
warnings.filterwarnings('ignore')
sc.settings.verbosity = 1

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ClusterExpressionExporter:
    """
    Export detailed cluster expression data for LLM analysis
    """
    
    def __init__(
        self, 
        results_dir: str = "/Users/haley/code/bioinfo/mini_result/4_model_revised",
        target_sample: str = None
    ):
        self.results_dir = Path(results_dir)
        self.target_sample = target_sample
        
        # Setup directories
        if target_sample:
            sample_dir = self.results_dir / target_sample.lower()
            if not sample_dir.exists():
                raise FileNotFoundError(f"Sample directory not found: {sample_dir}")
            self.results_dir = sample_dir
            self.output_dir = sample_dir / "llm_analysis_data"
        else:
            self.output_dir = self.results_dir / "llm_analysis_data"
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Liver cell type markers for reference
        self.liver_markers = {
            'Zone1_Periportal': {
                'genes': ['Ass1', 'Cps1', 'Arg1', 'Hal', 'Pck1', 'G6pc', 'Fbp1', 'Cpt1a', 'Acadm', 'Asl', 'Otc', 'Pah', 'Hpd', 'Sds', 'Cpt2', 'Acox1', 'Hmgcs2'],
                'description': 'Zone 1 periportal hepatocytes - gluconeogenesis, urea cycle'
            },
            'Zone2_Midzonal': {
                'genes': ['Cyp3a11', 'Cyp3a13', 'Cyp2c29', 'Cyp2d9', 'Ugt1a1', 'Sult2a1', 'Ces1g', 'Ces1d', 'Ephx1', 'Hamp', 'Igfbp2', 'Gls2', 'Aldh1a1', 'Aldh1a7', 'Acsm3', 'Gstm1', 'Gstm3'],
                'description': 'Zone 2 midzonal hepatocytes - drug metabolism'
            },
            'Zone3_Pericentral': {
                'genes': ['Glul', 'Cyp2e1', 'Cyp1a2', 'Oat', 'Axin2', 'Lect2', 'Rnase4', 'Fasn', 'Acly', 'Scd1', 'Gstm1', 'Gstm3', 'Gstp1', 'Gls', 'Slc1a2', 'Acc1'],
                'description': 'Zone 3 pericentral hepatocytes - detoxification, glutamine synthesis'
            },
            'Kupffer_TIM4_positive': {
                'genes': ['Timd4', 'Clec4f', 'Vsig4', 'Id3', 'Marco', 'Cd5l', 'Spic', 'C1qa', 'C1qb', 'C1qc', 'Adgre1', 'Cd68'],
                'description': 'TIM4+ resident Kupffer cells - liver macrophages'
            },
            'Kupffer_TIM4_negative': {
                'genes': ['Cd68', 'Adgre1', 'Itgam', 'Ccr2', 'Ly6c2', 'Cx3cr1', 'Lyz2', 'Csf1r', 'Cd163', 'Fcgr3', 'Mrc1'],
                'description': 'TIM4- Kupffer cells - infiltrating macrophages'
            },
            'Stellate_Quiescent': {
                'genes': ['Lrat', 'Reln', 'Ecm1', 'Des', 'Gfap', 'Vim', 'Pdgfrb', 'Hand2', 'Cygb', 'Colec11'],
                'description': 'Quiescent hepatic stellate cells - vitamin A storage'
            },
            'Stellate_Activated': {
                'genes': ['Acta2', 'Col1a1', 'Col1a2', 'Timp1', 'Mmp2', 'Mmp9', 'Loxl2', 'Postn', 'Fn1', 'Pdgfra'],
                'description': 'Activated stellate cells - fibrosis'
            },
            'Endothelial_LSEC': {
                'genes': ['Lyve1', 'Stab1', 'Stab2', 'Fcgr2b', 'Clec14a', 'Mmrn1', 'Pecam1', 'Kdr', 'Flt1', 'Dnase1l3'],
                'description': 'Liver sinusoidal endothelial cells'
            },
            'Endothelial_Central_Vein': {
                'genes': ['Rspo3', 'Wnt2', 'Wnt9b', 'Tbx3', 'Cdh13', 'Gpr182', 'Pecam1', 'Stab2', 'Wnt9a', 'Axin2'],
                'description': 'Central vein endothelial cells'
            },
            'Endothelial_Portal_Vein': {
                'genes': ['Emcn', 'Dll4', 'Efnb2', 'Hhex', 'Mafb', 'Gja4', 'Pecam1', 'Cdh5', 'Sox17', 'Hey1'],
                'description': 'Portal vein endothelial cells'
            },
            'Cholangiocytes': {
                'genes': ['Krt19', 'Krt7', 'Epcam', 'Sox9', 'Hnf1b', 'Onecut1', 'Cftr', 'Aqp1', 'Spp1', 'Krt18'],
                'description': 'Bile duct epithelial cells'
            },
            'T_Cells_CD4': {
                'genes': ['Cd3e', 'Cd3d', 'Cd4', 'Il2', 'Il4', 'Foxp3', 'Tcra', 'Tcrb', 'Lck', 'Il7r'],
                'description': 'CD4+ T cells'
            },
            'T_Cells_CD8': {
                'genes': ['Cd3e', 'Cd3d', 'Cd8a', 'Gzma', 'Gzmb', 'Prf1', 'Tcra', 'Tcrb', 'Ccl5', 'Ifng'],
                'description': 'CD8+ T cells - cytotoxic'
            },
            'NK_NKT_Cells': {
                'genes': ['Ncr1', 'Klrd1', 'Nkg7', 'Zbtb16', 'Cd1d', 'Mr1', 'Gzma', 'Gzmb', 'Klrb1c', 'Prf1'],
                'description': 'NK and NKT cells'
            },
            'B_Cells': {
                'genes': ['Cd19', 'Cd79a', 'Cd79b', 'Ms4a1', 'Pax5', 'Ighm', 'Ighd', 'Cd22', 'Fcmr'],
                'description': 'B lymphocytes'
            },
            'Neutrophils': {
                'genes': ['S100a8', 'S100a9', 'Ly6g', 'Mpo', 'Elane', 'Lcn2', 'Cxcr2', 'Itgam', 'Camp', 'Ltf'],
                'description': 'Neutrophils'
            },
            'Dendritic_Cells': {
                'genes': ['Itgax', 'H2-Aa', 'H2-Ab1', 'Cd86', 'Cd80', 'Cd83', 'Flt3', 'Zbtb46', 'Ccr7', 'Il12b'],
                'description': 'Dendritic cells'
            },
            'Hepatic_Progenitors': {
                'genes': ['Lgr5', 'Sox9', 'Cd44', 'Prom1', 'Thy1', 'Afp', 'Dlk1', 'Epcam', 'Cd133'],
                'description': 'Hepatic progenitor cells'
            },
            'Portal_Fibroblasts': {
                'genes': ['Thy1', 'Pdgfra', 'Col1a1', 'Dcn', 'Lum', 'Bgn', 'Fbln1', 'Fbln2', 'Col3a1', 'Vim', 'Fn1'],
                'description': 'Portal fibroblasts'
            }
        }
        
        self.clustering_methods = ['spagcn', 'leiden', 'banksy', 'covet']
        
        logger.info(f"Cluster Expression Exporter initialized for sample: {target_sample}")
    
    def calculate_cluster_expression(self, adata, cluster_mask, gene_list):
        """
        Calculate mean expression and % expressing for genes in a cluster
        """
        if not np.any(cluster_mask):
            return {}
        
        cluster_data = adata[cluster_mask]
        results = {}
        
        for gene in gene_list:
            if gene in adata.var_names:
                gene_expr = cluster_data[:, gene].X
                if hasattr(gene_expr, 'toarray'):
                    gene_expr = gene_expr.toarray().flatten()
                
                mean_expr = float(np.mean(gene_expr))
                pct_expressing = float(np.sum(gene_expr > 0) / len(gene_expr) * 100)
                
                results[gene] = {
                    'mean_expression': mean_expr,
                    'percent_expressing': pct_expressing,
                    'max_expression': float(np.max(gene_expr)),
                    'std_expression': float(np.std(gene_expr))
                }
        
        return results
    
    def export_cluster_data(self, adata) -> Dict:
        """
        Export detailed cluster expression data for all methods
        """
        logger.info("Extracting cluster expression data for LLM analysis")
        
        export_data = {
            'sample': self.target_sample,
            'export_date': datetime.now().isoformat(),
            'n_spots': int(adata.n_obs),
            'n_genes': int(adata.n_vars),
            'description': 'Detailed cluster expression data for LLM-based tissue type prediction',
            'cell_type_markers': {},
            'clustering_results': {}
        }
        
        # Add marker information
        for cell_type, info in self.liver_markers.items():
            available_genes = [g for g in info['genes'] if g in adata.var_names]
            export_data['cell_type_markers'][cell_type] = {
                'description': info['description'],
                'marker_genes': available_genes,
                'n_markers_available': len(available_genes),
                'n_markers_total': len(info['genes'])
            }
        
        # Process each clustering method
        for method in self.clustering_methods:
            cluster_col = f'{method}_clusters'
            if cluster_col not in adata.obs.columns:
                continue
            
            logger.info(f"Processing {method} clusters...")
            
            clusters = sorted(adata.obs[cluster_col].unique())
            method_data = {
                'n_clusters': len(clusters),
                'clusters': {}
            }
            
            for cluster_id in clusters:
                cluster_mask = adata.obs[cluster_col] == cluster_id
                n_spots = int(np.sum(cluster_mask))
                
                cluster_info = {
                    'cluster_id': str(cluster_id),
                    'n_spots': n_spots,
                    'percent_of_sample': float(n_spots / adata.n_obs * 100),
                    'marker_expression': {}
                }
                
                # Calculate expression for each cell type's markers
                for cell_type, markers_info in self.liver_markers.items():
                    available_genes = [g for g in markers_info['genes'] if g in adata.var_names]
                    if len(available_genes) > 0:
                        expr_results = self.calculate_cluster_expression(adata, cluster_mask, available_genes)
                        
                        # Calculate summary scores
                        if expr_results:
                            mean_exprs = [data['mean_expression'] for data in expr_results.values()]
                            pct_exprs = [data['percent_expressing'] for data in expr_results.values()]
                            
                            cluster_info['marker_expression'][cell_type] = {
                                'genes': expr_results,
                                'summary': {
                                    'mean_expression_avg': float(np.mean(mean_exprs)),
                                    'mean_expression_max': float(np.max(mean_exprs)),
                                    'percent_expressing_avg': float(np.mean(pct_exprs)),
                                    'percent_expressing_max': float(np.max(pct_exprs)),
                                    'n_genes_above_1pct': int(np.sum([p > 1 for p in pct_exprs])),
                                    'n_genes_above_10pct': int(np.sum([p > 10 for p in pct_exprs])),
                                    'marker_coverage': float(len(available_genes) / len(markers_info['genes']))
                                }
                            }
                
                method_data['clusters'][str(cluster_id)] = cluster_info
            
            export_data['clustering_results'][method] = method_data
        
        return export_data
    
    def create_llm_prompt_data(self, cluster_data) -> Dict:
        """
        Create a simplified version optimized for LLM analysis
        """
        logger.info("Creating LLM-optimized summary")
        
        llm_data = {
            'sample': self.target_sample,
            'analysis_for': 'LLM-based tissue type prediction',
            'instructions': [
                "For each cluster, analyze the marker expression patterns",
                "Compare against the cell_type_reference to identify the most likely tissue type",
                "Consider both mean_expression and percent_expressing values",
                "Higher values indicate stronger evidence for that cell type"
            ],
            'cell_type_reference': {},
            'cluster_analysis': {}
        }
        
        # Add simplified reference
        for cell_type, info in self.liver_markers.items():
            llm_data['cell_type_reference'][cell_type] = info['description']
        
        # Simplified cluster data
        for method, method_data in cluster_data['clustering_results'].items():
            llm_data['cluster_analysis'][method] = {}
            
            for cluster_id, cluster_info in method_data['clusters'].items():
                cluster_summary = {
                    'n_spots': cluster_info['n_spots'],
                    'top_cell_type_matches': {}
                }
                
                # Rank cell types by summary scores
                cell_type_scores = []
                for cell_type, marker_data in cluster_info['marker_expression'].items():
                    summary = marker_data['summary']
                    # Combined score: mean expression * percent expressing * coverage
                    score = (summary['mean_expression_avg'] * 
                            summary['percent_expressing_avg'] * 
                            summary['marker_coverage'])
                    
                    cell_type_scores.append({
                        'cell_type': cell_type,
                        'score': score,
                        'mean_expr': summary['mean_expression_avg'],
                        'pct_expr': summary['percent_expressing_avg'],
                        'coverage': summary['marker_coverage'],
                        'genes_above_10pct': summary['n_genes_above_10pct']
                    })
                
                # Sort by score and take top 5
                cell_type_scores.sort(key=lambda x: x['score'], reverse=True)
                for rank, ct_data in enumerate(cell_type_scores[:5]):
                    cluster_summary['top_cell_type_matches'][f'rank_{rank+1}'] = ct_data
                
                llm_data['cluster_analysis'][method][cluster_id] = cluster_summary
        
        return llm_data
    
    def process_sample(self) -> List[str]:
        """
        Main processing pipeline - now creates separate files for each method
        """
        logger.info(f"Starting cluster expression export for {self.target_sample}")
        
        # Load data
        h5ad_file = self.results_dir / f"{self.target_sample}_clustered_liver_optimized.h5ad"
        if not h5ad_file.exists():
            raise FileNotFoundError(f"Data file not found: {h5ad_file}")
        
        adata = ad.read_h5ad(h5ad_file)
        logger.info(f"Loaded data: {adata.n_obs} spots, {adata.n_vars} genes")
        
        # Export detailed data (combined for reference)
        detailed_data = self.export_cluster_data(adata)
        detailed_file = self.output_dir / f"{self.target_sample}_detailed_cluster_expression_COMBINED.json"
        with open(detailed_file, 'w') as f:
            json.dump(detailed_data, f, indent=2, default=str)
        
        created_files = [str(detailed_file)]
        
        # Create separate files for each clustering method
        for method in self.clustering_methods:
            if method in detailed_data['clustering_results']:
                method_data = {
                    'sample': self.target_sample,
                    'method': method.upper(),
                    'export_date': datetime.now().isoformat(),
                    'n_spots': detailed_data['n_spots'],
                    'n_genes': detailed_data['n_genes'],
                    'description': f'Detailed cluster expression data for {method.upper()} clustering method',
                    'cell_type_markers': detailed_data['cell_type_markers'],
                    'clustering_results': detailed_data['clustering_results'][method]
                }
                
                # Save method-specific detailed file
                method_detailed_file = self.output_dir / f"{self.target_sample}_{method}_detailed_expression.json"
                with open(method_detailed_file, 'w') as f:
                    json.dump(method_data, f, indent=2, default=str)
                created_files.append(str(method_detailed_file))
                
                # Create method-specific LLM file
                method_llm_data = self.create_method_llm_data(method_data)
                method_llm_file = self.output_dir / f"{self.target_sample}_{method}_llm_analysis.json"
                with open(method_llm_file, 'w') as f:
                    json.dump(method_llm_data, f, indent=2, default=str)
                created_files.append(str(method_llm_file))
        
        logger.info(f"Export complete for {self.target_sample}")
        return created_files
    
    def create_method_llm_data(self, method_data) -> Dict:
        """
        Create LLM-optimized data for a single method
        """
        method = method_data['method'].lower()
        
        llm_data = {
            'sample': method_data['sample'],
            'clustering_method': method_data['method'],
            'analysis_for': f'LLM-based tissue type prediction using {method_data["method"]} clustering',
            'instructions': [
                f"Analyze {method_data['method']} cluster expression patterns to predict tissue types",
                "Each cluster shows expression data for liver cell type markers",
                "Higher mean_expression and percent_expressing indicate stronger evidence",
                "Use the cell_type_reference for tissue type descriptions",
                "Provide confidence levels and supporting evidence"
            ],
            'cell_type_reference': {},
            'cluster_analysis': {}
        }
        
        # Add cell type reference
        for cell_type, info in self.liver_markers.items():
            llm_data['cell_type_reference'][cell_type] = info['description']
        
        # Process clusters for this method
        clusters = method_data['clustering_results']['clusters']
        for cluster_id, cluster_info in clusters.items():
            cluster_summary = {
                'cluster_id': cluster_id,
                'n_spots': cluster_info['n_spots'],
                'percent_of_sample': cluster_info['percent_of_sample'],
                'top_cell_type_matches': {}
            }
            
            # Initialize cluster in analysis
            llm_data['cluster_analysis'][cluster_id] = cluster_summary
            
            # Rank cell types by expression evidence
            cell_type_scores = []
            for cell_type, marker_data in cluster_info['marker_expression'].items():
                summary = marker_data['summary']
                # Enhanced scoring with multiple factors
                expression_score = summary['mean_expression_avg']
                breadth_score = summary['percent_expressing_avg'] / 100
                coverage_score = summary['marker_coverage']
                strong_genes = summary['n_genes_above_10pct']
                
                # Combined evidence score
                combined_score = (expression_score * breadth_score * coverage_score + 
                                strong_genes * 0.1)
                
                cell_type_scores.append({
                    'cell_type': cell_type,
                    'evidence_score': round(combined_score, 6),
                    'mean_expression': round(summary['mean_expression_avg'], 4),
                    'percent_expressing': round(summary['percent_expressing_avg'], 2),
                    'marker_coverage': round(summary['marker_coverage'], 3),
                    'strong_markers': summary['n_genes_above_10pct'],
                    'total_markers': len(marker_data['genes'])
                })
            
            # Sort by evidence score and take top 8
            cell_type_scores.sort(key=lambda x: x['evidence_score'], reverse=True)
            for rank, ct_data in enumerate(cell_type_scores[:8]):
                # Add interpretation
                if ct_data['evidence_score'] > 0.1:
                    confidence = "HIGH"
                elif ct_data['evidence_score'] > 0.05:
                    confidence = "MEDIUM" 
                elif ct_data['evidence_score'] > 0.01:
                    confidence = "LOW"
                else:
                    confidence = "VERY_LOW"
                
                ct_data['confidence_level'] = confidence
                llm_data['cluster_analysis'][cluster_id]['top_cell_type_matches'][f'rank_{rank+1}'] = ct_data
        
        return llm_data


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Export cluster expression data for LLM analysis'
    )
    parser.add_argument('sample', help='Sample name (a1, b1, c1, d1)')
    parser.add_argument('--results-dir',
                       default='/Users/haley/code/bioinfo/mini_result/4_model_revised',
                       help='Directory with clustering results')
    
    args = parser.parse_args()
    
    try:
        # Initialize exporter
        exporter = ClusterExpressionExporter(
            results_dir=args.results_dir,
            target_sample=args.sample
        )
        
        # Export data
        created_files = exporter.process_sample()
        
        print(f"\n✅ Cluster expression data exported for {args.sample}")
        print(f"\n📁 FILES CREATED ({len(created_files)} total):")
        
        # Organize files by type
        combined_files = [f for f in created_files if 'COMBINED' in f]
        detailed_files = [f for f in created_files if 'detailed_expression' in f and 'COMBINED' not in f]
        llm_files = [f for f in created_files if 'llm_analysis' in f]
        
        if combined_files:
            print(f"\n📊 COMBINED REFERENCE:")
            for f in combined_files:
                print(f"   {f}")
        
        if detailed_files:
            print(f"\n🔬 DETAILED DATA BY METHOD:")
            for f in detailed_files:
                method = Path(f).stem.split('_')[1]  # Extract method name
                print(f"   {method.upper()}: {f}")
        
        if llm_files:
            print(f"\n🤖 LLM ANALYSIS BY METHOD:")
            for f in llm_files:
                method = Path(f).stem.split('_')[1]  # Extract method name  
                print(f"   {method.upper()}: {f}")
        
        print(f"\n💡 USAGE:")
        print(f"   • Use method-specific LLM files with ChatGPT/Claude")
        print(f"   • Each method now has separate, focused analysis")
        print(f"   • Compare predictions across different clustering approaches")
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        print(f"\n❌ Error: {e}")
        raise


if __name__ == "__main__":
    main()