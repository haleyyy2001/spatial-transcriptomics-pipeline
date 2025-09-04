#!/usr/bin/env python3
"""
Comprehensive All-Gene Marker Dot Plot Analysis Tool
=====================================================
Creates comprehensive dot plots showing ALL marker genes for each cell type
across all clustering methods - in 2 very long comprehensive figures.

Features:
- Page 1: ALL key markers overview for all methods (4 panels)
- Page 2: ALL detailed markers for each cell type (tall comprehensive grid)
- No gene limiting - shows everything
- Multi-panel layout with extended height
"""

import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import numpy as np
from pathlib import Path
import warnings
import json
from datetime import datetime
import anndata as ad
import logging
import argparse
from collections import defaultdict

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Configure plotting
plt.rcParams['figure.dpi'] = 100  # Lower DPI for huge figures
plt.rcParams['savefig.dpi'] = 200  # Good quality for saving
plt.rcParams['font.size'] = 5  # Smaller font for fitting more
plt.rcParams['figure.facecolor'] = 'white'
warnings.filterwarnings('ignore')
sc.settings.verbosity = 1

class ComprehensiveMarkerAnalyzer:
    """
    Comprehensive marker dot plot analyzer - shows ALL genes
    """
    
    def __init__(self, results_dir: str = "/Users/haley/code/bioinfo/mini_result/4_model_revised", 
                 target_sample: str = None):
        
        self.results_dir = Path(results_dir)
        self.target_sample = target_sample
        
        # Setup directories
        if target_sample:
            sample_dir = self.results_dir / target_sample.lower()
            if not sample_dir.exists():
                raise FileNotFoundError(f"Sample directory not found: {sample_dir}")
            self.results_dir = sample_dir
            self.output_dir = sample_dir / "comprehensive_all_markers"
        else:
            self.output_dir = self.results_dir / "comprehensive_all_markers"
            
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # COMPLETE liver tissue marker database - ALL genes
        self.liver_markers = {
            'Zone1_Periportal': {
                'genes': ['Ass1', 'Cps1', 'Arg1', 'Hal', 'Pck1', 'G6pc', 'Fbp1', 'Cpt1a', 'Acadm', 
                         'Slc27a5', 'Asl', 'Otc', 'Nags', 'Gls2', 'Slc25a15', 'Pah', 'Hpd', 'Hgd',
                         'Fah', 'Tat', 'Hmgcs2', 'Bhmt', 'Cbs', 'Mtr', 'Mat1a', 'Gnmt', 'Ahcy',
                         'Aldh1b1', 'Aldh2', 'Adh5', 'Cyp2c29', 'Cyp2c37', 'Cyp2c38'],
                'description': 'Periportal hepatocytes - Zone 1',
                'color': '#8B4513'
            },
            'Zone2_Midzonal': {
                'genes': ['Gls2', 'Aldh1a1', 'Aldh1a7', 'Sds', 'Acsm3', 'Gstm1', 'Gstm3', 
                         'Cyp2c29', 'Cyp2a4', 'Aldh2', 'Adh1', 'Cyp3a11', 'Cyp3a13', 'Cyp2d9',
                         'Ugt1a1', 'Sult2a1', 'Ces1g', 'Ces1d', 'Ephx1', 'Hamp', 'Igfbp2',
                         'Afm', 'Ambp', 'Apcs', 'Bche', 'F2', 'Fgg', 'Kng1', 'Rbp4'],
                'description': 'Midzonal hepatocytes - Zone 2',
                'color': '#CD853F'
            },
            'Zone3_Pericentral': {
                'genes': ['Cyp2e1', 'Cyp1a2', 'Glul', 'Oat', 'Gls', 'Slc1a2', 'Fasn', 'Acc1', 
                         'Cyp3a11', 'Cyp2f2', 'Ugt1a1', 'Sult1a1', 'Gstp1', 'Axin2', 'Lect2',
                         'Rnase4', 'Acly', 'Scd1', 'Gstm2', 'Gsta1', 'Gsta2', 'Nqo1', 'Akr1b7',
                         'Akr1b8', 'Cbr1', 'Cbr3', 'Aldh3a1', 'Cyp4a10', 'Cyp4a14'],
                'description': 'Pericentral hepatocytes - Zone 3',
                'color': '#228B22'
            },
            'Kupffer_Cells': {
                'genes': ['Adgre1', 'Cd68', 'Clec4f', 'Vsig4', 'Tim4', 'Cd5l', 'Marco', 'Mrc1', 
                         'Fcgr1', 'C1qa', 'C1qb', 'C1qc', 'Ctss', 'Lyz2', 'Timd4', 'Id3', 'Spic',
                         'Ccr2', 'Ly6c2', 'Cx3cr1', 'Itgam', 'Cd163', 'Mertk', 'Axl', 'Tyro3',
                         'Cd86', 'Cd80', 'H2-Aa', 'H2-Ab1', 'Cd74', 'Ciita'],
                'description': 'Kupffer cells - liver macrophages',
                'color': '#DC143C'
            },
            'Hepatic_Stellate': {
                'genes': ['Lrat', 'Reln', 'Colec11', 'Ecm1', 'Acta2', 'Col1a1', 'Pdgfrb', 
                         'Des', 'Vim', 'Ng2', 'Col3a1', 'Fn1', 'Hand2', 'Cygb', 'Gfap',
                         'Timp1', 'Mmp2', 'Mmp9', 'Loxl2', 'Postn', 'Col1a2', 'Col4a1', 'Col5a1',
                         'Eln', 'Fbn1', 'Bgn', 'Dcn', 'Lum', 'Sparc', 'Ctgf'],
                'description': 'Hepatic stellate cells',
                'color': '#DAA520'
            },
            'LSEC': {
                'genes': ['Pecam1', 'Flt1', 'Kdr', 'Lyve1', 'Stabilin2', 'Fcgr2b', 'Dnase1l3', 
                         'Clec4g', 'Cd32b', 'Stab1', 'Tie1', 'Stab2', 'Clec14a', 'Mmrn1',
                         'Cd36', 'Plvap', 'Gpr182', 'Mrc1', 'Flt4', 'Nrp1', 'Nrp2', 'Tek',
                         'Cdh5', 'Vwf', 'Eng', 'Cd34', 'Cd93', 'Thbd', 'Procr'],
                'description': 'Liver sinusoidal endothelial cells',
                'color': '#4169E1'
            },
            'Central_Endothelial': {
                'genes': ['Pecam1', 'Cdh5', 'Wnt9b', 'Wnt2', 'Rspo3', 'Axin2', 'Tbx3', 
                         'Lgr5', 'Gpr182', 'Cd34', 'Cdh13', 'Dkk3', 'Znrf3', 'Rnf43',
                         'Fzd4', 'Fzd7', 'Lrp5', 'Lrp6', 'Ctnnb1', 'Apc', 'Tcf7', 'Lef1',
                         'Myc', 'Ccnd1', 'Jun', 'Fosl1', 'Sox17', 'Gja4'],
                'description': 'Central vein endothelial cells',
                'color': '#0000FF'
            },
            'Portal_Endothelial': {
                'genes': ['Pecam1', 'Cdh5', 'Nrp1', 'Efnb2', 'Sox17', 'Hey1', 'Dll4', 
                         'Notch4', 'Jag1', 'Ephb4', 'Emcn', 'Hhex', 'Mafb', 'Gja4',
                         'Gja5', 'Epha2', 'Ephb1', 'Ephb2', 'Sema3a', 'Sema3c', 'Vegfa',
                         'Vegfb', 'Vegfc', 'Pdgfb', 'Angpt1', 'Angpt2', 'Tie2'],
                'description': 'Portal vein endothelial cells',
                'color': '#1E90FF'
            },
            'Cholangiocytes': {
                'genes': ['Krt19', 'Krt7', 'Epcam', 'Sox9', 'Hnf1b', 'Cftr', 'Aqp1', 'Spp1', 
                         'Onecut1', 'Foxa2', 'Hnf4a', 'Tbx3', 'Pkhd1', 'Pkd1', 'Pkd2',
                         'Anxa4', 'Cldn4', 'Cldn7', 'Muc1', 'Cd24a', 'Prom1', 'Ncam1',
                         'Kit', 'Pdgfra', 'Tgfbr2', 'Smad4', 'Jag1', 'Notch2'],
                'description': 'Cholangiocytes - bile duct cells',
                'color': '#32CD32'
            },
            'Portal_Fibroblasts': {
                'genes': ['Col1a1', 'Col3a1', 'Pdgfra', 'Thy1', 'Vim', 'Fn1', 'Dcn', 
                         'Postn', 'Bgn', 'Lum', 'Fbln1', 'Fbln2', 'Mfap2', 'Mfap4',
                         'Eln', 'Fbn1', 'Fbn2', 'Lox', 'Loxl1', 'Loxl2', 'Serpine1',
                         'Serpine2', 'Timp1', 'Timp2', 'Mmp2', 'Mmp14', 'Tgfb1'],
                'description': 'Portal fibroblasts',
                'color': '#FFD700'
            },
            'T_Cells': {
                'genes': ['Cd3e', 'Cd3d', 'Cd4', 'Cd8a', 'Il7r', 'Lck', 'Cd3g', 'Tcra', 
                         'Tcrb', 'Cd28', 'Ctla4', 'Pdcd1', 'Lag3', 'Havcr2', 'Tigit',
                         'Il2', 'Il4', 'Il10', 'Ifng', 'Foxp3', 'Tbx21', 'Gata3', 'Rorc',
                         'Cd25', 'Cd127', 'Cd62l', 'Ccr7', 'Cd44', 'Cd69'],
                'description': 'T lymphocytes',
                'color': '#FF69B4'
            },
            'NK_Cells': {
                'genes': ['Klrb1c', 'Ncr1', 'Nkg7', 'Gzma', 'Gzmb', 'Prf1', 'Klrk1', 'Klrd1',
                         'Klrc1', 'Klrc2', 'Klra4', 'Klra8', 'Cd226', 'Cd96', 'Crtam',
                         'Ifng', 'Tnf', 'Ccl3', 'Ccl4', 'Ccl5', 'Xcl1', 'Fasl', 'Trail',
                         'Cd16', 'Cd56', 'Cd57', 'Cd94', 'Nkp30', 'Nkp44', 'Nkp46'],
                'description': 'Natural killer cells',
                'color': '#FF1493'
            },
            'B_Cells': {
                'genes': ['Cd19', 'Cd79a', 'Cd79b', 'Ms4a1', 'Pax5', 'Cd20', 'Ighm', 'Ighd',
                         'Cd21', 'Cd23', 'Cd38', 'Cd138', 'Cd27', 'Cd40', 'Cd86', 'Cd80',
                         'Bcl6', 'Prdm1', 'Xbp1', 'Irf4', 'Aicda', 'Bach2', 'Spib', 'Ebf1',
                         'Il6', 'Il10', 'Tgfb1', 'Cxcr4', 'Cxcr5', 'Ccr6', 'Ccr7'],
                'description': 'B lymphocytes',
                'color': '#BA55D3'
            },
            'Neutrophils': {
                'genes': ['S100a8', 'S100a9', 'Ly6g', 'Mpo', 'Elane', 'Lcn2', 'Camp', 'Ltf',
                         'Cxcr2', 'Itgam', 'Itgb2', 'Selp', 'Sell', 'Cd62l', 'Cd11b', 'Cd66b',
                         'Fcgr3', 'Fcgr2', 'Csf3r', 'Il1b', 'Il6', 'Tnf', 'Cxcl1', 'Cxcl2',
                         'Mmp8', 'Mmp9', 'Arg1', 'Nos2', 'Ncf1', 'Ncf2', 'Cybb'],
                'description': 'Neutrophils',
                'color': '#FFA500'
            },
            'Dendritic_Cells': {
                'genes': ['Itgax', 'H2-Aa', 'H2-Ab1', 'Cd86', 'Cd80', 'Cd83', 'Cd40', 'Cd74',
                         'Flt3', 'Zbtb46', 'Irf8', 'Irf4', 'Id2', 'Batf3', 'Xcr1', 'Clec9a',
                         'Cd1c', 'Cd141', 'Cd303', 'Cd304', 'Siglech', 'Bst2', 'Tcf4', 'Bcl11a',
                         'Il12a', 'Il12b', 'Il23a', 'Il27', 'Il10', 'Tgfb1', 'Ccr7', 'Ccl19'],
                'description': 'Dendritic cells',
                'color': '#FF4500'
            },
            'Progenitor_Cells': {
                'genes': ['Lgr5', 'Sox9', 'Cd44', 'Prom1', 'Thy1', 'Afp', 'Dlk1', 'Cd133',
                         'Cd24', 'Cd13', 'Cd90', 'Epcam', 'Ncam1', 'Kit', 'Sca1', 'Cd34',
                         'Nanog', 'Oct4', 'Sox2', 'Klf4', 'Myc', 'Lin28', 'Tbx3', 'Hnf4a',
                         'Foxa1', 'Foxa2', 'Gata4', 'Gata6', 'Hhex', 'Prox1'],
                'description': 'Hepatic progenitor cells',
                'color': '#9370DB'
            },
            'Mesothelial_Cells': {
                'genes': ['Msln', 'Wt1', 'Calb2', 'Krt8', 'Krt18', 'Upk3b', 'Upk1b', 'Lrrn4',
                         'Gpm6a', 'Fras1', 'Sulf1', 'Muc16', 'Cd200', 'Pdpn', 'Vim', 'Des',
                         'Acta2', 'Tagln', 'Cnn1', 'Myl9', 'Myh11', 'Tpm1', 'Tpm2', 'Flna'],
                'description': 'Mesothelial cells',
                'color': '#8B008B'
            }
        }
        
        # Clustering methods
        self.clustering_methods = ['spagcn', 'leiden', 'banksy', 'covet']
        
        logger.info(f"Comprehensive Marker Analyzer initialized for sample: {target_sample}")
        print(f"Comprehensive All-Gene Marker Analyzer initialized")
        print(f"Sample: {target_sample}")
        print(f"Output directory: {self.output_dir}")
        print(f"Total genes to analyze: {sum(len(ct['genes']) for ct in self.liver_markers.values())}")
    
    def create_page1_comprehensive_overview(self, adata):
        """
        Page 1: Comprehensive overview with ALL key markers for all clustering methods
        Creates a 2x2 grid showing dot plots for each method with many more genes
        """
        print("Creating Page 1: Comprehensive overview with ALL key markers...")
        
        # Collect ALL key genes - take first 5 from each cell type
        all_key_genes = []
        gene_to_celltype = {}
        
        for cell_type, info in self.liver_markers.items():
            available_genes = [g for g in info['genes'][:5] if g in adata.var_names]  # Top 5 per type
            for gene in available_genes:
                if gene not in all_key_genes:  # Avoid duplicates
                    all_key_genes.append(gene)
                    gene_to_celltype[gene] = cell_type.replace('_', ' ')
        
        print(f"  Total unique key genes for overview: {len(all_key_genes)}")
        
        # Calculate figure height based on number of genes
        n_genes = len(all_key_genes)
        gene_height = 0.15  # Height per gene in inches
        fig_height = max(20, n_genes * gene_height + 4)  # Minimum 20, scale with genes
        
        # Create figure with 2x2 subplots
        fig = plt.figure(figsize=(24, fig_height))
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.15, wspace=0.2)
        
        for idx, method in enumerate(self.clustering_methods):
            row = idx // 2
            col = idx % 2
            
            cluster_col = f'{method}_clusters'
            if cluster_col not in adata.obs.columns:
                logger.warning(f"No clustering results found for {method}")
                continue
            
            # Create subplot
            ax = fig.add_subplot(gs[row, col])
            
            try:
                # Get clusters
                clusters = sorted(adata.obs[cluster_col].unique())
                
                # Calculate expression matrix
                expr_matrix = []
                frac_matrix = []
                
                for cluster in clusters:
                    cluster_data = adata[adata.obs[cluster_col] == cluster]
                    
                    cluster_expr = []
                    cluster_frac = []
                    
                    for gene in all_key_genes:
                        if gene in adata.var_names:
                            gene_expr = cluster_data[:, gene].X
                            if hasattr(gene_expr, 'toarray'):
                                gene_expr = gene_expr.toarray().flatten()
                            
                            # Mean expression
                            mean_expr = np.mean(gene_expr)
                            cluster_expr.append(mean_expr)
                            
                            # Fraction expressing
                            frac = np.sum(gene_expr > 0) / len(gene_expr) * 100
                            cluster_frac.append(frac)
                        else:
                            cluster_expr.append(0)
                            cluster_frac.append(0)
                    
                    expr_matrix.append(cluster_expr)
                    frac_matrix.append(cluster_frac)
                
                expr_matrix = np.array(expr_matrix)
                frac_matrix = np.array(frac_matrix)
                
                # Normalize expression by gene (z-score)
                for j in range(expr_matrix.shape[1]):
                    col_data = expr_matrix[:, j]
                    if np.std(col_data) > 0:
                        expr_matrix[:, j] = (col_data - np.mean(col_data)) / np.std(col_data)
                
                # Create enhanced dot plot
                for i in range(len(clusters)):
                    for j in range(len(all_key_genes)):
                        size = frac_matrix[i, j] * 2  # Scale size
                        color_val = expr_matrix[i, j]
                        
                        if frac_matrix[i, j] > 1:  # Only plot if >1% expressed
                            # Normalize color value
                            norm_color = (color_val + 3) / 6  # Assuming z-scores mostly in [-3, 3]
                            norm_color = np.clip(norm_color, 0, 1)
                            
                            circle = plt.Circle((j, i), size/100, 
                                              color=plt.cm.RdBu_r(norm_color),
                                              alpha=0.8, edgecolors='black', linewidth=0.1)
                            ax.add_patch(circle)
                
                # Set labels and formatting
                ax.set_xlim(-0.5, len(all_key_genes) - 0.5)
                ax.set_ylim(-0.5, len(clusters) - 0.5)
                ax.set_xticks(range(len(all_key_genes)))
                ax.set_yticks(range(len(clusters)))
                
                # Gene labels with cell type colors
                gene_labels = []
                for gene in all_key_genes:
                    cell_type = gene_to_celltype.get(gene, '')
                    gene_labels.append(gene)
                
                ax.set_xticklabels(gene_labels, rotation=90, ha='center', fontsize=5)
                ax.set_yticklabels([f'C{c}' for c in clusters], fontsize=6)
                ax.set_title(f'{method.upper()} Clustering', fontsize=10, fontweight='bold')
                ax.set_xlabel('Marker Genes', fontsize=8)
                ax.set_ylabel('Clusters', fontsize=8)
                ax.grid(True, alpha=0.2, linestyle='--', linewidth=0.5)
                
                # Add vertical lines to separate cell types
                current_pos = 0
                for cell_type, info in self.liver_markers.items():
                    type_genes = [g for g in info['genes'][:5] if g in all_key_genes]
                    if type_genes:
                        current_pos += len(type_genes)
                        if current_pos < len(all_key_genes):
                            ax.axvline(x=current_pos - 0.5, color='gray', 
                                      linestyle='--', alpha=0.3, linewidth=0.5)
                
            except Exception as e:
                logger.error(f"Error creating overview for {method}: {e}")
                ax.text(0.5, 0.5, f'Error in {method}', ha='center', va='center')
        
        # Add overall title
        fig.suptitle(f'Sample {self.target_sample}: Comprehensive Key Markers Overview ({len(all_key_genes)} genes)', 
                    fontsize=14, fontweight='bold', y=0.99)
        
        # Add comprehensive legend with colorbar and size guide
        # Add colorbar for expression
        from matplotlib.colors import Normalize
        import matplotlib.cm as cm
        
        # Create colorbar axes
        cbar_ax = fig.add_axes([0.92, 0.7, 0.02, 0.2])  # [left, bottom, width, height]
        norm = Normalize(vmin=-2, vmax=2)  # Expression range
        cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap='RdBu_r'), cax=cbar_ax)
        cbar.set_label('Expression\n(z-score)', fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        
        # Add size legend
        size_ax = fig.add_axes([0.92, 0.3, 0.06, 0.3])  # Size legend area
        size_ax.set_xlim(0, 1)
        size_ax.set_ylim(0, 1)
        size_ax.axis('off')
        
        # Size legend circles
        sizes = [10, 25, 50, 75, 100]  # % expressing
        y_positions = [0.8, 0.6, 0.4, 0.2, 0.1]
        for i, (size, y_pos) in enumerate(zip(sizes, y_positions)):
            circle_size = size/80  # Match dotplot scaling
            circle = plt.Circle((0.3, y_pos), circle_size/100, color='gray', alpha=0.7)
            size_ax.add_patch(circle)
            size_ax.text(0.5, y_pos, f'{size}%', va='center', fontsize=6)
        
        size_ax.text(0.5, 0.95, '% Cells\nExpressing', ha='center', fontsize=7, fontweight='bold')
        
        # Main legend text
        fig.text(0.5, 0.01, 'Dot size = % cells expressing gene | Dot color = normalized expression level', 
                ha='center', fontsize=8, style='italic')
        
        # Save page 1
        output_file = self.output_dir / f"{self.target_sample}_all_markers_page1_overview.png"
        plt.savefig(output_file, dpi=200, bbox_inches='tight', facecolor='white')
        plt.savefig(output_file.with_suffix('.pdf'), dpi=200, bbox_inches='tight', facecolor='white')
        plt.close()
        
        logger.info(f"Created Page 1: {output_file}")
        return output_file
    
    def create_page2_all_genes_detailed(self, adata):
        """
        Page 2: ALL genes for ALL cell types across all methods
        Creates a very tall grid showing comprehensive markers
        """
        print("Creating Page 2: ALL genes detailed analysis...")
        
        # Calculate total genes and figure dimensions
        total_cell_types = len(self.liver_markers)
        max_genes = max(len(info['genes']) for info in self.liver_markers.values())
        
        # Height calculation: more space per cell type - make taller
        height_per_celltype = max_genes * 0.2 + 1.5  # 0.2 inch per gene + spacing (increased)
        total_height = height_per_celltype * total_cell_types / 4 + 6  # Divide by 4 for 4 columns
        
        print(f"  Total cell types: {total_cell_types}")
        print(f"  Maximum genes per type: {max_genes}")
        print(f"  Figure height: {total_height} inches")
        
        # Create figure with grid layout - 4 columns for methods
        n_methods = len(self.clustering_methods)
        n_rows = total_cell_types  # One row per cell type
        
        fig = plt.figure(figsize=(28, total_height))
        gs = gridspec.GridSpec(n_rows, n_methods, figure=fig, hspace=0.3, wspace=0.25)
        
        # Process each cell type
        for type_idx, (cell_type, info) in enumerate(self.liver_markers.items()):
            
            # Get ALL genes for this cell type that exist in data
            all_genes = [g for g in info['genes'] if g in adata.var_names]
            
            if not all_genes:
                print(f"  Warning: No genes found for {cell_type}")
                continue
            
            print(f"  Processing {cell_type}: {len(all_genes)} genes")
            
            for method_idx, method in enumerate(self.clustering_methods):
                cluster_col = f'{method}_clusters'
                if cluster_col not in adata.obs.columns:
                    continue
                
                # Create subplot
                ax = fig.add_subplot(gs[type_idx, method_idx])
                
                try:
                    # Get clusters
                    clusters = sorted(adata.obs[cluster_col].unique())
                    
                    # Calculate expression matrix for ALL genes
                    expr_matrix = []
                    frac_matrix = []
                    
                    for cluster in clusters:
                        cluster_data = adata[adata.obs[cluster_col] == cluster]
                        
                        cluster_expr = []
                        cluster_frac = []
                        
                        for gene in all_genes:
                            gene_expr = cluster_data[:, gene].X
                            if hasattr(gene_expr, 'toarray'):
                                gene_expr = gene_expr.toarray().flatten()
                            
                            mean_expr = np.mean(gene_expr)
                            cluster_expr.append(mean_expr)
                            
                            frac = np.sum(gene_expr > 0) / len(gene_expr) * 100
                            cluster_frac.append(frac)
                        
                        expr_matrix.append(cluster_expr)
                        frac_matrix.append(cluster_frac)
                    
                    expr_matrix = np.array(expr_matrix)
                    frac_matrix = np.array(frac_matrix)
                    
                    # Normalize expression
                    expr_norm = np.zeros_like(expr_matrix)
                    for j in range(expr_matrix.shape[1]):
                        col_data = expr_matrix[:, j]
                        if np.std(col_data) > 0:
                            expr_norm[:, j] = (col_data - np.mean(col_data)) / np.std(col_data)
                        else:
                            expr_norm[:, j] = 0
                    
                    # Create proper dotplot (no heatmap background)
                    # Add dots with size and color encoding
                    for i in range(len(clusters)):
                        for j in range(len(all_genes)):
                            frac_expr = frac_matrix[i, j]
                            mean_expr = expr_norm[i, j]
                            
                            if frac_expr > 1:  # Only show if > 1% expressing
                                # Scale dot size based on fraction expressing
                                dot_size = max(5, frac_expr * 1.5)  # Minimum size 5, scale up
                                
                                # Color based on expression level
                                norm_color = (mean_expr + 2) / 4  # Normalize to [0,1]
                                norm_color = np.clip(norm_color, 0, 1)
                                
                                ax.scatter(i, j, s=dot_size, 
                                         c=plt.cm.RdBu_r(norm_color),
                                         alpha=0.8, edgecolors='black', linewidth=0.2)
                                
                                # Add percentage text for high expression
                                if frac_expr > 50:
                                    ax.text(i, j, f'{int(frac_expr)}%', 
                                           ha='center', va='center', 
                                           fontsize=3, color='white', fontweight='bold')
                    
                    # Set labels
                    ax.set_xticks(range(len(clusters)))
                    ax.set_yticks(range(len(all_genes)))
                    ax.set_xticklabels([f'C{c}' for c in clusters], fontsize=5)
                    ax.set_yticklabels(all_genes, fontsize=4)
                    
                    # Add titles and labels
                    if type_idx == 0:
                        ax.set_title(f'{method.upper()}', fontsize=8, fontweight='bold')
                    
                    if method_idx == 0:
                        cell_type_clean = cell_type.replace('_', ' ')
                        ax.set_ylabel(f'{cell_type_clean}\n({len(all_genes)} genes)', 
                                     fontsize=7, fontweight='bold')
                    
                    # Add grid for clarity
                    ax.set_xticks(np.arange(-0.5, len(clusters), 1), minor=True)
                    ax.set_yticks(np.arange(-0.5, len(all_genes), 1), minor=True)
                    ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.1, alpha=0.2)
                    
                except Exception as e:
                    logger.error(f"Error creating detailed plot for {cell_type} {method}: {e}")
                    ax.text(0.5, 0.5, 'Error', ha='center', va='center')
        
        # Add overall title
        total_genes = sum(len([g for g in info['genes'] if g in adata.var_names]) 
                         for info in self.liver_markers.values())
        fig.suptitle(f'Sample {self.target_sample}: ALL Genes Comprehensive Analysis ({total_genes} total genes)', 
                    fontsize=14, fontweight='bold', y=0.995)
        
        # Add comprehensive legend
        # Add colorbar for expression  
        from matplotlib.colors import Normalize
        import matplotlib.cm as cm
        
        cbar_ax = fig.add_axes([0.92, 0.85, 0.02, 0.1])
        norm = Normalize(vmin=-2, vmax=2)
        cbar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap='RdBu_r'), cax=cbar_ax)
        cbar.set_label('Expression\n(z-score)', fontsize=8)
        cbar.ax.tick_params(labelsize=6)
        
        # Add size legend  
        size_ax = fig.add_axes([0.92, 0.6, 0.06, 0.2])
        size_ax.set_xlim(0, 1)
        size_ax.set_ylim(0, 1)
        size_ax.axis('off')
        
        sizes = [10, 30, 60, 100]
        y_positions = [0.8, 0.6, 0.4, 0.2]
        for size, y_pos in zip(sizes, y_positions):
            dot_size = max(5, size * 1.5)
            size_ax.scatter(0.3, y_pos, s=dot_size, color='gray', alpha=0.7, edgecolors='black', linewidth=0.1)
            size_ax.text(0.5, y_pos, f'{size}%', va='center', fontsize=6)
        
        size_ax.text(0.5, 0.95, '% Expressing', ha='center', fontsize=7, fontweight='bold')
        
        fig.text(0.5, 0.005, 'Dot size = % cells expressing | Dot color = normalized expression', 
                ha='center', fontsize=7, style='italic')
        
        # Save page 2
        output_file = self.output_dir / f"{self.target_sample}_all_markers_page2_detailed.png"
        plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
        
        # Also save as PDF (might be very large)
        pdf_file = output_file.with_suffix('.pdf')
        print(f"  Saving PDF version (this may take a moment)...")
        plt.savefig(pdf_file, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()
        
        logger.info(f"Created Page 2: {output_file}")
        return output_file
    
    def analyze_sample(self, sample_name):
        """
        Perform comprehensive all-gene marker analysis
        """
        logger.info(f"Starting comprehensive all-gene analysis for sample: {sample_name}")
        print(f"\nStarting comprehensive ALL-GENE marker analysis for sample: {sample_name}")
        print("This will create 2 very comprehensive pages with ALL genes")
        
        try:
            # Load clustered data
            h5ad_file = self.results_dir / f"{sample_name}_clustered_liver_optimized.h5ad"
            if not h5ad_file.exists():
                logger.error(f"Clustered data not found: {h5ad_file}")
                return
            
            adata = ad.read_h5ad(h5ad_file)
            logger.info(f"Loaded data: {adata.n_obs} spots, {adata.n_vars} genes")
            print(f"Loaded data: {adata.n_obs} spots, {adata.n_vars} genes")
            
            # Count available genes
            total_available = 0
            for cell_type, info in self.liver_markers.items():
                available = sum(1 for g in info['genes'] if g in adata.var_names)
                total_available += available
                print(f"  {cell_type}: {available}/{len(info['genes'])} genes available")
            
            print(f"\nTotal genes available for analysis: {total_available}")
            
            # Create the two comprehensive pages
            page1_file = self.create_page1_comprehensive_overview(adata)
            page2_file = self.create_page2_all_genes_detailed(adata)
            
            # Save analysis summary
            summary = {
                'sample_name': sample_name,
                'analysis_date': datetime.now().isoformat(),
                'n_spots': adata.n_obs,
                'n_genes': adata.n_vars,
                'clustering_methods': self.clustering_methods,
                'cell_types_analyzed': list(self.liver_markers.keys()),
                'total_genes_analyzed': total_available,
                'genes_per_cell_type': {
                    ct: sum(1 for g in info['genes'] if g in adata.var_names)
                    for ct, info in self.liver_markers.items()
                },
                'output_files': {
                    'page1_overview': str(page1_file),
                    'page2_all_genes': str(page2_file)
                }
            }
            
            summary_file = self.output_dir / f"{sample_name}_all_genes_summary.json"
            with open(summary_file, 'w') as f:
                json.dump(summary, f, indent=2)
            
            print(f"\n✅ Comprehensive all-gene analysis completed!")
            print(f"📄 Page 1 (Key genes overview): {page1_file.name}")
            print(f"📄 Page 2 (ALL genes detailed): {page2_file.name}")
            print(f"📊 Total genes analyzed: {total_available}")
            print(f"📁 Output directory: {self.output_dir}")
            print(f"📋 Summary: {summary_file.name}")
            
            return page1_file, page2_file
            
        except Exception as e:
            logger.error(f"Error analyzing sample {sample_name}: {e}")
            raise

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Comprehensive ALL-Gene Marker Dot Plot Analysis')
    parser.add_argument('sample', help='Sample name (a1, b1, c1, d1)')
    parser.add_argument('--results-dir', default='/Users/haley/code/bioinfo/mini_result/4_model_revised',
                       help='Results directory path')
    
    args = parser.parse_args()
    
    try:
        # Initialize analyzer
        analyzer = ComprehensiveMarkerAnalyzer(
            results_dir=args.results_dir,
            target_sample=args.sample
        )
        
        # Perform analysis
        page1, page2 = analyzer.analyze_sample(args.sample)
        
        print(f"\n🎯 COMPREHENSIVE ALL-GENE ANALYSIS COMPLETED")
        print(f"📊 Generated 2 comprehensive pages:")
        print(f"   • Page 1: Overview with top genes from all cell types")
        print(f"   • Page 2: EVERY gene for EVERY cell type (very tall figure)")
        print(f"\n💡 Both PDF and PNG versions saved")
        print(f"📈 All clustering methods and ALL genes included")
        print(f"⚠️  Note: Page 2 is very tall to accommodate all genes")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise

if __name__ == "__main__":
    main()