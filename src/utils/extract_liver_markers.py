#!/usr/bin/env python3
"""
Extract Liver Cell Type Marker Database to CSV Format
====================================================
Extract the comprehensive liver cell type markers from annotation_enhanced.py
and save in standard bioinformatics formats for reference and analysis.
"""

import pandas as pd
from pathlib import Path
import json

def create_liver_marker_database():
    """Extract the liver marker database from annotation_enhanced.py"""
    
    # Recreate the liver markers database from the annotation script
    liver_markers = {
        # HEPATOCYTE ZONES - Based on Halpern et al. 2017, Ben-Moshe & Itzkovitz 2019
        'Hepatocyte_Zone1_Periportal': {
            'markers': ['Arg1', 'Cps1', 'Ass1', 'Asl', 'Otc',  # Urea cycle
                       'Pck1', 'G6pc', 'Fbp1',  # Gluconeogenesis
                       'Hal', 'Pah', 'Hpd', 'Sds',  # Amino acid metabolism
                       'Cpt1a', 'Cpt2', 'Acox1', 'Hmgcs2'],  # β-oxidation
            'description': 'Zone 1 periportal hepatocytes',
            'color': '#2E7D32',  # Dark green
            'functional_category': 'metabolism',
            'confidence_threshold': 0.6,
            'pathways': 'Urea cycle, Gluconeogenesis, Amino acid metabolism, β-oxidation'
        },
        
        'Hepatocyte_Zone2_Midzonal': {
            'markers': ['Cyp3a11', 'Cyp3a13', 'Cyp2c29', 'Cyp2d9',  # Phase I
                       'Ugt1a1', 'Sult2a1',  # Phase II
                       'Ces1g', 'Ces1d', 'Ephx1',  # Other enzymes
                       'Hamp', 'Igfbp2'],  # Zone 2 specific
            'description': 'Zone 2 midzonal hepatocytes',
            'color': '#1976D2',  # Blue
            'functional_category': 'metabolism',
            'confidence_threshold': 0.5,
            'pathways': 'Phase I/II drug metabolism, Xenobiotic processing'
        },
        
        'Hepatocyte_Zone3_Pericentral': {
            'markers': ['Glul', 'Cyp2e1', 'Cyp1a2', 'Oat',  # Classic zone 3
                       'Axin2', 'Lect2', 'Rnase4',  # Wnt targets
                       'Fasn', 'Acly', 'Scd1',  # Lipogenesis
                       'Gstm1', 'Gstm3', 'Gstp1'],  # Detox
            'description': 'Zone 3 pericentral hepatocytes',
            'color': '#D32F2F',  # Red
            'functional_category': 'metabolism',
            'confidence_threshold': 0.6,
            'pathways': 'Glutamine synthesis, Lipogenesis, Detoxification, Wnt signaling'
        },
        
        # KUPFFER CELLS - Based on Scott et al. 2016, Krenkel & Tacke 2017
        'Kupffer_TIM4_positive': {
            'markers': ['Timd4', 'Clec4f', 'Vsig4', 'Id3',  # TIM4+ specific
                       'Marco', 'Cd5l', 'Spic',  # Resident markers
                       'C1qa', 'C1qb', 'C1qc'],  # Complement
            'description': 'TIM4+ resident Kupffer cells',
            'color': '#7B1FA2',  # Purple
            'functional_category': 'immune',
            'confidence_threshold': 0.65,
            'pathways': 'Resident macrophage functions, Complement activation'
        },
        
        'Kupffer_TIM4_negative': {
            'markers': ['Cd68', 'Adgre1', 'Itgam',  # General macrophage
                       'Ccr2', 'Ly6c2', 'Cx3cr1',  # Monocyte-derived
                       'Lyz2', 'Csf1r', 'Cd163'],  # Other markers
            'description': 'TIM4- Kupffer cells',
            'color': '#8E24AA',  # Light purple
            'functional_category': 'immune',
            'confidence_threshold': 0.5,
            'pathways': 'Inflammatory macrophage functions, Monocyte recruitment'
        },
        
        # STELLATE CELLS - Based on Tsuchida & Friedman 2017
        'Stellate_Quiescent': {
            'markers': ['Lrat', 'Reln', 'Ecm1',  # Quiescent specific
                       'Des', 'Gfap', 'Vim',  # Intermediate filaments
                       'Pdgfrb', 'Hand2', 'Cygb'],  # Other markers
            'description': 'Quiescent hepatic stellate cells',
            'color': '#FF6F00',  # Orange
            'functional_category': 'structural',
            'confidence_threshold': 0.6,
            'pathways': 'Vitamin A storage, ECM homeostasis'
        },
        
        'Stellate_Activated': {
            'markers': ['Acta2', 'Col1a1', 'Col1a2',  # Activation markers
                       'Timp1', 'Mmp2', 'Mmp9',  # ECM remodeling
                       'Loxl2', 'Postn', 'Fn1'],  # Fibrosis
            'description': 'Activated stellate cells',
            'color': '#FF8F00',  # Light orange
            'functional_category': 'structural',
            'confidence_threshold': 0.6,
            'pathways': 'Fibrosis, ECM remodeling, Wound healing'
        },
        
        # ENDOTHELIAL CELLS - Based on Poisson et al. 2017
        'Endothelial_LSEC': {
            'markers': ['Lyve1', 'Stab1', 'Stab2',  # LSEC specific
                       'Fcgr2b', 'Clec14a', 'Mmrn1',  # LSEC markers
                       'Pecam1', 'Kdr', 'Flt1'],  # General endothelial
            'description': 'Liver sinusoidal endothelial cells',
            'color': '#0288D1',  # Light blue
            'functional_category': 'vascular',
            'confidence_threshold': 0.55,
            'pathways': 'Endocytosis, Fenestration, Immune surveillance'
        },
        
        'Endothelial_Central_Vein': {
            'markers': ['Rspo3', 'Wnt2', 'Wnt9b',  # Central vein specific
                       'Tbx3', 'Cdh13', 'Gpr182',  # CV markers
                       'Pecam1', 'Stab2'],  # Endothelial
            'description': 'Central vein endothelial cells',
            'color': '#E91E63',  # Pink
            'functional_category': 'vascular',
            'confidence_threshold': 0.6,
            'pathways': 'Wnt signaling, Central vein development'
        },
        
        'Endothelial_Portal_Vein': {
            'markers': ['Emcn', 'Dll4', 'Efnb2',  # Portal specific
                       'Hhex', 'Mafb', 'Gja4',  # PV markers
                       'Pecam1', 'Cdh5'],  # Endothelial
            'description': 'Portal vein endothelial cells',
            'color': '#3F51B5',  # Indigo
            'functional_category': 'vascular',
            'confidence_threshold': 0.55,
            'pathways': 'Portal circulation, Arterial specification'
        },
        
        # CHOLANGIOCYTES - Based on Banales et al. 2019
        'Cholangiocytes': {
            'markers': ['Krt19', 'Krt7', 'Epcam',  # Classic markers
                       'Sox9', 'Hnf1b', 'Onecut1',  # TFs
                       'Cftr', 'Aqp1', 'Spp1'],  # Functional
            'description': 'Bile duct epithelial cells',
            'color': '#00897B',  # Teal
            'functional_category': 'epithelial',
            'confidence_threshold': 0.65,
            'pathways': 'Bile formation, Ion transport, Epithelial barrier'
        },
        
        # T CELLS
        'T_Cells_CD4': {
            'markers': ['Cd3e', 'Cd3d', 'Cd4',  # Core markers
                       'Il2', 'Il4', 'Foxp3',  # Functional
                       'Tcra', 'Tcrb'],  # TCR
            'description': 'CD4+ T cells',
            'color': '#43A047',  # Green
            'functional_category': 'immune',
            'confidence_threshold': 0.5,
            'pathways': 'Helper T cell functions, Cytokine production'
        },
        
        'T_Cells_CD8': {
            'markers': ['Cd3e', 'Cd3d', 'Cd8a',  # Core markers
                       'Gzma', 'Gzmb', 'Prf1',  # Cytotoxic
                       'Tcra', 'Tcrb'],  # TCR
            'description': 'CD8+ T cells',
            'color': '#2E7D32',  # Dark green
            'functional_category': 'immune',
            'confidence_threshold': 0.5,
            'pathways': 'Cytotoxic T cell functions, Cell killing'
        },
        
        # NK AND NKT CELLS
        'NK_NKT_Cells': {
            'markers': ['Ncr1', 'Klrd1', 'Nkg7',  # NK markers
                       'Zbtb16', 'Cd1d', 'Mr1',  # NKT/MAIT
                       'Gzma', 'Gzmb'],  # Cytotoxic
            'description': 'NK and NKT cells',
            'color': '#5E35B1',  # Deep purple
            'functional_category': 'immune',
            'confidence_threshold': 0.5,
            'pathways': 'Natural killing, Innate immunity, Lipid recognition'
        },
        
        # B CELLS
        'B_Cells': {
            'markers': ['Cd19', 'Cd79a', 'Cd79b',  # Core markers
                       'Ms4a1', 'Pax5',  # B cell specific
                       'Ighm', 'Ighd'],  # Immunoglobulins
            'description': 'B lymphocytes',
            'color': '#1E88E5',  # Blue
            'functional_category': 'immune',
            'confidence_threshold': 0.5,
            'pathways': 'Antibody production, Humoral immunity'
        },
        
        # NEUTROPHILS
        'Neutrophils': {
            'markers': ['S100a8', 'S100a9', 'Ly6g',  # Core markers
                       'Mpo', 'Elane', 'Lcn2',  # Granule proteins
                       'Cxcr2', 'Itgam'],  # Surface
            'description': 'Neutrophils',
            'color': '#FDD835',  # Yellow
            'functional_category': 'immune',
            'confidence_threshold': 0.6,
            'pathways': 'Neutrophil degranulation, Bacterial killing'
        },
        
        # DENDRITIC CELLS
        'Dendritic_Cells': {
            'markers': ['Itgax', 'H2-Aa', 'H2-Ab1',  # Core markers
                       'Cd86', 'Cd80', 'Cd83',  # Activation
                       'Flt3', 'Zbtb46'],  # DC specific
            'description': 'Dendritic cells',
            'color': '#FB8C00',  # Orange
            'functional_category': 'immune',
            'confidence_threshold': 0.5,
            'pathways': 'Antigen presentation, T cell activation'
        },
        
        # PROGENITOR CELLS
        'Hepatic_Progenitors': {
            'markers': ['Lgr5', 'Sox9', 'Cd44',  # Stem markers
                       'Prom1', 'Thy1',  # Progenitor
                       'Afp', 'Dlk1'],  # Hepatoblast
            'description': 'Hepatic progenitor cells',
            'color': '#EC407A',  # Pink
            'functional_category': 'progenitor',
            'confidence_threshold': 0.55,
            'pathways': 'Stem cell maintenance, Liver regeneration'
        },
        
        # PORTAL FIBROBLASTS
        'Portal_Fibroblasts': {
            'markers': ['Thy1', 'Pdgfra', 'Col1a1',  # Fibroblast
                       'Dcn', 'Lum', 'Bgn',  # ECM
                       'Fbln1', 'Fbln2'],  # Elastin
            'description': 'Portal fibroblasts',
            'color': '#8D6E63',  # Brown
            'functional_category': 'structural',
            'confidence_threshold': 0.5,
            'pathways': 'Portal tract structure, ECM production'
        }
    }
    
    return liver_markers

def export_to_csv():
    """Export liver markers to standard CSV formats"""
    
    output_dir = Path("/Users/haley/code/bioinfo/R9_difference/liver_markers_database")
    output_dir.mkdir(exist_ok=True)
    
    liver_markers = create_liver_marker_database()
    
    # Format 1: Long format (one row per gene-celltype pair)
    long_format_data = []
    for cell_type, info in liver_markers.items():
        for gene in info['markers']:
            long_format_data.append({
                'cell_type': cell_type,
                'gene_symbol': gene,
                'description': info['description'],
                'functional_category': info['functional_category'],
                'confidence_threshold': info['confidence_threshold'],
                'pathways': info.get('pathways', ''),
                'hex_color': info['color']
            })
    
    long_df = pd.DataFrame(long_format_data)
    long_file = output_dir / "liver_markers_long_format.csv"
    long_df.to_csv(long_file, index=False)
    print(f"✓ Long format saved: {long_file}")
    
    # Format 2: Wide format (one row per cell type)
    wide_format_data = []
    for cell_type, info in liver_markers.items():
        row = {
            'cell_type': cell_type,
            'description': info['description'],
            'functional_category': info['functional_category'],
            'confidence_threshold': info['confidence_threshold'],
            'pathways': info.get('pathways', ''),
            'hex_color': info['color'],
            'n_markers': len(info['markers']),
            'marker_genes': '; '.join(info['markers'])
        }
        wide_format_data.append(row)
    
    wide_df = pd.DataFrame(wide_format_data)
    wide_file = output_dir / "liver_markers_wide_format.csv"
    wide_df.to_csv(wide_file, index=False)
    print(f"✓ Wide format saved: {wide_file}")
    
    # Format 3: Gene-centric (alphabetical by gene)
    gene_centric_data = []
    gene_to_celltypes = {}
    
    # Group by gene
    for cell_type, info in liver_markers.items():
        for gene in info['markers']:
            if gene not in gene_to_celltypes:
                gene_to_celltypes[gene] = []
            gene_to_celltypes[gene].append({
                'cell_type': cell_type,
                'description': info['description'],
                'category': info['functional_category']
            })
    
    # Create gene-centric format
    for gene in sorted(gene_to_celltypes.keys()):
        cell_types = gene_to_celltypes[gene]
        cell_type_names = [ct['cell_type'] for ct in cell_types]
        categories = list(set([ct['category'] for ct in cell_types]))
        
        gene_centric_data.append({
            'gene_symbol': gene,
            'n_cell_types': len(cell_types),
            'cell_types': '; '.join(cell_type_names),
            'functional_categories': '; '.join(categories),
            'specificity': 'Specific' if len(cell_types) == 1 else f'Shared ({len(cell_types)})'
        })
    
    gene_df = pd.DataFrame(gene_centric_data)
    gene_file = output_dir / "liver_markers_gene_centric.csv"
    gene_df.to_csv(gene_file, index=False)
    print(f"✓ Gene-centric format saved: {gene_file}")
    
    # Format 4: Functional category summary
    category_summary = []
    for category in set([info['functional_category'] for info in liver_markers.values()]):
        category_cell_types = [ct for ct, info in liver_markers.items() 
                              if info['functional_category'] == category]
        all_genes = []
        for ct in category_cell_types:
            all_genes.extend(liver_markers[ct]['markers'])
        unique_genes = list(set(all_genes))
        
        category_summary.append({
            'functional_category': category,
            'n_cell_types': len(category_cell_types),
            'cell_types': '; '.join(category_cell_types),
            'n_unique_genes': len(unique_genes),
            'n_total_markers': len(all_genes),
            'marker_genes': '; '.join(sorted(unique_genes))
        })
    
    category_df = pd.DataFrame(category_summary)
    category_file = output_dir / "liver_markers_by_category.csv"
    category_df.to_csv(category_file, index=False)
    print(f"✓ Category summary saved: {category_file}")
    
    # Format 5: References and metadata JSON
    metadata = {
        'database_name': 'Liver Spatial Transcriptomics Marker Database',
        'version': '9.0',
        'source_script': 'annotation_enhanced.py',
        'total_cell_types': len(liver_markers),
        'total_unique_genes': len(set([gene for info in liver_markers.values() for gene in info['markers']])),
        'functional_categories': list(set([info['functional_category'] for info in liver_markers.values()])),
        'references': [
            'Halpern et al. 2017 - Hepatocyte zonation',
            'Ben-Moshe & Itzkovitz 2019 - Liver zonation',
            'Scott et al. 2016 - Kupffer cells',
            'Krenkel & Tacke 2017 - Liver macrophages',
            'Tsuchida & Friedman 2017 - Stellate cells',
            'Poisson et al. 2017 - Liver endothelial cells',
            'Banales et al. 2019 - Cholangiocytes'
        ],
        'cell_types': {ct: info for ct, info in liver_markers.items()}
    }
    
    metadata_file = output_dir / "liver_markers_metadata.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata saved: {metadata_file}")
    
    # Summary statistics
    print(f"\n📊 DATABASE SUMMARY:")
    print(f"   • Total cell types: {len(liver_markers)}")
    print(f"   • Total unique genes: {len(set([gene for info in liver_markers.values() for gene in info['markers']]))}")
    print(f"   • Functional categories: {len(set([info['functional_category'] for info in liver_markers.values()]))}")
    print(f"   • Average markers per cell type: {sum(len(info['markers']) for info in liver_markers.values()) / len(liver_markers):.1f}")
    
    print(f"\n🗂️ FUNCTIONAL CATEGORIES:")
    for category in sorted(set([info['functional_category'] for info in liver_markers.values()])):
        count = sum(1 for info in liver_markers.values() if info['functional_category'] == category)
        print(f"   • {category}: {count} cell types")
    
    print(f"\n📁 FILES CREATED:")
    print(f"   • {long_file.name} - Long format (gene-celltype pairs)")
    print(f"   • {wide_file.name} - Wide format (one row per cell type)")
    print(f"   • {gene_file.name} - Gene-centric view")
    print(f"   • {category_file.name} - Functional category summary")
    print(f"   • {metadata_file.name} - Complete metadata and references")
    
    return output_dir

if __name__ == "__main__":
    export_to_csv()