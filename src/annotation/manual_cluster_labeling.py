#!/usr/bin/env python3
"""
Manual Cluster Labeling Tool
============================
Creates and manages manual cluster labels that can be edited and applied to
spatial visualization figures like the liver annotation.

Features:
- Creates editable JSON files for manual cluster labeling
- Generates spatial visualizations with manual labels
- Supports multiple clustering methods (SPAGCN, Leiden, BANKSY, COVET)
- Same tissue overlay style as annotation_enhanced.py
"""

import scanpy as sc
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path
import warnings
import json
from datetime import datetime
import anndata as ad
import logging
import argparse
from PIL import Image
from typing import Dict, List, Tuple

# Configure environment
warnings.filterwarnings('ignore')
sc.settings.verbosity = 1

# Configure plotting
plt.rcParams.update({
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'font.size': 10,
    'figure.facecolor': 'white',
    'axes.linewidth': 0.8,
    'axes.labelsize': 10,
    'axes.titlesize': 12,
})

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ManualClusterLabeler:
    """
    Tool for manual cluster labeling with editable records
    """
    
    def __init__(
        self, 
        results_dir: str = "/Users/haley/code/bioinfo/mini_result/4_model_revised",
        data_dir: str = "/Users/haley/code/bioinfo/r9_spatial_clear/data",
        target_sample: str = None
    ):
        self.results_dir = Path(results_dir)
        self.data_dir = Path(data_dir)
        self.target_sample = target_sample
        
        # Setup directories
        self._setup_directories()
        
        # Clustering methods
        self.clustering_methods = ['spagcn', 'leiden', 'banksy', 'covet']
        
        # Enhanced colors for better distinction (same as annotation_enhanced.py)
        self.distinct_colors = [
            '#FF0000', '#00FF00', '#0000FF', '#FFD700', '#FF00FF', '#00FFFF',  # Primary colors
            '#FFA500', '#800080', '#32CD32', '#FF1493', '#1E90FF', '#FF4500',  # Vibrant colors
            '#8A2BE2', '#DC143C', '#00CED1', '#FF6347', '#9370DB', '#3CB371',  # Distinct hues
            '#FF69B4', '#20B2AA', '#B22222', '#4169E1', '#228B22', '#DAA520'   # Additional colors
        ]
        
        logger.info(f"Manual Cluster Labeler initialized for sample: {target_sample}")
    
    def _setup_directories(self):
        """Setup working directories"""
        if self.target_sample:
            sample_dir = self.results_dir / self.target_sample.lower()
            if not sample_dir.exists():
                raise FileNotFoundError(f"Sample directory not found: {sample_dir}")
            
            self.results_dir = sample_dir
            self.output_dir = sample_dir / "manual_labeling"
            
            # Map to original data
            sample_mapping = {
                'a1': 'V11d01-368-A1',
                'b1': 'V11d01-368-B1', 
                'c1': 'V11d01-368-C1',
                'd1': 'V11d01-368-D1'
            }
            self.data_sample_dir = self.data_dir / sample_mapping[self.target_sample.lower()]
        else:
            self.output_dir = self.results_dir / "manual_labeling"
            self.data_sample_dir = None
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Output directory: {self.output_dir}")
    
    def create_or_load_label_record(self, adata) -> Dict:
        """
        Create or load the manual labeling record JSON file
        """
        record_file = self.output_dir / f"{self.target_sample}_manual_labels.json"
        
        if record_file.exists():
            logger.info(f"Loading existing label record: {record_file}")
            with open(record_file, 'r') as f:
                record = json.load(f)
            return record
        
        logger.info(f"Creating new label record: {record_file}")
        
        # Create initial record with all clusters
        record = {
            'sample': self.target_sample,
            'created_date': datetime.now().isoformat(),
            'last_modified': datetime.now().isoformat(),
            'description': 'Manual cluster labeling record - EDIT THE LABELS BELOW',
            'instructions': [
                '1. Edit the "manual_label" field for each cluster',
                '2. Use descriptive names like "Hepatocytes", "Kupffer cells", etc.',
                '3. Save this file and rerun the script to update visualizations',
                '4. The "confidence" field can be: "high", "medium", "low", or "unknown"'
            ],
            'methods': {}
        }
        
        # Add clusters for each method
        for method in self.clustering_methods:
            cluster_col = f'{method}_clusters'
            if cluster_col in adata.obs.columns:
                clusters = sorted(adata.obs[cluster_col].unique())
                record['methods'][method] = {
                    'n_clusters': len(clusters),
                    'clusters': {}
                }
                
                for cluster_id in clusters:
                    n_spots = np.sum(adata.obs[cluster_col] == cluster_id)
                    record['methods'][method]['clusters'][str(cluster_id)] = {
                        'manual_label': f'Cluster_{cluster_id}',  # Default label - USER SHOULD EDIT
                        'confidence': 'unknown',  # USER SHOULD EDIT: high/medium/low/unknown
                        'notes': '',  # USER CAN ADD NOTES
                        'n_spots': int(n_spots),
                        'auto_generated': True
                    }
        
        # Save initial record
        with open(record_file, 'w') as f:
            json.dump(record, f, indent=2, default=str)
        
        print(f"\n🎯 MANUAL LABELING RECORD CREATED!")
        print(f"📝 Edit this file to customize cluster labels:")
        print(f"   {record_file}")
        print(f"\n💡 Instructions:")
        print(f"   1. Open the JSON file in any text editor")
        print(f"   2. Edit 'manual_label' fields with your preferred names")
        print(f"   3. Set 'confidence' to: high/medium/low/unknown") 
        print(f"   4. Add 'notes' if desired")
        print(f"   5. Save and rerun this script")
        
        return record
    
    def load_tissue_image(self) -> np.ndarray:
        """Load high-resolution tissue image"""
        if not self.data_sample_dir:
            return None
        
        image_path = self.data_sample_dir / "outs" / "spatial" / "tissue_hires_image.png"
        
        if not image_path.exists():
            logger.warning(f"Tissue image not found: {image_path}")
            return None
        
        try:
            img = Image.open(image_path)
            logger.info(f"Loaded tissue image: {img.size}")
            return np.array(img)
        except Exception as e:
            logger.error(f"Error loading tissue image: {e}")
            return None
    
    def load_scale_factors(self) -> Dict:
        """Load spatial scale factors"""
        if not self.data_sample_dir:
            return {"tissue_hires_scalef": 1.0, "spot_diameter_fullres": 100}
        
        scale_path = self.data_sample_dir / "outs" / "spatial" / "scalefactors_json.json"
        
        if not scale_path.exists():
            logger.warning("Scale factors not found, using defaults")
            return {"tissue_hires_scalef": 1.0, "spot_diameter_fullres": 100}
        
        try:
            with open(scale_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading scale factors: {e}")
            return {"tissue_hires_scalef": 1.0, "spot_diameter_fullres": 100}
    
    def create_manual_labeled_visualization(self, adata, label_record) -> Path:
        """
        Create spatial visualization with manual labels (same style as annotation_enhanced.py)
        """
        logger.info(f"Creating manual labeled visualization for {self.target_sample}")
        
        # Load tissue image
        tissue_img = self.load_tissue_image()
        if tissue_img is None:
            logger.error("Cannot create visualization without tissue image")
            raise ValueError("Tissue image required for visualization")
        
        # Load scale factors
        scale_factors = self.load_scale_factors()
        scale = scale_factors.get("tissue_hires_scalef", 1.0)
        spot_diameter = scale_factors.get("spot_diameter_fullres", 132.8) * scale
        
        # Create figure (2x2 layout)
        fig, axes = plt.subplots(2, 2, figsize=(24, 18))
        axes = axes.flatten()
        
        # Get spatial coordinates
        spatial_coords = adata.obsm['spatial'] * scale
        
        # Process each clustering method
        for idx, method in enumerate(self.clustering_methods):
            ax = axes[idx]
            cluster_col = f'{method}_clusters'
            
            if cluster_col not in adata.obs.columns or method not in label_record['methods']:
                ax.text(0.5, 0.5, f'{method.upper()}\\nNot available',
                       ha='center', va='center', transform=ax.transAxes,
                       fontsize=14, fontweight='bold')
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            
            # Display tissue image
            ax.imshow(tissue_img, aspect='equal')
            
            # Get clusters and labels
            clusters = sorted(adata.obs[cluster_col].unique())
            method_labels = label_record['methods'][method]['clusters']
            
            # Plot clusters with manual labels
            legend_elements = []
            
            for i, cluster_id in enumerate(clusters):
                mask = adata.obs[cluster_col].astype(str) == str(cluster_id)
                if not np.any(mask):
                    continue
                
                coords = spatial_coords[mask]
                color = self.distinct_colors[i % len(self.distinct_colors)]
                
                # Plot spots with 1.3x larger size
                enlarged_spot_size = spot_diameter * 1.3
                ax.scatter(coords[:, 0], coords[:, 1],
                          c=[color], s=enlarged_spot_size,
                          alpha=0.7, edgecolors='white', linewidth=0.3)
                
                # Create legend entry with manual label
                cluster_info = method_labels.get(str(cluster_id), {})
                manual_label = cluster_info.get('manual_label', f'Cluster_{cluster_id}')
                confidence = cluster_info.get('confidence', 'unknown')
                
                # Confidence indicator
                if confidence == 'high':
                    conf_str = f" (0.95)"  # Show as high confidence number
                elif confidence == 'medium':
                    conf_str = f" (0.70)"  # Show as medium confidence
                elif confidence == 'low':
                    conf_str = f" (0.30)"  # Show as low confidence  
                else:
                    conf_str = f" (??)"    # Unknown confidence
                
                label = f"C{cluster_id}: {manual_label}{conf_str}"
                legend_elements.append(mpatches.Patch(color=color, label=label))
            
            # Formatting
            ax.set_title(f'{method.upper()} ({len(clusters)} clusters)',
                        fontsize=12, fontweight='bold')
            ax.set_xticks([])
            ax.set_yticks([])
            
            # Add legend
            if legend_elements:
                ax.legend(handles=legend_elements[:12],  # Limit entries
                         loc='center left', bbox_to_anchor=(1.02, 0.5),
                         fontsize=8, frameon=True, fancybox=True,
                         title=f'Manual Labels',
                         title_fontsize=9)
        
        # Overall title
        fig.suptitle(
            f'Manual Cluster Labels - {self.target_sample.upper()}\\n'
            f'Custom Annotations | Editable via JSON record',
            fontsize=16, fontweight='bold'
        )
        
        # Adjust layout
        plt.tight_layout()
        plt.subplots_adjust(top=0.93, right=0.85, wspace=0.3, hspace=0.2)
        
        # Save visualization
        output_file = self.output_dir / f"{self.target_sample}_manual_labeled_visualization.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        logger.info(f"Manual labeled visualization saved: {output_file}")
        return output_file
    
    def update_label_record_timestamp(self, record_file: Path):
        """Update the last_modified timestamp"""
        try:
            with open(record_file, 'r') as f:
                record = json.load(f)
            
            record['last_modified'] = datetime.now().isoformat()
            
            with open(record_file, 'w') as f:
                json.dump(record, f, indent=2, default=str)
                
        except Exception as e:
            logger.warning(f"Could not update timestamp: {e}")
    
    def process_sample(self) -> Tuple[Path, Path]:
        """Main processing pipeline"""
        logger.info(f"Starting manual labeling process for {self.target_sample}")
        
        try:
            # Load data
            h5ad_file = self.results_dir / f"{self.target_sample}_clustered_liver_optimized.h5ad"
            if not h5ad_file.exists():
                raise FileNotFoundError(f"Data file not found: {h5ad_file}")
            
            adata = ad.read_h5ad(h5ad_file)
            logger.info(f"Loaded data: {adata.n_obs} spots, {adata.n_vars} genes")
            
            # Create or load labeling record
            record = self.create_or_load_label_record(adata)
            record_file = self.output_dir / f"{self.target_sample}_manual_labels.json"
            
            # Create visualization
            viz_file = self.create_manual_labeled_visualization(adata, record)
            
            # Update timestamp
            self.update_label_record_timestamp(record_file)
            
            logger.info(f"Manual labeling process complete for {self.target_sample}")
            return record_file, viz_file
            
        except Exception as e:
            logger.error(f"Error processing {self.target_sample}: {e}")
            raise


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Manual Cluster Labeling Tool'
    )
    parser.add_argument('sample', help='Sample name (a1, b1, c1, d1)')
    parser.add_argument('--results-dir',
                       default='/Users/haley/code/bioinfo/mini_result/4_model_revised',
                       help='Directory with clustering results')
    parser.add_argument('--data-dir',
                       default='/Users/haley/code/bioinfo/r9_spatial_clear/data',
                       help='Directory with original spatial data')
    
    args = parser.parse_args()
    
    try:
        # Initialize tool
        labeler = ManualClusterLabeler(
            results_dir=args.results_dir,
            data_dir=args.data_dir,
            target_sample=args.sample
        )
        
        # Process sample
        record_file, viz_file = labeler.process_sample()
        
        print(f"\n✅ Manual labeling setup complete for {args.sample}")
        print(f"\n📝 EDIT LABELS HERE:")
        print(f"   {record_file}")
        print(f"\n🎨 VISUALIZATION:")
        print(f"   {viz_file}")
        print(f"\n🔄 WORKFLOW:")
        print(f"   1. Edit the JSON file with your cluster names")
        print(f"   2. Set confidence levels (high/medium/low/unknown)")
        print(f"   3. Run this script again to update the visualization")
        print(f"   4. Repeat until satisfied with labels")
        
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        print(f"\n❌ Error: {e}")
        raise


if __name__ == "__main__":
    main()