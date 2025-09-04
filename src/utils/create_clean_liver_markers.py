#!/usr/bin/env python3
"""
Create Clean Liver Markers CSV
==============================
Create a simplified, clean version of the liver markers database
with only essential columns for easy reference.
"""

import pandas as pd
from pathlib import Path

def create_clean_markers_csv():
    """Create a clean, simplified liver markers CSV"""
    
    # Read the existing wide format file
    input_file = Path("/Users/haley/code/bioinfo/R9_difference/liver_markers_database/liver_markers_wide_format.csv")
    output_dir = Path("/Users/haley/code/bioinfo/R9_difference/liver_markers_database")
    
    # Load data
    df = pd.read_csv(input_file)
    
    # Select only the requested columns
    clean_df = df[['cell_type', 'description', 'functional_category', 'n_markers', 'marker_genes']].copy()
    
    # Clean up cell type names (remove underscores, make more readable)
    clean_df['cell_type_clean'] = clean_df['cell_type'].str.replace('_', ' ')
    
    # Reorder columns
    clean_df = clean_df[['cell_type', 'cell_type_clean', 'description', 'functional_category', 'n_markers', 'marker_genes']]
    
    # Sort by functional category, then by cell type
    clean_df = clean_df.sort_values(['functional_category', 'cell_type_clean'])
    
    # Save clean version
    output_file = output_dir / "liver_markers_clean.csv"
    clean_df.to_csv(output_file, index=False)
    
    print(f"✓ Clean liver markers saved: {output_file}")
    print(f"✓ Columns: {list(clean_df.columns)}")
    print(f"✓ Shape: {clean_df.shape[0]} cell types × {clean_df.shape[1]} columns")
    
    # Show preview
    print(f"\n📋 PREVIEW:")
    print(clean_df[['cell_type_clean', 'functional_category', 'n_markers']].head(10).to_string(index=False))
    
    # Create an even simpler version with just core columns
    minimal_df = clean_df[['cell_type', 'description', 'functional_category', 'n_markers', 'marker_genes']].copy()
    minimal_file = output_dir / "liver_markers_minimal.csv"
    minimal_df.to_csv(minimal_file, index=False)
    
    print(f"\n✓ Minimal version (your exact request): {minimal_file}")
    
    return output_file, minimal_file

if __name__ == "__main__":
    clean_file, minimal_file = create_clean_markers_csv()