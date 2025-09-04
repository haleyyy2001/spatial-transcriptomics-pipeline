#!/usr/bin/env python3

import pandas as pd
from collections import Counter
from pathlib import Path

def find_consensus_genes():
    """Find genes that appear in top 30 lists of 3 or 4 methods."""
    
    results_dir = Path("/Users/haley/code/bioinfo/R9_difference/exercise_biomarker_discovery")
    
    # Load top 30 genes from each method
    methods = ['logisticregression', 'randomforest', 'xgboost', 'svc']
    all_genes = []
    method_genes = {}
    
    for method in methods:
        file_path = results_dir / f"top_30_genes_{method}.csv"
        df = pd.read_csv(file_path)
        top_30_genes = df['gene'].head(30).tolist()
        method_genes[method] = top_30_genes
        all_genes.extend(top_30_genes)
        print(f"{method.upper()}: {len(top_30_genes)} genes")
    
    # Count how many methods each gene appears in
    gene_counts = Counter(all_genes)
    
    # Find genes that appear in 3 or 4 methods
    consensus_3_or_4 = []
    consensus_4_only = []
    consensus_3_only = []
    
    for gene, count in gene_counts.items():
        if count >= 3:
            methods_with_gene = [method for method, genes in method_genes.items() if gene in genes]
            consensus_3_or_4.append({
                'gene': gene,
                'method_count': count,
                'methods': ', '.join(methods_with_gene)
            })
            
            if count == 4:
                consensus_4_only.append(gene)
            elif count == 3:
                consensus_3_only.append(gene)
    
    # Sort by method count (descending)
    consensus_3_or_4.sort(key=lambda x: x['method_count'], reverse=True)
    
    print("\n" + "="*80)
    print("CONSENSUS GENES - APPEARING IN 3 OR 4 METHODS")
    print("="*80)
    
    if consensus_4_only:
        print(f"\n🎯 GENES IN ALL 4 METHODS ({len(consensus_4_only)}):")
        for gene in consensus_4_only:
            print(f"  ★ {gene}")
    else:
        print("\n🎯 GENES IN ALL 4 METHODS: None")
    
    if consensus_3_only:
        print(f"\n📈 GENES IN 3 METHODS ({len(consensus_3_only)}):")
        for gene in consensus_3_only:
            methods_list = [method for method, genes in method_genes.items() if gene in genes]
            print(f"  • {gene} ({', '.join(methods_list)})")
    else:
        print("\n📈 GENES IN 3 METHODS: None")
    
    print(f"\n📊 TOTAL CONSENSUS GENES (3+ methods): {len(consensus_3_or_4)}")
    
    # Create detailed DataFrame
    if consensus_3_or_4:
        consensus_df = pd.DataFrame(consensus_3_or_4)
        
        # Add rankings from each method
        for method in methods:
            method_df = pd.read_csv(results_dir / f"top_30_genes_{method}.csv")
            method_rankings = dict(zip(method_df['gene'], method_df['rank']))
            consensus_df[f'{method}_rank'] = consensus_df['gene'].map(method_rankings)
            consensus_df[f'{method}_importance'] = consensus_df['gene'].map(dict(zip(method_df['gene'], method_df['importance'])))
        
        # Save results
        output_file = results_dir / 'consensus_genes_3plus_methods.csv'
        consensus_df.to_csv(output_file, index=False)
        print(f"\n💾 Detailed results saved: {output_file}")
        
        # Show detailed table
        print("\n" + "="*120)
        print("DETAILED CONSENSUS GENE ANALYSIS")
        print("="*120)
        print(f"{'Gene':<15} {'Methods':<8} {'LR_Rank':<8} {'RF_Rank':<8} {'XGB_Rank':<9} {'SVM_Rank':<9} {'Found_In':<30}")
        print("-"*120)
        
        for _, row in consensus_df.iterrows():
            lr_rank = f"{row['logisticregression_rank']:.0f}" if pd.notna(row['logisticregression_rank']) else "-"
            rf_rank = f"{row['randomforest_rank']:.0f}" if pd.notna(row['randomforest_rank']) else "-"
            xgb_rank = f"{row['xgboost_rank']:.0f}" if pd.notna(row['xgboost_rank']) else "-"
            svm_rank = f"{row['svc_rank']:.0f}" if pd.notna(row['svc_rank']) else "-"
            
            print(f"{row['gene']:<15} {row['method_count']:<8} {lr_rank:<8} {rf_rank:<8} {xgb_rank:<9} {svm_rank:<9} {row['methods']:<30}")
    
    return consensus_3_or_4

if __name__ == "__main__":
    consensus_genes = find_consensus_genes()