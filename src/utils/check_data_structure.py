#!/usr/bin/env python3

import scanpy as sc

# Load one sample to check structure
adata = sc.read_h5ad('/Users/haley/code/bioinfo/mini_result/4_model_revised/a1/a1_clustered_liver_optimized.h5ad')

print('Main adata:')
print(f'  Shape: {adata.shape}')
print(f'  Obs columns: {list(adata.obs.columns)}')
print(f'  Has raw: {adata.raw is not None}')
print(f'  X type: {type(adata.X)}')

if adata.raw is not None:
    print(f'  Raw shape: {adata.raw.shape}')
    print(f'  Raw type: {type(adata.raw)}')
    print(f'  Raw has obs: {hasattr(adata.raw, "obs")}')
    if hasattr(adata.raw, 'obs') and adata.raw.obs is not None:
        print(f'  Raw obs columns: {list(adata.raw.obs.columns)}')