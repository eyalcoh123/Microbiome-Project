#!/usr/bin/env python3
"""
Compare two microbiome CSV files and compute distances (Bray Curtis, MSE, etc.) between their microbiome distributions for matching samples.
Usage:
    python3 compare_microbiome_files.py file1.csv file2.csv
"""
import sys
import pandas as pd
import numpy as np
from scipy.spatial.distance import braycurtis, cosine, euclidean
from sklearn.metrics import mean_squared_error, mean_absolute_error

# --- CONFIG ---
# You can update this list if your sample ID or microbiome columns change
SAMPLE_ID_COL = 'sample'

# Helper: Identify microbiome columns (assume all numeric columns except sample id and known metadata)
KNOWN_METADATA = set([
    'sample', 'sex', 'age', 'social_group', 'group_size', 'rain_month_mm', 'season',
    'hydro_year', 'month',
    'diet_PC1', 'diet_PC2', 'diet_PC3', 'diet_PC4', 'diet_PC5', 'diet_PC6', 'diet_PC7',
    'diet_PC8', 'diet_PC9', 'diet_PC10', 'diet_PC11', 'diet_PC12', 'diet_PC13'
])

def get_microbiome_columns(df):
    # Numeric columns not in known metadata
    return [col for col in df.columns if col not in KNOWN_METADATA and col != SAMPLE_ID_COL and np.issubdtype(df[col].dtype, np.number)]

def align_and_clean(df1, df2):
    # Check if both files have sample columns
    has_sample1 = SAMPLE_ID_COL in df1.columns
    has_sample2 = SAMPLE_ID_COL in df2.columns
    
    if has_sample1 and has_sample2:
        # Both have sample columns - align by sample ID
        common_samples = set(df1[SAMPLE_ID_COL]) & set(df2[SAMPLE_ID_COL])
        if not common_samples:
            raise ValueError("No matching sample IDs found between the two files.")
        # Filter and sort both by sample ID
        df1 = df1[df1[SAMPLE_ID_COL].isin(common_samples)].copy()
        df2 = df2[df2[SAMPLE_ID_COL].isin(common_samples)].copy()
        df1 = df1.sort_values(SAMPLE_ID_COL).reset_index(drop=True)
        df2 = df2.sort_values(SAMPLE_ID_COL).reset_index(drop=True)
        sample_ids = df1[SAMPLE_ID_COL].tolist()
    elif not has_sample1 and not has_sample2:
        # Neither has sample columns - align by row index
        print("Warning: Neither file has sample column. Aligning by row index.")
        min_rows = min(len(df1), len(df2))
        df1 = df1.head(min_rows).reset_index(drop=True)
        df2 = df2.head(min_rows).reset_index(drop=True)
        sample_ids = [f"row_{i}" for i in range(min_rows)]
    else:
        # One has sample column, one doesn't - this is problematic
        raise ValueError(f"One file has '{SAMPLE_ID_COL}' column, the other doesn't. Cannot align.")
    
    # Find common microbiome columns
    cols1 = set(get_microbiome_columns(df1))
    cols2 = set(get_microbiome_columns(df2))
    common_micro_cols = sorted(list(cols1 & cols2))
    if not common_micro_cols:
        raise ValueError("No common microbiome columns found between the two files.")
    
    # Subset to common columns
    X1 = df1[common_micro_cols].to_numpy()
    X2 = df2[common_micro_cols].to_numpy()
    return X1, X2, common_micro_cols, sample_ids

def compute_distances(X1, X2):
    n = X1.shape[0]
    bray = np.mean([braycurtis(X1[i], X2[i]) for i in range(n)])
    
    # Handle cosine similarity more robustly
    cosine_sims = []
    for i in range(n):
        try:
            cos_sim = 1 - cosine(X1[i], X2[i])
            if np.isnan(cos_sim) or np.isinf(cos_sim):
                cos_sim = 0.0  # Default to 0 if calculation fails
            cosine_sims.append(cos_sim)
        except:
            cosine_sims.append(0.0)  # Default to 0 if calculation fails
    cosine_sim = np.mean(cosine_sims)
    
    euclid = np.mean([euclidean(X1[i], X2[i]) for i in range(n)])
    mse = mean_squared_error(X1, X2)
    mae = mean_absolute_error(X1, X2)
    return {
        'bray_curtis_distance': bray,
        'cosine_similarity': cosine_sim,
        'euclidean_distance': euclid,
        'mse': mse,
        'mae': mae,
    }

def main():
    if len(sys.argv) != 3:
        print("Usage: python3 compare_microbiome_files.py file1.csv file2.csv")
        sys.exit(1)
    file1, file2 = sys.argv[1], sys.argv[2]
    print(f"Comparing: {file1} <-> {file2}")
    df1 = pd.read_csv(file1)
    df2 = pd.read_csv(file2)
    X1, X2, micro_cols, sample_ids = align_and_clean(df1, df2)
    print(f"Found {len(sample_ids)} matching samples and {len(micro_cols)} microbiome columns.")
    
    # Optionally, normalize rows to sum to 1 (compositional)
    X1 = np.maximum(X1, 0)
    X2 = np.maximum(X2, 0)
    
    # Handle division by zero - if a row sums to 0, use uniform distribution
    row_sums1 = X1.sum(axis=1, keepdims=True)
    row_sums2 = X2.sum(axis=1, keepdims=True)
    
    # Replace zero sums with 1 to avoid division by zero
    row_sums1[row_sums1 == 0] = 1
    row_sums2[row_sums2 == 0] = 1
    
    X1 = X1 / row_sums1
    X2 = X2 / row_sums2
    
    # Replace any remaining inf/NaN with 0
    X1 = np.nan_to_num(X1, nan=0.0, posinf=0.0, neginf=0.0)
    X2 = np.nan_to_num(X2, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Compute distances
    results = compute_distances(X1, X2)
    print("\n=== Distance Metrics ===")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

if __name__ == "__main__":
    main() 