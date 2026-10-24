import os, re, shutil
import pandas as pd
import numpy as np
from tfopt.local.config.constants import INPUT3, INPUT1, INPUT4


def min_max_normalize(df, custom_max=None):
    """
    Row-wise (per-sample) min-max normalize time-series columns starting with 'x'.

    Args:
        df (pd.DataFrame): Input DataFrame with time-series columns (x1-xN).
        custom_max (float, optional): If given, used as max for all rows.

    Returns:
        pd.DataFrame: Normalized DataFrame with same shape.
    """
    df = df.copy()
    time_cols = [col for col in df.columns if col.startswith("x")]
    data = df[time_cols].to_numpy(dtype=float)

    row_min = np.min(data, axis=1, keepdims=True)
    if custom_max is not None:
        denom = (custom_max - row_min)
    else:
        row_max = np.max(data, axis=1, keepdims=True)
        denom = (row_max - row_min)

    normalized = (data - row_min) / denom
    df[time_cols] = normalized

    return df


def load_expression_data(filename=INPUT3):
    """
    Loads gene expression (mRNA) data.

    Args:
        filename (str): Path to the CSV file containing mRNA data.

    Returns:
        - gene_ids: List of gene identifiers (strings).
        - expression_matrix: Matrix of gene expression data (numpy array).
        - time_cols: List of time columns (excluding "GeneID").
    """
    df = pd.read_csv(filename)
    from processing.cleanup import validate_timeseries
    validate_timeseries(df, ["GeneID"])
    # Normalize for high unscaled variability
    # Exists often
    # df = min_max_normalize(df)
    gene_ids = df["GeneID"].astype(str).tolist()
    time_cols = [col for col in df.columns if col != "GeneID"]
    expression_matrix = df[time_cols].to_numpy(dtype=float)
    return gene_ids, expression_matrix, time_cols


def load_tf_protein_data(filename=INPUT1):
    """
    Loads TF protein data along with PSite information.

    Args:
        filename (str): Path to the CSV file containing TF protein data.
    Returns:
        - tf_ids: List of TF identifiers (strings).
        - tf_protein: Dictionary mapping TF identifiers to their protein data (numpy array).
        - tf_psite_data: Dictionary mapping TF identifiers to their phosphorylation site data (list of numpy arrays).
        - tf_psite_labels: Dictionary mapping TF identifiers to their phosphorylation site labels (list of strings).
        - time_cols: List of time columns (excluding "GeneID" and "Psite").
    """
    expr_gene_ids, expression_matrix, expr_time_cols = load_expression_data()
    df = pd.read_csv(filename)
    from processing.cleanup import validate_timeseries
    validate_timeseries(df, ["GeneID", "Psite"])
    # Normalize for high unscaled variability
    # Exists often
    # df = min_max_normalize(df)
    tf_protein = {}
    tf_psite_data = {}
    tf_psite_labels = {}
    # Original time columns from TF data (should be 14 columns)
    orig_time_cols = [col for col in df.columns if col not in ["GeneID", "Psite"]]
    # Use only time points from index 5 onward (i.e. last 9 time points) if available.
    # To match the expression data, we need to ensure the same number of time points.
    if len(orig_time_cols) >= 14:
        time_cols = orig_time_cols[5:]
    else:
        time_cols = orig_time_cols
    for _, row in df.iterrows():
        tf = str(row["GeneID"]).strip()
        psite = str(row["Psite"]).strip()
        if not psite.startswith(("S_", "Y_", "T_")):
            continue  # Skip psite values that don't start with S_, Y_, or T_
        vals = row[orig_time_cols].to_numpy(dtype=float)
        vals = vals[5:] if len(orig_time_cols) >= 14 else vals
        if tf not in tf_protein:
            tf_protein[tf] = vals
            tf_psite_data[tf] = []
            tf_psite_labels[tf] = []
        else:
            tf_psite_data[tf].append(vals)
            tf_psite_labels[tf].append(psite)

    # Add expression data to tf_protein (only if not already present)
    for gene_id, expr_vals in zip(expr_gene_ids, expression_matrix):
        if gene_id not in tf_protein:
            tf_protein[gene_id] = expr_vals
            tf_psite_data[gene_id] = []
            tf_psite_labels[gene_id] = []

    tf_ids = list(tf_protein.keys())

    return tf_ids, tf_protein, tf_psite_data, tf_psite_labels, time_cols


def load_regulation(filename=INPUT4):
    """
    Returns a mapping from target gene to its source transcription factors.

    Args:
        filename (str): Path to the CSV file containing regulation data.
    Returns:
        - reg_map: Dictionary mapping gene identifiers to lists of TF identifiers.
    """
    from processing.map import regulation_map
    return regulation_map(pd.read_csv(filename))


def summarize_stats(input3=INPUT3, input1=INPUT1, input4=INPUT4):
    """
    Summarizes statistics for the expression data (input3) and TF protein data (input1).

    Args:
        input3 (str): Path to the expression data CSV file.
        input1 (str): Path to the TF protein data CSV file.
        input4 (str): Path to the mapping file CSV.
    """
    # Load input3: expression data
    expr_df = pd.read_csv(input3)
    expr_data = expr_df.drop(columns=["GeneID"])

    print("=== Expression Data (input3) — Full Dataset ===")
    print(f"Global min: {expr_data.values.min():.4f}")
    print(f"Global max: {expr_data.values.max():.4f}")
    print(f"Global std: {expr_data.values.std():.4f}")
    print(f"Global var: {expr_data.values.var():.4f}")
    print("\nTime-wise stats:")
    print(expr_data.agg(['min', 'max', 'std', 'var']).T)

    # Load input1: TF protein data
    prot_df = pd.read_csv(input1)
    time_cols = [col for col in prot_df.columns if col not in ["GeneID", "Psite"]]
    prot_data = prot_df[time_cols]

    print("\n=== TF Protein Data (input1) — Full Dataset ===")
    print(f"Global min: {prot_data.values.min():.4f}")
    print(f"Global max: {prot_data.values.max():.4f}")
    print(f"Global std: {prot_data.values.std():.4f}")
    print(f"Global var: {prot_data.values.var():.4f}")
    print("\nTime-wise stats:")
    print(prot_data.agg(['min', 'max', 'std', 'var']).T)

    # Load mapping from input4
    map_df = pd.read_csv(input4)
    expr_subset = expr_df[expr_df["GeneID"].isin(map_df["Source"])]
    prot_subset = prot_df[prot_df["GeneID"].isin(map_df["Target"])]

    print("\n=== Expression Data — Subset from input4 ===")
    expr_data_sub = expr_subset.drop(columns=["GeneID"])
    print(f"Global min: {expr_data_sub.values.min():.4f}")
    print(f"Global max: {expr_data_sub.values.max():.4f}")
    print(f"Global std: {expr_data_sub.values.std():.4f}")
    print(f"Global var: {expr_data_sub.values.var():.4f}")
    print("\nTime-wise stats:")
    print(expr_data_sub.agg(['min', 'max', 'std', 'var']).T)

    print("\n=== TF Protein Data — Subset from input4 ===")
    prot_data_sub = prot_subset[time_cols]
    print(f"Global min: {prot_data_sub.values.min():.4f}")
    print(f"Global max: {prot_data_sub.values.max():.4f}")
    print(f"Global std: {prot_data_sub.values.std():.4f}")
    print(f"Global var: {prot_data_sub.values.var():.4f}")
    print("\nTime-wise stats:")
    print(prot_data_sub.agg(['min', 'max', 'std', 'var']).T)


def create_report(results_dir: str, output_file: str = "report.html"):
    """Aggregate TF-specific and general plots and workbook tables locally."""
    from pathlib import Path
    from html import escape
    root = Path(results_dir)
    parts = ['<!doctype html><html><head><meta charset="utf-8"><title>TFOpt report</title>',
             '<style>body{font-family:sans-serif;margin:2rem}img{max-width:600px}iframe{width:600px;height:500px}table{border-collapse:collapse}td,th{padding:.3rem}</style></head><body>',
             '<h1>TFOpt optimization report</h1>']
    for image in sorted(root.rglob('*.png')):
        relative = image.relative_to(root).as_posix()
        parts.append(f'<h2>{escape(image.stem)}</h2><img src="{escape(relative, quote=True)}" alt="{escape(image.stem, quote=True)}">')
    for book in sorted(root.glob('*.xlsx')):
        for sheet, frame in pd.read_excel(book, sheet_name=None).items():
            parts.extend([f'<h2>{escape(sheet)}</h2>', frame.to_html(index=False)])
    parts.append('</body></html>')
    (root / output_file).write_text('\n'.join(parts), encoding='utf-8')


def organize_output_files(*directories):
    """
    Function to organize output files into protein-specific folders.

    Args:
        directories (str): List of directories to organize.
    """
    protein_regex = re.compile(r'([A-Za-z0-9]+)_.*\.(json|svg|png|html|csv|xlsx)$')

    for directory in directories:
        if not os.path.isdir(directory):
            print(f"Warning: '{directory}' is not a valid directory. Skipping.")
            continue

        # Move files matching the protein pattern.
        for filename in os.listdir(directory):
            file_path = os.path.join(directory, filename)
            if os.path.isfile(file_path):
                match = protein_regex.search(filename)
                if match:
                    protein = match.group(1)
                    protein_folder = os.path.join(directory, protein)
                    os.makedirs(protein_folder, exist_ok=True)
                    destination_path = os.path.join(protein_folder, filename)
                    shutil.move(file_path, destination_path)

        # After protein files have been moved, move remaining files to a "General" folder.
        general_folder = os.path.join(directory, "General")
        os.makedirs(general_folder, exist_ok=True)
        for filename in os.listdir(directory):
            file_path = os.path.join(directory, filename)
            if os.path.isfile(file_path):
                destination_path = os.path.join(general_folder, filename)
                shutil.move(file_path, destination_path)


def format_duration(seconds):
    if seconds < 60:
        return f"{seconds:.2f} sec"
    elif seconds < 3600:
        return f"{seconds / 60:.2f} min"
    else:
        return f"{seconds / 3600:.2f} hr"
