import os
import pandas as pd

def load_data(csv_path):
    """
    Loads the dataset from a given CSV path.
    Expected columns: Id, Sentence, Input_1, Input_2, Input_3, Input_4
    Returns a pandas DataFrame.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Data file not found: {csv_path}")
    return pd.read_csv(csv_path)

def get_image_paths(row, image_dir):
    """
    Resolves the paths to the 4 images for a given row.
    Images live at `{image_dir}/{Id}/{filename}`.
    Returns a list of 4 absolute image paths.
    """
    img_files = [row['Input_1'], row['Input_2'], row['Input_3'], row['Input_4']]
    sample_id = row['Id']
    img_paths = [os.path.join(image_dir, str(sample_id), f) for f in img_files]
    
    # Verify existence (optional but recommended)
    for p in img_paths:
        if not os.path.exists(p):
            # We don't raise error to keep generation running, but this is a good spot to log
            # print(f"Warning: Image not found {p}")
            pass
            
    return img_paths
