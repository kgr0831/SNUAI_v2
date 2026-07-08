import os
import pandas as pd

def save_submission(predictions, output_path):
    """
    Saves predictions to submission.csv strictly following format constraints:
    Columns: Id, Answer
    Answer is a stringified Python list of 4 integers.
    
    `predictions`: list of dicts [{'Id': '...', 'Answer': '[3, 1, 4, 2]'}, ...]
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    submission_df = pd.DataFrame(predictions)
    # Ensure correct columns and order
    if 'Id' not in submission_df.columns or 'Answer' not in submission_df.columns:
        raise ValueError("Predictions must contain 'Id' and 'Answer' keys.")
        
    submission_df = submission_df[['Id', 'Answer']]
    submission_df.to_csv(output_path, index=False)
    print(f"Saved submission to {output_path}")
