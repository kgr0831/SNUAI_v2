import os
import shutil
import pandas as pd
from unittest.mock import patch
import argparse
import ast

# Import pipelines
from run_inference import run_pipeline
from run_eval import run_evaluation

def setup_dummy_data():
    os.makedirs("./snuaichallenge_data/test/ID1", exist_ok=True)
    os.makedirs("./snuaichallenge_data/train/ID2", exist_ok=True)
    
    # Create dummy images
    for i in range(1, 5):
        with open(f"./snuaichallenge_data/test/ID1/img_{i}.jpg", 'w') as f:
            f.write("dummy")
        with open(f"./snuaichallenge_data/train/ID2/img_{i}.jpg", 'w') as f:
            f.write("dummy")
            
    # test.csv
    pd.DataFrame([{
        "Id": "ID1",
        "Sentence": "A dummy test sentence.",
        "Input_1": "img_1.jpg",
        "Input_2": "img_2.jpg",
        "Input_3": "img_3.jpg",
        "Input_4": "img_4.jpg"
    }]).to_csv("./snuaichallenge_data/test.csv", index=False)
    
    # train.csv
    pd.DataFrame([{
        "Id": "ID2",
        "Sentence": "A dummy train sentence.",
        "Input_1": "img_1.jpg",
        "Input_2": "img_2.jpg",
        "Input_3": "img_3.jpg",
        "Input_4": "img_4.jpg",
        "Answer": "[3, 2, 4, 1]"
    }]).to_csv("./snuaichallenge_data/train.csv", index=False)

def mock_load_model(*args, **kwargs):
    return "dummy_model", "dummy_processor"

def mock_order_listwise(*args, **kwargs):
    # Returns chronological order, e.g. [4, 2, 1, 3] which corresponds to answer [3, 2, 4, 1]
    return [4, 2, 1, 3], "mock text output"

def mock_compare_pair(*args, **kwargs):
    # Just always return 1 (img_a wins) for testing 
    return 1

@patch('src.vlm.load_model', side_effect=mock_load_model)
@patch('src.vlm.order_listwise', side_effect=mock_order_listwise)
@patch('src.vlm.compare_pair', side_effect=mock_compare_pair)
def test_pipeline(mock_compare, mock_listwise, mock_load):
    setup_dummy_data()
    
    print("=== Testing run_inference.py (listwise, n=1) ===")
    args = argparse.Namespace(mode="listwise", n=1, model="dummy", temperature=0.0)
    run_pipeline(args)
    
    print("\n=== Testing run_inference.py (pairwise, n=2) ===")
    args = argparse.Namespace(mode="pairwise", n=2, model="dummy", temperature=0.0)
    run_pipeline(args)
    
    print("\n=== Testing run_eval.py (listwise, n=1) ===")
    args = argparse.Namespace(mode="listwise", n=1, model="dummy", temperature=0.0)
    run_evaluation(args)
    
    print("\n=== Checking outputs ===")
    assert os.path.exists("./outputs/submission_listwise_n1.csv")
    assert os.path.exists("./outputs/submission_pairwise_n2.csv")
    
    df_sub = pd.read_csv("./outputs/submission_listwise_n1.csv")
    assert df_sub.iloc[0]['Id'] == "ID1"
    answer_list = ast.literal_eval(df_sub.iloc[0]['Answer'])
    assert len(answer_list) == 4
    
    print("\nAll verifications passed!")
    
    # Cleanup
    shutil.rmtree("./snuaichallenge_data", ignore_errors=True)
    shutil.rmtree("./outputs", ignore_errors=True)

if __name__ == "__main__":
    test_pipeline()
