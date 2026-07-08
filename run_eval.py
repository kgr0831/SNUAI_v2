import os
import time
import argparse
import random
from tqdm import tqdm
import ast

from src.config import TRAIN_CSV, TRAIN_IMAGE_DIR, DEFAULT_MODEL_NAME, DEFAULT_MODE, DEFAULT_N, DEFAULT_TEMPERATURE, QUANTIZE
from src.data import load_data, get_image_paths
from src.vlm import load_model, order_listwise, compare_pair
from src.ordering import order_to_position, aggregate_listwise, aggregate_pairwise
from src.eval import evaluate_exact_match

from run_inference import map_order_back

def run_evaluation(args):
    print(f"Loading labeled data from {TRAIN_CSV}...")
    try:
        df = load_data(TRAIN_CSV)
    except FileNotFoundError:
        print(f"Error: Labeled split not found at {TRAIN_CSV}.")
        print("Please ensure the training data is available for evaluation.")
        return

    # Check if we have an Answer column for ground truth
    if 'Answer' not in df.columns:
        print("Warning: 'Answer' column not found in labeled split. Evaluation requires ground truth answers.")
        # If it has something else like 'order', we would convert it. Assuming 'Answer' for now.
        if 'order' in df.columns:
            print("Found 'order' column. Converting to 'Answer' format for ground truth.")
            df['Answer'] = df['order'].apply(lambda x: str(order_to_position(ast.literal_eval(x))))
        else:
            return

    print(f"Loading model {args.model}...")
    model, processor = load_model(args.model, quantize=QUANTIZE)
    
    predictions = []
    ground_truths = df['Answer'].tolist()
    parse_failures = 0
    total_samples = len(df)
    
    print(f"Starting evaluation (Mode: {args.mode}, N: {args.n})...")
    
    for idx, row in tqdm(df.iterrows(), total=total_samples):
        img_paths = get_image_paths(row, TRAIN_IMAGE_DIR)
        sentence = row['Sentence']
        
        do_sample = args.n > 1
        
        if args.mode == "listwise":
            orders = []
            for iteration in range(args.n):
                indices = list(range(4))
                if args.n > 1:
                    random.shuffle(indices)
                
                shuffled_img_paths = [img_paths[i] for i in indices]
                
                parsed_order, _ = order_listwise(
                    model, processor, shuffled_img_paths, sentence,
                    do_sample=do_sample, temperature=args.temperature
                )
                
                if parsed_order is not None:
                    original_order = map_order_back(parsed_order, indices)
                    orders.append(original_order)
                else:
                    parse_failures += 1
            
            if len(orders) > 0:
                final_order = aggregate_listwise(orders)
            else:
                final_order = [1, 2, 3, 4] # fallback
                
        elif args.mode == "pairwise":
            pairwise_votes = {}
            for iteration in range(args.n):
                indices = list(range(4))
                if args.n > 1:
                    random.shuffle(indices)
                
                for i in range(len(indices)):
                    for j in range(i + 1, len(indices)):
                        img_a = img_paths[indices[i]]
                        img_b = img_paths[indices[j]]
                        
                        winner = compare_pair(
                            model, processor, img_a, img_b, sentence,
                            do_sample=do_sample, temperature=args.temperature
                        )
                        
                        if winner is not None:
                            orig_winner = indices[i] + 1 if winner == 1 else indices[j] + 1
                            orig_loser = indices[j] + 1 if winner == 1 else indices[i] + 1
                            
                            pair_key = (orig_winner, orig_loser)
                            pairwise_votes[pair_key] = pairwise_votes.get(pair_key, 0) + 1
                        else:
                            parse_failures += 1
            
            final_order = aggregate_pairwise(pairwise_votes)
            if not final_order:
                final_order = [1, 2, 3, 4] # extreme fallback
        
        answer = order_to_position(final_order)
        predictions.append(str(answer))
        
    accuracy, _ = evaluate_exact_match(predictions, ground_truths)
    parse_fail_rate = parse_failures / (total_samples * args.n * (6 if args.mode == 'pairwise' else 1))
    
    print("\n--- Evaluation Results ---")
    print(f"Mode: {args.mode}")
    print(f"Self-consistency N: {args.n}")
    print(f"Exact Match Accuracy: {accuracy * 100:.2f}%")
    print(f"Total Parse Failures: {parse_failures}")
    print(f"Parse Failure Rate: {parse_fail_rate * 100:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SNU AI Challenge Evaluation")
    parser.add_argument("--mode", type=str, choices=["listwise", "pairwise"], default=DEFAULT_MODE)
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="Self-consistency iterations")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    
    args = parser.parse_args()
    run_evaluation(args)
