import os
import time
import argparse
import random
from collections import Counter
from tqdm import tqdm

from src.config import TEST_CSV, TEST_IMAGE_DIR, OUTPUT_DIR, DEFAULT_MODEL_NAME, DEFAULT_MODE, DEFAULT_N, DEFAULT_TEMPERATURE, QUANTIZE
from src.data import load_data, get_image_paths
from src.vlm import load_model, order_listwise, compare_pair
from src.ordering import order_to_position, aggregate_listwise, aggregate_pairwise
from src.submit import save_submission

def map_order_back(shuffled_order, shuffle_mapping):
    """
    Maps an output order based on shuffled images back to the original image indices.
    `shuffled_order`: e.g. [3, 1, 4, 2] meaning 3rd shuffled image comes first, etc.
    `shuffle_mapping`: list where index is the position in prompt, value is original 0-based index.
    Returns: order using original indices (1-indexed).
    """
    original_order = []
    for shuf_idx in shuffled_order:
        orig_idx = shuffle_mapping[shuf_idx - 1] + 1
        original_order.append(orig_idx)
    return original_order

def run_pipeline(args):
    print(f"Loading data from {TEST_CSV}...")
    df = load_data(TEST_CSV)
    
    print(f"Loading model {args.model}...")
    model, processor = load_model(args.model, quantize=QUANTIZE)
    
    predictions = []
    parse_failures = 0
    total_samples = len(df)
    
    start_time = time.time()
    
    print(f"Starting inference (Mode: {args.mode}, N: {args.n})...")
    
    for idx, row in tqdm(df.iterrows(), total=total_samples):
        sample_start_time = time.time()
        img_paths = get_image_paths(row, TEST_IMAGE_DIR)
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
        predictions.append({
            'Id': row['Id'],
            'Answer': str(answer)
        })
        
        if idx == 0:
            sample_latency = time.time() - sample_start_time
            projected_total_s = sample_latency * total_samples
            projected_h = projected_total_s / 3600
            print(f"\n[Latency] First sample took {sample_latency:.2f}s.")
            print(f"[Projection] Full test set ({total_samples}) projected to take {projected_h:.2f} hours.")
            if projected_h > 24:
                print("WARNING: Projected runtime exceeds 24 hours!")
    
    total_time = time.time() - start_time
    print(f"\nInference complete in {total_time/3600:.2f} hours.")
    print(f"Total parse failures/fallbacks: {parse_failures}")
    
    submit_path = os.path.join(OUTPUT_DIR, f"submission_{args.mode}_n{args.n}.csv")
    save_submission(predictions, submit_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SNU AI Challenge Inference")
    parser.add_argument("--mode", type=str, choices=["listwise", "pairwise"], default=DEFAULT_MODE)
    parser.add_argument("--n", type=int, default=DEFAULT_N, help="Self-consistency iterations")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    
    args = parser.parse_args()
    run_pipeline(args)
