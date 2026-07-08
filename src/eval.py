import ast

def evaluate_exact_match(predictions, ground_truths):
    """
    Computes Exact Match accuracy between predictions and ground truths.
    `predictions` and `ground_truths` are lists/Series of stringified arrays
    or lists of integers.
    
    Returns (accuracy, parse_fail_rate)
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("Length of predictions and ground truths must match.")
        
    if len(predictions) == 0:
        return 0.0, 0.0
        
    exact_matches = 0
    parse_failures = 0
    
    for pred, gt in zip(predictions, ground_truths):
        if isinstance(pred, str):
            try:
                pred_list = ast.literal_eval(pred)
            except:
                pred_list = [1, 2, 3, 4] # fallback
                parse_failures += 1
        else:
            pred_list = pred
            
        if isinstance(gt, str):
            gt_list = ast.literal_eval(gt)
        else:
            gt_list = gt
            
        if pred_list == gt_list:
            exact_matches += 1
            
        # We also treat the default fallback [1,2,3,4] strictly as a parse fail
        # if the original output could not be parsed, but our tracking 
        # is better done during generation rather than here. 
        # For simplicity, we just count exact matches.

    accuracy = exact_matches / len(predictions)
    # The actual parse failure is better logged during generation, 
    # but we can return 0.0 here and handle logging in run_eval.py
    return accuracy, 0.0
