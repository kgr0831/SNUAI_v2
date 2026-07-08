import itertools
from collections import Counter

def order_to_position(order):
    """
    Converts a chronological order of image indices to the answer format
    required by the submission.

    `order`: list of image labels (1–4) in correct chronological order.
             e.g., [4, 2, 1, 3] means the 1st scene is image 4, 2nd is image 2, etc.
    `answer`: answer[i] is the temporal rank (1-4) of input image i+1.
              e.g., answer = [3, 2, 4, 1]
    """
    answer = [0] * 4
    for rank, image_num in enumerate(order):
        # image_num is 1-indexed, so we subtract 1 for the list index
        answer[image_num - 1] = rank + 1
    return answer

def aggregate_listwise(orders):
    """
    Finds the most frequent order among a list of orders (majority vote).
    `orders` is a list of lists, e.g., [[1,2,3,4], [1,3,2,4], ...]
    """
    # Convert lists to tuples to make them hashable for Counter
    tuple_orders = [tuple(o) for o in orders]
    most_common = Counter(tuple_orders).most_common(1)[0][0]
    return list(most_common)

def aggregate_pairwise(pairwise_votes):
    """
    Aggregates pairwise votes into a single chronological order.
    Resolves cycles by brute-forcing all 24 permutations and choosing the most consistent one.
    
    `pairwise_votes`: A dictionary where keys are tuples (i, j) indicating
                      "image i comes before image j", and values are the
                      number of votes for this relation.
    Returns: A list of 4 integers representing the most consistent order.
    """
    best_perm = None
    max_score = -1
    
    # 1 to 4
    elements = [1, 2, 3, 4]
    perms = list(itertools.permutations(elements))
    
    for perm in perms:
        score = 0
        # For every pair (a, b) in the permutation where 'a' comes before 'b'
        for idx_a in range(len(perm)):
            for idx_b in range(idx_a + 1, len(perm)):
                img_a = perm[idx_a]
                img_b = perm[idx_b]
                # Add the votes for img_a coming before img_b
                score += pairwise_votes.get((img_a, img_b), 0)
                
        if score > max_score:
            max_score = score
            best_perm = perm
            
    return list(best_perm)
