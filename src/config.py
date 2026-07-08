import os

# Base paths
DATA_DIR = os.getenv("DATA_DIR", "./snuaichallenge_data")
TEST_CSV = os.path.join(DATA_DIR, "test.csv")
TEST_IMAGE_DIR = os.path.join(DATA_DIR, "test")

# For local evaluation
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
TRAIN_IMAGE_DIR = os.path.join(DATA_DIR, "train")

# Output path
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./outputs")

# Default Model configuration
DEFAULT_MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"

# Default hyperparameters
DEFAULT_MODE = "listwise"  # 'listwise' or 'pairwise'
DEFAULT_N = 1              # Self-consistency iterations
DEFAULT_TEMPERATURE = 0.7  # Used only if N > 1

# Quantization
QUANTIZE = True  # Enable memory-efficient loading for RTX 3090
