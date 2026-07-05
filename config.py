"""
=============================================================================
 ChessWala — Budget AlphaZero Configuration
=============================================================================
 Central configuration for the entire training pipeline.
 Tuned for: RTX 5070 TI (16GB) + Ryzen 9 9950x (16C/32T) + 64GB DDR5
=============================================================================
"""
import os
import torch

# ─── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PGN_DIR = os.path.join(DATA_DIR, "pgn")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
GUI_PIECES_DIR = os.path.join(PROJECT_ROOT, "gui", "pieces")

# Ensure directories exist
for d in [PGN_DIR, PROCESSED_DIR, CHECKPOINT_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Device ──────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = True  # Automatic Mixed Precision (FP16) for faster training on RTX 5070 TI

# ─── Neural Network Architecture ─────────────────────────────────────────────
NUM_RESIDUAL_BLOCKS = 20       # 20 blocks (matching article reference, reduce to 10 for experiments)
NUM_FILTERS = 256              # Channels in residual tower
INPUT_PLANES = 18              # Simplified encoding: 12 piece planes + 4 castling + turn + en-passant
POLICY_OUTPUT_SIZE = 4672      # 73 * 64 possible moves
VALUE_FC_SIZE = 256            # Fully connected layer size in value head

# ─── Board Encoding ─────────────────────────────────────────────────────────
# We use a practical 18-plane encoding:
#   Planes 0-5:   White pieces (P, N, B, R, Q, K)
#   Planes 6-11:  Black pieces (p, n, b, r, q, k)
#   Plane 12:     White kingside castling
#   Plane 13:     White queenside castling
#   Plane 14:     Black kingside castling
#   Plane 15:     Black queenside castling
#   Plane 16:     Turn (1.0 = white, 0.0 = black)
#   Plane 17:     En passant square (1.0 on the en passant square if available)
BOARD_SIZE = 8

# ─── MCTS Parameters ────────────────────────────────────────────────────────
MCTS_SIMULATIONS = 600         # Number of MCTS simulations per move (high-quality self-play)
MCTS_C_PUCT = 1.5             # Exploration constant
MCTS_DIRICHLET_ALPHA = 0.3    # Dirichlet noise parameter for root
MCTS_DIRICHLET_EPSILON = 0.25 # Fraction of noise added to root prior
MCTS_TEMPERATURE_MOVES = 30   # Use temperature=1 for first N moves, then temperature→0
MCTS_BATCH_SIZE = 8            # Batch inference for MCTS leaf evaluation

# ─── Training Hyperparameters ───────────────────────────────────────────────
# Supervised Pretraining (Phase 1)
SUPERVISED_BATCH_SIZE = 2048   # Fully utilizes 16GB VRAM with AMP/FP16 on RTX 5070 TI
SUPERVISED_LR = 0.001          # Adam LR (article reference uses Adam)
SUPERVISED_EPOCHS = 10
SUPERVISED_WEIGHT_DECAY = 1e-4
SUPERVISED_GRADIENT_CLIP = 1.0 # Max gradient norm (prevents exploding gradients in deep resnets)
SUPERVISED_MAX_POSITIONS = 5_000_000   # Max positions for pretraining (capped for 40GB RAM)

# Self-Play RL (Phase 2)
SELFPLAY_BATCH_SIZE = 256
SELFPLAY_LR = 0.001
SELFPLAY_LR_STEPS = [200000, 400000]
SELFPLAY_LR_GAMMA = 0.1
SELFPLAY_WEIGHT_DECAY = 1e-4
SELFPLAY_GAMES_PER_ITERATION = 100    # Games to play before each training update
SELFPLAY_TRAINING_STEPS = 1000        # Gradient steps per iteration
SELFPLAY_REPLAY_BUFFER_SIZE = 250_000 # Max positions in replay buffer (capped for 40GB RAM)
SELFPLAY_EVAL_GAMES = 40              # Games to evaluate new model vs best
SELFPLAY_EVAL_WIN_THRESHOLD = 0.55    # New model must win >55% to replace

# ─── Multi-Processing ───────────────────────────────────────────────────────
NUM_SELF_PLAY_WORKERS = 8      # CPU workers for parallel self-play (reduced for 40GB RAM cap)
NUM_DATA_WORKERS = 4           # DataLoader workers (reduced for 40GB RAM cap)
PIN_MEMORY = True              # Faster GPU transfers with pinned memory

# ─── Checkpointing ──────────────────────────────────────────────────────────
CHECKPOINT_INTERVAL = 100      # Save checkpoint every N training steps
CHECKPOINT_KEEP_LAST = 5       # Keep last N checkpoints
SUPERVISED_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "supervised_latest.pt")
SELFPLAY_CHECKPOINT = os.path.join(CHECKPOINT_DIR, "selfplay_latest.pt")
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pt")

# ─── Analysis ────────────────────────────────────────────────────────────────
ANALYSIS_DEPTH = 1600          # MCTS simulations for analysis (higher = more accurate)
ANALYSIS_THRESHOLDS = {
    "brilliant": -0.05,        # Centipawn loss thresholds
    "great": 0.0,
    "best": 0.0,
    "good": 0.3,               # < 30 centipawns lost
    "inaccuracy": 1.0,         # 30-100 centipawns lost
    "mistake": 3.0,            # 100-300 centipawns lost
    "blunder": float("inf"),   # > 300 centipawns lost
}

# ─── GUI ─────────────────────────────────────────────────────────────────────
GUI_SQUARE_SIZE = 72
GUI_WINDOW_WIDTH = 1400
GUI_WINDOW_HEIGHT = 900
GUI_AI_SIMULATIONS = 400    # MCTS sims when playing vs AI (max strength)

# ─── Logging ─────────────────────────────────────────────────────────────────
LOG_INTERVAL = 50              # Print training stats every N steps
TENSORBOARD_LOG = os.path.join(LOG_DIR, "tensorboard")
os.makedirs(TENSORBOARD_LOG, exist_ok=True)
