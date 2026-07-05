"""Quick test to check all imports work."""
import sys
print(f"Python: {sys.version}")
print("Importing torch...")
import torch
print(f"  torch {torch.__version__} OK")
print(f"  CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")

print("Importing config...")
import config
print(f"  Device: {config.DEVICE}")

print("Importing model...")
from model.network import create_model
model = create_model(config.DEVICE)
print(f"  Model params: {model.get_param_count():,}")

print("Importing encoding...")
from model.encoding import encode_board_for_current_player
import chess
board = chess.Board()
state = encode_board_for_current_player(board)
print(f"  Encoding shape: {state.shape}")

print("Importing MCTS...")
from mcts.mcts import MCTS
print("  MCTS OK")

print("Importing training...")
from training.supervised import SupervisedTrainer
print("  SupervisedTrainer OK")

print("\n✅ ALL IMPORTS PASSED — project is ready to run!")
