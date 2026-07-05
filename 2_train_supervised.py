"""
=============================================================================
 ChessWala -- Step 2: Supervised Pretraining
=============================================================================
 Train the neural network on grandmaster games (CCRL/Lichess).
 This gives the model a strong starting point before self-play.
 
 Features:
   - Streaming chunk-based training (2M positions at a time)
   - Automatically resumes from checkpoint (survives PC restarts)
   - Automatic resource cleanup between chunks (no OOM errors)
   - Mixed precision (FP16) for fast training on RTX 5070 TI
   - TensorBoard logging (view with: tensorboard --logdir logs/tensorboard)
   - Supports both raw PGN and pre-converted HDF5 (uint8) data
 
 Usage:
   python 2_train_supervised.py
   
 Monitor training:
   tensorboard --logdir logs/tensorboard
=============================================================================
"""
import os
import sys
import gc
import glob

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from training.supervised import (
    SupervisedTrainer, CHUNK_SIZE, EPOCHS_PER_CHUNK,
    ONCECYCLE_MAX_LR, ONCECYCLE_MIN_LR
)

if __name__ == "__main__":
    # Limit CPU threads to avoid resource exhaustion on Windows
    import torch
    torch.set_num_threads(8)
    
    # Windows multiprocessing safety
    import multiprocessing
    multiprocessing.set_start_method('spawn', force=True)
    
    print()
    print("  +==================================================+")
    print("  |     ChessWala -- Supervised Pretraining           |")
    print("  |                                                   |")
    print("  |  Training on grandmaster games (streaming)        |")
    print("  |  Will auto-resume after power outage / restart    |")
    print("  |                                                   |")
    print(f"  |  GPU: {str(config.DEVICE):<43s}  |")
    print(f"  |  AMP: {'Enabled' if config.USE_AMP else 'Disabled':<43s}  |")
    print(f"  |  Chunk size: {CHUNK_SIZE:>10,} positions               |")
    print(f"  |  Epochs/chunk: {EPOCHS_PER_CHUNK:>4}                              |")
    print(f"  |  Batch size: {config.SUPERVISED_BATCH_SIZE:>6}                            |")
    print(f"  |  LR: {ONCECYCLE_MIN_LR} -> {ONCECYCLE_MAX_LR} (OneCycleLR)          |")
    print("  +==================================================+")
    print()
    
    # Check for data -- support both HDF5 (preferred) and raw PGN
    h5_files = sorted(glob.glob(os.path.join(config.PROCESSED_DIR, "*.h5")))
    pgn_files = sorted(glob.glob(os.path.join(config.PGN_DIR, "*.pgn")))
    
    if h5_files:
        print(f"  [OK] Found {len(h5_files)} pre-converted HDF5 file(s) -- fast path!")
        for f in h5_files:
            size = os.path.getsize(f)
            print(f"    {os.path.basename(f)} ({size/1024/1024:.1f} MB)")
    elif pgn_files:
        print(f"  Found {len(pgn_files)} PGN file(s)")
        print("  TIP: Run convert_pgn_to_hdf5.py first for 10x faster data loading")
        for f in pgn_files:
            size = os.path.getsize(f)
            print(f"    {os.path.basename(f)} ({size/1024/1024:.1f} MB)")
    else:
        print("  [!] No data files found!")
        print("  Place PGN files in data/pgn/ or run convert_pgn_to_hdf5.py first.")
        sys.exit(1)
    print()
    
    # Check for existing checkpoint
    if os.path.exists(config.SUPERVISED_CHECKPOINT):
        print("  [OK] Found existing checkpoint -- will resume training")
    else:
        print("  Starting fresh training")
    print()
    
    # Force cleanup before starting
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    trainer = SupervisedTrainer()
    trainer.train()
