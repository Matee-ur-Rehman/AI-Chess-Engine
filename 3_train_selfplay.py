"""
=============================================================================
 ChessWala -- Step 3: Self-Play RL Training
=============================================================================
 Train the model through self-play (AlphaZero style).
 The model plays against itself using MCTS, then learns from the results.
 
 Features:
   - Parallel self-play workers on CPU (configurable)
   - GPU-accelerated training with AMP
   - Automatic checkpoint/resume (power outage safe)
   - Resource cleanup between phases (no OOM)
   - Model evaluation and promotion
   - TensorBoard monitoring
 
 Usage:
   python 3_train_selfplay.py
   
 Monitor training:
   tensorboard --logdir logs/tensorboard
 
 This can run indefinitely -- the model keeps improving.
 Press Ctrl+C to stop (checkpoint will be saved automatically).
=============================================================================
"""
import os
import sys
import gc
import multiprocessing as mp

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from training.self_play import SelfPlayManager

if __name__ == "__main__":
    # Limit CPU threads to avoid resource exhaustion on Windows
    import torch
    torch.set_num_threads(8)

    # Windows multiprocessing safety
    mp.set_start_method('spawn', force=True)
    
    print()
    print("  +================================================+")
    print("  |     ChessWala -- Self-Play RL Training          |")
    print("  |                                                 |")
    print("  |  AlphaZero-style reinforcement learning         |")
    print("  |  Auto-resumes after power outage                |")
    print("  |  Press Ctrl+C to stop safely                    |")
    print("  |                                                 |")
    print(f"  |  GPU: {str(config.DEVICE):<43s} |")
    print(f"  |  AMP: {'Enabled' if config.USE_AMP else 'Disabled':<43s} |")
    print(f"  |  CPU Workers: {config.NUM_SELF_PLAY_WORKERS:<35} |")
    print(f"  |  MCTS Sims: {config.MCTS_SIMULATIONS:<37} |")
    print(f"  |  Batch size: {config.SELFPLAY_BATCH_SIZE:<36} |")
    print("  +================================================+")
    print()
    
    # Check for pretrained model
    if os.path.exists(config.SELFPLAY_CHECKPOINT):
        print("  [OK] Found self-play checkpoint -- will resume")
    elif os.path.exists(config.BEST_MODEL_PATH):
        print("  [OK] Found pretrained model -- will use as starting point")
    else:
        print("  [!] No pretrained model found!")
        print("  Consider running 2_train_supervised.py first for better results.")
        print("  (Training from scratch is possible but much slower)")
        
        response = input("\n  Continue anyway? (y/n): ").strip().lower()
        if response != 'y':
            sys.exit(0)
    
    print()
    
    # Force cleanup before starting
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    manager = SelfPlayManager()
    manager.run()
