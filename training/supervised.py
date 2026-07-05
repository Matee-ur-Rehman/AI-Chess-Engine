"""
=============================================================================
 ChessWala -- Supervised Pretraining (Phase 1)
=============================================================================
 Train the AlphaZero network on grandmaster games from CCRL/Lichess PGNs.
 
 This gives the model a strong starting point before self-play RL.
 
 Features:
   - Streaming chunk-based training (never loads all data at once)
   - Automatic resource cleanup between chunks (no OOM)
   - Full checkpoint/resume across chunks AND epochs
   - Mixed precision training (FP16) for RTX 5070 TI
   - Progressive learning rate schedule (per-chunk)
   - TensorBoard logging
=============================================================================
"""
import os
import sys
import gc
import time
import chess
import chess.pgn
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import glob
import io
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.network import AlphaZeroNetwork, create_model
from model.encoding import (
    encode_board_for_current_player, move_to_policy_index
)


# --- Constants --------------------------------------------------------------

CHUNK_SIZE = 2_000_000         # Positions per training chunk (2M -- prevents overfitting)
GAMES_PER_PARSE_BATCH = 10_000 # Games to parse in one multiprocessing batch
EPOCHS_PER_CHUNK = 3           # Epochs per chunk (low to keep fresh data flowing)
ONCECYCLE_MAX_LR = 3e-3        # Peak LR for OneCycleLR (scaled for batch 2048)
ONCECYCLE_MIN_LR = 1e-4        # Floor LR -- never drops below this
ONCECYCLE_PCT_START = 0.3      # 30% of steps are warmup


# --- PGN Parsing ------------------------------------------------------------

def parse_single_game(pgn_text: str) -> list:
    """
    Parse a single PGN game text into training examples.
    Returns list of (board_state, policy_index, game_result_for_current_player).
    """
    examples = []
    try:
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None:
            return examples
        
        result = game.headers.get("Result", "*")
        if result == "1-0":
            white_value = 1.0
        elif result == "0-1":
            white_value = -1.0
        elif result == "1/2-1/2":
            white_value = 0.0
        else:
            return examples  # Skip unfinished games
        
        board = game.board()
        for move in game.mainline_moves():
            # Encode board from current player's perspective
            state = encode_board_for_current_player(board)
            
            # Get policy index for the played move
            policy_idx = move_to_policy_index(move, board)
            
            # Value from current player's perspective
            if board.turn == chess.WHITE:
                value = white_value
            else:
                value = -white_value
            
            examples.append((state, policy_idx, value))
            board.push(move)
    except Exception:
        pass
    
    return examples


def _count_games_in_file(pgn_path: str) -> int:
    """Fast count of games by counting [Event lines."""
    count = 0
    with open(pgn_path, 'r', errors='ignore') as f:
        for line in f:
            if line.startswith('[Event '):
                count += 1
    return count


def stream_chunks_from_pgn(pgn_path: str, chunk_size: int = CHUNK_SIZE,
                           start_chunk: int = 0):
    """
    Generator that yields (chunk_index, states, policies, values) tuples.
    
    Each yielded chunk contains up to `chunk_size` positions as numpy arrays.
    Memory is NOT accumulated -- each chunk is independent.
    
    Args:
        pgn_path: Path to the PGN file
        chunk_size: Max positions per chunk
        start_chunk: Skip this many chunks (for resume)
    
    Yields:
        (chunk_index, states, policies, values) -- numpy arrays
    """
    num_workers = min(config.NUM_DATA_WORKERS, 6)
    
    total_games = _count_games_in_file(pgn_path)
    print(f"  PGN contains ~{total_games:,} games")
    
    # Accumulators for current chunk
    chunk_states = []
    chunk_policies = []
    chunk_values = []
    positions_in_chunk = 0
    current_chunk_idx = 0
    
    # Batch of game texts for multiprocessing
    game_batch = []
    current_game_lines = []
    games_read = 0
    
    with open(pgn_path, 'r', errors='ignore') as f:
        for line in f:
            if line.startswith('[Event ') and current_game_lines:
                game_batch.append('\n'.join(current_game_lines))
                current_game_lines = []
                
                # Process batch when full
                if len(game_batch) >= GAMES_PER_PARSE_BATCH:
                    states_batch, policies_batch, values_batch = \
                        _parse_game_batch(game_batch, num_workers)
                    games_read += len(game_batch)
                    game_batch = []
                    
                    if len(states_batch) > 0:
                        chunk_states.append(states_batch)
                        chunk_policies.append(policies_batch)
                        chunk_values.append(values_batch)
                        positions_in_chunk += len(states_batch)
                    
                    # Yield chunk if full
                    if positions_in_chunk >= chunk_size:
                        if current_chunk_idx >= start_chunk:
                            s, p, v = _finalize_chunk(
                                chunk_states, chunk_policies, chunk_values,
                                chunk_size
                            )
                            print(f"\n  [Chunk {current_chunk_idx}] "
                                  f"{len(s):,} positions ready "
                                  f"(games read: {games_read:,}/{total_games:,})")
                            yield (current_chunk_idx, s, p, v)
                            del s, p, v
                        else:
                            print(f"  [Chunk {current_chunk_idx}] Skipping "
                                  f"(resuming from chunk {start_chunk})")
                        
                        # Reset accumulators
                        chunk_states = []
                        chunk_policies = []
                        chunk_values = []
                        positions_in_chunk = 0
                        current_chunk_idx += 1
                        gc.collect()
            
            current_game_lines.append(line.rstrip())
    
    # Process remaining games
    if current_game_lines:
        game_batch.append('\n'.join(current_game_lines))
    
    if game_batch:
        states_batch, policies_batch, values_batch = \
            _parse_game_batch(game_batch, num_workers)
        games_read += len(game_batch)
        
        if len(states_batch) > 0:
            chunk_states.append(states_batch)
            chunk_policies.append(policies_batch)
            chunk_values.append(values_batch)
            positions_in_chunk += len(states_batch)
    
    # Yield final partial chunk
    if positions_in_chunk > 0:
        if current_chunk_idx >= start_chunk:
            s, p, v = _finalize_chunk(
                chunk_states, chunk_policies, chunk_values, chunk_size
            )
            print(f"\n  [Chunk {current_chunk_idx}] "
                  f"{len(s):,} positions ready (FINAL) "
                  f"(games read: {games_read:,}/{total_games:,})")
            yield (current_chunk_idx, s, p, v)
            del s, p, v
        
        chunk_states = []
        chunk_policies = []
        chunk_values = []
        gc.collect()


def _parse_game_batch(games_text: list, num_workers: int):
    """Parse a batch of game texts using multiprocessing. Returns numpy arrays."""
    try:
        with mp.Pool(num_workers) as pool:
            results = pool.map(parse_single_game, games_text, chunksize=100)
    except Exception:
        # Fallback to single-process if multiprocessing fails
        results = [parse_single_game(g) for g in games_text]
    
    all_states = []
    all_policies = []
    all_values = []
    
    for game_examples in results:
        for state, policy_idx, value in game_examples:
            all_states.append(state)
            all_policies.append(policy_idx)
            all_values.append(value)
    
    if not all_states:
        return np.empty((0, 18, 8, 8), dtype=np.float32), \
               np.empty(0, dtype=np.int64), \
               np.empty(0, dtype=np.float32)
    
    states = np.array(all_states, dtype=np.float32)
    policies = np.array(all_policies, dtype=np.int64)
    values = np.array(all_values, dtype=np.float32)
    
    del all_states, all_policies, all_values, results
    return states, policies, values


def _finalize_chunk(chunk_states, chunk_policies, chunk_values, max_size):
    """Concatenate chunk lists and trim to max_size."""
    states = np.concatenate(chunk_states, axis=0)
    policies = np.concatenate(chunk_policies, axis=0)
    values = np.concatenate(chunk_values, axis=0)
    
    if len(states) > max_size:
        indices = np.random.choice(len(states), max_size, replace=False)
        states = states[indices]
        policies = policies[indices]
        values = values[indices]
    
    return states, policies, values


# --- Dataset ----------------------------------------------------------------

class ChessDataset(Dataset):
    """
    PyTorch Dataset for supervised chess training.
    Keeps data as numpy and converts on-the-fly to avoid doubling memory.
    """
    
    def __init__(self, states, policies, values):
        # Store as numpy -- conversion happens per-sample in __getitem__
        self.states = states
        self.policies = policies
        self.values = values
    
    def __len__(self):
        return len(self.states)
    
    def __getitem__(self, idx):
        # .float() ensures uint8 states from HDF5 are cast to float32 for Conv2d
        return (
            torch.from_numpy(self.states[idx].copy()).float(),
            torch.tensor(self.policies[idx], dtype=torch.long),
            torch.tensor(self.values[idx], dtype=torch.float32),
        )


class HDF5ChessDataset(Dataset):
    """
    PyTorch Dataset that reads pre-encoded positions directly from HDF5.
    
    Supports two modes:
      - Full load: reads a chunk of positions into RAM (fast, uses more RAM)
      - Index-based: reads individual positions from HDF5 (slower, minimal RAM)
    
    For training, we use full-load mode with chunk-based streaming.
    """
    
    def __init__(self, h5_path: str, start_idx: int = 0, end_idx: int = None):
        import h5py
        self.h5_path = h5_path
        self.start_idx = start_idx
        
        # Read the chunk into RAM for fast access
        with h5py.File(h5_path, 'r') as f:
            total = len(f['states'])
            if end_idx is None:
                end_idx = total
            end_idx = min(end_idx, total)
            
            self.states = f['states'][start_idx:end_idx]
            self.policies = f['policies'][start_idx:end_idx]
            self.values = f['values'][start_idx:end_idx]
        
        self.length = len(self.states)
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        # .float() ensures uint8 states from HDF5 are cast to float32 for Conv2d
        return (
            torch.from_numpy(self.states[idx].copy()).float(),
            torch.tensor(self.policies[idx], dtype=torch.long),
            torch.tensor(self.values[idx], dtype=torch.float32),
        )


def stream_chunks_from_hdf5(h5_path: str, chunk_size: int = CHUNK_SIZE,
                             start_chunk: int = 0):
    """
    Generator that yields (chunk_index, states, policies, values) from HDF5.
    
    This is dramatically faster than PGN streaming since the data is already
    encoded. Each chunk is loaded as a contiguous numpy array slice.
    
    Args:
        h5_path: Path to the HDF5 file
        chunk_size: Positions per chunk
        start_chunk: Skip this many chunks (for resume)
    
    Yields:
        (chunk_index, states, policies, values) -- numpy arrays
    """
    import h5py
    
    with h5py.File(h5_path, 'r') as f:
        total_positions = len(f['states'])
        total_chunks = (total_positions + chunk_size - 1) // chunk_size
        
        print(f"  HDF5 contains {total_positions:,} positions ({total_chunks} chunks)")
        
        for chunk_idx in range(total_chunks):
            start = chunk_idx * chunk_size
            end = min(start + chunk_size, total_positions)
            
            if chunk_idx < start_chunk:
                print(f"  [Chunk {chunk_idx}] Skipping (resuming from chunk {start_chunk})")
                continue
            
            # Direct array slice -- near-instant loading!
            states = f['states'][start:end]
            policies = f['policies'][start:end]
            values = f['values'][start:end]
            
            # Shuffle the chunk
            indices = np.random.permutation(len(states))
            states = states[indices]
            policies = policies[indices]
            values = values[indices]
            
            print(f"\n  [Chunk {chunk_idx}] {len(states):,} positions loaded from HDF5 (instant!)")
            yield (chunk_idx, states, policies, values)
            
            del states, policies, values, indices
            gc.collect()


# --- Training ---------------------------------------------------------------

class SupervisedTrainer:
    """
    Supervised training manager with chunk-based streaming and full
    checkpoint/resume support across chunks and epochs.
    
    Training flow:
      1. Stream PGN file into 2M-position chunks
      2. For each chunk: train EPOCHS_PER_CHUNK epochs (default 3)
      3. Free chunk memory, clean GPU cache
      4. Move to next chunk
      5. Checkpoint saves (chunk_index, epoch_in_chunk) for seamless resume
    """
    
    def __init__(self):
        self.device = config.DEVICE
        self.model = create_model(self.device)
        
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=ONCECYCLE_MIN_LR,
            weight_decay=config.SUPERVISED_WEIGHT_DECAY,
            betas=(0.9, 0.999),
        )
        
        self.scaler = GradScaler("cuda") if config.USE_AMP and self.device.type == "cuda" else None
        self.writer = SummaryWriter(os.path.join(config.TENSORBOARD_LOG, "supervised"))
        
        # Training state
        self.chunk_index = 0        # Current data chunk
        self.epoch_in_chunk = 0     # Current epoch within the chunk
        self.global_step = 0
        self.best_loss = float('inf')
        self.total_chunks_done = 0
    
    def save_checkpoint(self, path: str = None):
        """Save training state atomically."""
        if path is None:
            path = config.SUPERVISED_CHECKPOINT
        
        tmp_path = path + ".tmp"
        
        state = {
            'chunk_index': self.chunk_index,
            'epoch_in_chunk': self.epoch_in_chunk,
            'global_step': self.global_step,
            'best_loss': self.best_loss,
            'total_chunks_done': self.total_chunks_done,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'step_in_epoch': getattr(self, '_step_in_epoch', 0),
        }
        
        if self.scaler is not None:
            state['scaler_state_dict'] = self.scaler.state_dict()
        
        torch.save(state, tmp_path)
        
        # Atomic rename (safe on NTFS)
        if os.path.exists(path):
            os.remove(path)
        os.rename(tmp_path, path)
    
    def load_checkpoint(self, path: str = None) -> bool:
        """Load training state. Returns True if checkpoint was loaded."""
        if path is None:
            path = config.SUPERVISED_CHECKPOINT
        
        if not os.path.exists(path):
            return False
        
        print(f"  Loading checkpoint from {path}...")
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.chunk_index = checkpoint.get('chunk_index', 0)
        self.epoch_in_chunk = checkpoint.get('epoch_in_chunk', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_loss = checkpoint.get('best_loss', float('inf'))
        self.total_chunks_done = checkpoint.get('total_chunks_done', 0)
        self._step_in_epoch = checkpoint.get('step_in_epoch', 0)
        
        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        # Handle legacy checkpoints that used epoch-based tracking
        if 'epoch' in checkpoint and 'chunk_index' not in checkpoint:
            old_epoch = checkpoint['epoch']
            print(f"  [!] Legacy checkpoint detected (epoch={old_epoch})")
            print(f"  [!] Converting to chunk-based format, starting fresh")
            self.chunk_index = 0
            self.epoch_in_chunk = 0
        
        print(f"  Resumed: chunk={self.chunk_index}, "
              f"epoch_in_chunk={self.epoch_in_chunk}, "
              f"global_step={self.global_step}")
        return True
    
    def _cleanup_resources(self):
        """Free GPU memory and force garbage collection."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()
    
    def train(self):
        """
        Run the full supervised training pipeline with chunk-based streaming.
        
        This processes the entire PGN file in 2M-position chunks,
        training EPOCHS_PER_CHUNK epochs (3) on each chunk before moving on.
        All resources are cleaned between chunks to prevent OOM.
        """
        print("=" * 60)
        print("  ChessWala -- Supervised Pretraining (Streaming)")
        print("=" * 60)
        print(self.model.summary())
        print(f"\nDevice: {self.device}")
        print(f"Mixed Precision: {config.USE_AMP}")
        print(f"Chunk size: {CHUNK_SIZE:,} positions")
        print(f"Epochs per chunk: {EPOCHS_PER_CHUNK}")
        print(f"Batch size: {config.SUPERVISED_BATCH_SIZE}")
        
        # Try to resume from checkpoint
        self.load_checkpoint()
        
        # Check for pre-converted HDF5 files first (much faster!)
        h5_files = sorted(glob.glob(os.path.join(config.PROCESSED_DIR, "*.h5")))
        pgn_files = sorted(glob.glob(os.path.join(config.PGN_DIR, "*.pgn")))
        
        use_hdf5 = len(h5_files) > 0
        
        if use_hdf5:
            print(f"\n  [!] Found {len(h5_files)} pre-converted HDF5 file(s) -- using fast path!")
            for f in h5_files:
                size = os.path.getsize(f)
                print(f"    {os.path.basename(f)} ({size/1024/1024:.1f} MB)")
        elif pgn_files:
            print(f"\nFound {len(pgn_files)} PGN file(s) (consider running convert_pgn_to_hdf5.py for faster training)")
            for f in pgn_files:
                size = os.path.getsize(f)
                print(f"  {os.path.basename(f)} ({size/1024/1024:.1f} MB)")
        else:
            print("\nERROR: No HDF5 or PGN files found!")
            print("Please run convert_pgn_to_hdf5.py or 1_download_data.py first!")
            sys.exit(1)
        
        # Process each data file
        overall_start = time.time()
        
        data_files = h5_files if use_hdf5 else pgn_files
        
        for data_file in data_files:
            print(f"\n{'-' * 60}")
            print(f"  Processing: {os.path.basename(data_file)}")
            if use_hdf5:
                print(f"  Mode: HDF5 direct load (pre-encoded tensors)")
            else:
                print(f"  Mode: PGN streaming (parsing on-the-fly)")
            print(f"{'-' * 60}")
            
            # Stream chunks from either HDF5 or PGN
            if use_hdf5:
                chunk_stream = stream_chunks_from_hdf5(
                    data_file, CHUNK_SIZE, start_chunk=self.chunk_index
                )
            else:
                chunk_stream = stream_chunks_from_pgn(
                    data_file, CHUNK_SIZE, start_chunk=self.chunk_index
                )
            
            for chunk_idx, states, policies, values in chunk_stream:
                
                self.chunk_index = chunk_idx
                
                # Train on this chunk
                self._train_chunk(states, policies, values, chunk_idx)
                
                # Free the chunk data completely
                del states, policies, values
                self._cleanup_resources()
                
                self.total_chunks_done += 1
                self.epoch_in_chunk = 0  # Reset for next chunk
                self.chunk_index = chunk_idx + 1  # Move to next chunk
                self.save_checkpoint()
                
                elapsed = time.time() - overall_start
                print(f"\n  Total chunks completed: {self.total_chunks_done}")
                print(f"  Total time: {elapsed/3600:.1f} hours")
                print(f"  Global steps: {self.global_step:,}")
        
        print("\n" + "=" * 60)
        print("  Supervised pretraining complete!")
        print(f"  Total chunks trained: {self.total_chunks_done}")
        print(f"  Best validation loss: {self.best_loss:.4f}")
        print(f"  Model saved to: {config.BEST_MODEL_PATH}")
        print("=" * 60)
        
        self.writer.close()
    
    def _train_chunk(self, states, policies, values, chunk_idx):
        """
        Train on a single chunk of data for EPOCHS_PER_CHUNK epochs.
        Handles resume within a chunk via self.epoch_in_chunk.
        """
        n = len(states)
        n_val = max(500, n // 20)
        n_train = n - n_val
        
        # Shuffle and split
        indices = np.random.permutation(n)
        train_idx = indices[:n_train]
        val_idx = indices[n_train:]
        
        train_dataset = ChessDataset(
            states[train_idx], policies[train_idx], values[train_idx]
        )
        val_dataset = ChessDataset(
            states[val_idx], policies[val_idx], values[val_idx]
        )
        
        # Use fewer workers on Windows to avoid resource leaks
        num_workers = min(config.NUM_DATA_WORKERS, 2)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=config.SUPERVISED_BATCH_SIZE,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=config.PIN_MEMORY,
            drop_last=True,
            persistent_workers=False,
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=config.SUPERVISED_BATCH_SIZE,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=config.PIN_MEMORY,
            persistent_workers=False,
        )
        
        # Calculate total training steps for OneCycleLR
        steps_per_epoch = len(train_loader)
        total_steps = steps_per_epoch * EPOCHS_PER_CHUNK
        
        # OneCycleLR: warmup -> peak (3e-3) -> anneal, floor at 1e-4
        # This is created fresh per-chunk so the LR resets properly
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=ONCECYCLE_MAX_LR,
            total_steps=total_steps,
            pct_start=ONCECYCLE_PCT_START,
            div_factor=ONCECYCLE_MAX_LR / ONCECYCLE_MIN_LR,   # start_lr = min_lr
            final_div_factor=1.0,                              # end_lr = min_lr
            anneal_strategy='cos',
        )
        
        # If resuming mid-chunk, fast-forward the scheduler
        start_epoch = self.epoch_in_chunk
        resume_steps = start_epoch * steps_per_epoch + getattr(self, '_step_in_epoch', 0)
        if resume_steps > 0:
            print(f"  Fast-forwarding scheduler by {resume_steps} steps...")
            for _ in range(resume_steps):
                scheduler.step()
        
        print(f"\n  Chunk {chunk_idx}: {n_train:,} train / {n_val:,} val positions")
        print(f"  Steps/epoch: {steps_per_epoch}, total steps: {total_steps}")
        print(f"  LR schedule: {ONCECYCLE_MIN_LR} -> {ONCECYCLE_MAX_LR} -> {ONCECYCLE_MIN_LR}")
        print(f"  Epochs: {self.epoch_in_chunk}/{EPOCHS_PER_CHUNK} "
              f"(starting from {self.epoch_in_chunk})")
        
        for epoch in range(start_epoch, EPOCHS_PER_CHUNK):
            self.epoch_in_chunk = epoch
            self._step_in_epoch = 0
            
            self._train_epoch(
                train_loader, epoch, chunk_idx, scheduler
            )
            val_loss = self._validate(val_loader, epoch, chunk_idx)
            
            # Save checkpoint after each epoch
            self.epoch_in_chunk = epoch + 1  # Mark this epoch as done
            self._step_in_epoch = 0
            self.save_checkpoint()
            
            # Save best model
            if val_loss < self.best_loss:
                self.best_loss = val_loss
                self.save_checkpoint(config.BEST_MODEL_PATH)
                print(f"  [*] New best model saved "
                      f"(val_loss: {val_loss:.4f})")
        
        # Explicitly delete loaders and datasets to free memory
        del train_loader, val_loader, train_dataset, val_dataset
        self._cleanup_resources()
    
    def _train_epoch(self, loader, epoch: int, chunk_idx: int,
                     scheduler=None):
        """Train for one epoch. Scheduler steps per-batch (OneCycleLR)."""
        self.model.train()
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        n_batches = 0
        
        # Skip batches if resuming mid-epoch
        skip_batches = getattr(self, '_step_in_epoch', 0)
        
        desc = f"Chunk {chunk_idx} | Epoch {epoch+1}/{EPOCHS_PER_CHUNK}"
        pbar = tqdm(loader, desc=desc, initial=skip_batches, total=len(loader))
        
        for batch_idx, (batch_states, batch_policies, batch_values) in enumerate(pbar):
            # Skip already-processed batches on resume
            if batch_idx < skip_batches:
                continue
            
            batch_states = batch_states.to(self.device, non_blocking=True)
            batch_policies = batch_policies.to(self.device, non_blocking=True)
            batch_values = batch_values.to(self.device, non_blocking=True)
            
            self.optimizer.zero_grad(set_to_none=True)
            
            if self.scaler is not None:
                with autocast("cuda"):
                    policy_logits, value_pred = self.model(batch_states)
                    policy_loss = F.cross_entropy(policy_logits, batch_policies)
                    value_loss = F.mse_loss(value_pred, batch_values)
                    loss = policy_loss + value_loss
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    config.SUPERVISED_GRADIENT_CLIP
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                policy_logits, value_pred = self.model(batch_states)
                policy_loss = F.cross_entropy(policy_logits, batch_policies)
                value_loss = F.mse_loss(value_pred, batch_values)
                loss = policy_loss + value_loss
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    config.SUPERVISED_GRADIENT_CLIP
                )
                self.optimizer.step()
            
            # Step the OneCycleLR scheduler every batch
            if scheduler is not None:
                scheduler.step()
            
            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            n_batches += 1
            self.global_step += 1
            self._step_in_epoch = batch_idx + 1
            
            # TensorBoard logging
            if self.global_step % config.LOG_INTERVAL == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                self.writer.add_scalar(
                    'train/loss', loss.item(), self.global_step)
                self.writer.add_scalar(
                    'train/policy_loss', policy_loss.item(), self.global_step)
                self.writer.add_scalar(
                    'train/value_loss', value_loss.item(), self.global_step)
                self.writer.add_scalar(
                    'train/lr', current_lr, self.global_step)
            
            # Periodic checkpoint (every N steps)
            if self.global_step % config.CHECKPOINT_INTERVAL == 0:
                self.save_checkpoint()
            
            current_lr = self.optimizer.param_groups[0]['lr']
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'p_loss': f'{policy_loss.item():.4f}',
                'v_loss': f'{value_loss.item():.4f}',
                'lr': f'{current_lr:.6f}'
            })
        
        avg_loss = total_loss / max(1, n_batches)
        print(f"  Chunk {chunk_idx} Epoch {epoch+1} "
              f"avg loss: {avg_loss:.4f}")
    
    def _validate(self, loader, epoch: int, chunk_idx: int) -> float:
        """Run validation and return average loss."""
        self.model.eval()
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        total_correct = 0
        total_samples = 0
        n_batches = 0
        
        with torch.no_grad():
            for batch_states, batch_policies, batch_values in loader:
                batch_states = batch_states.to(self.device, non_blocking=True)
                batch_policies = batch_policies.to(self.device, non_blocking=True)
                batch_values = batch_values.to(self.device, non_blocking=True)
                
                if self.scaler is not None:
                    with autocast("cuda"):
                        policy_logits, value_pred = self.model(batch_states)
                        policy_loss = F.cross_entropy(
                            policy_logits, batch_policies)
                        value_loss = F.mse_loss(value_pred, batch_values)
                        loss = policy_loss + value_loss
                else:
                    policy_logits, value_pred = self.model(batch_states)
                    policy_loss = F.cross_entropy(
                        policy_logits, batch_policies)
                    value_loss = F.mse_loss(value_pred, batch_values)
                    loss = policy_loss + value_loss
                
                total_loss += loss.item()
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                
                # Policy accuracy (top-1)
                _, predicted = policy_logits.max(1)
                total_correct += predicted.eq(batch_policies).sum().item()
                total_samples += batch_policies.size(0)
                n_batches += 1
        
        avg_loss = total_loss / max(1, n_batches)
        accuracy = total_correct / max(1, total_samples)
        
        global_epoch = (self.total_chunks_done * EPOCHS_PER_CHUNK) + epoch
        self.writer.add_scalar('val/loss', avg_loss, global_epoch)
        self.writer.add_scalar(
            'val/policy_loss',
            total_policy_loss / max(1, n_batches), global_epoch)
        self.writer.add_scalar(
            'val/value_loss',
            total_value_loss / max(1, n_batches), global_epoch)
        self.writer.add_scalar(
            'val/policy_accuracy', accuracy, global_epoch)
        
        print(f"  Validation -- loss: {avg_loss:.4f}, "
              f"policy_acc: {accuracy:.3%}")
        return avg_loss


if __name__ == "__main__":
    trainer = SupervisedTrainer()
    trainer.train()
