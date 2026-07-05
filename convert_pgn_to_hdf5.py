"""
=============================================================================
 ChessWala -- PGN to HDF5 Converter
=============================================================================
 Converts raw PGN files into pre-encoded HDF5 binary format for fast training.
 
 Why HDF5?
   - Zero re-parsing: PGN is parsed ONCE, then training loads raw tensors
   - Memory-mapped: HDF5 supports lazy loading (only loads what you need)
   - Compressed: ~60% smaller than raw numpy arrays via gzip/lzf compression
   - Random access: DataLoader can grab any position without reading the file
   - No data loss: exact same encoding as the training pipeline uses
   - Metadata preserved: game headers, ELO filters, and encoding params stored
 
 Data format stored in HDF5:
   - states:   uint8   [N, 18, 8, 8]  -- board encoding (binary 0/1, cast to .float() in training)
   - policies: int64   [N]             -- move policy index (0-4671)
   - values:   float32 [N]             -- game result from current player's POV
 
 Usage:
   python convert_pgn_to_hdf5.py
   python convert_pgn_to_hdf5.py --min-elo 1800 --max-games 500000
   python convert_pgn_to_hdf5.py --compression lzf   (faster, less compression)
   python convert_pgn_to_hdf5.py --compression gzip  (slower, max compression)
 
 After conversion, update 2_train_supervised.py to use the HDF5 dataset.
=============================================================================
"""
import os
import sys
import gc
import time
import argparse
import json
import hashlib
from datetime import datetime

import numpy as np
import h5py
import chess
import chess.pgn
import io
import multiprocessing as mp
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from model.encoding import encode_board_for_current_player, move_to_policy_index


# ─── Constants ──────────────────────────────────────────────────────────────

# How many games to parse per multiprocessing batch
PARSE_BATCH_SIZE = 10_000

# How many positions to buffer in RAM before flushing to HDF5
# 2M positions * 18*8*8 bytes (uint8) = ~2.3 GB per flush -- fine for 64GB DDR5
FLUSH_THRESHOLD = 2_000_000

# HDF5 chunk size (for internal storage chunks, not training chunks)
# Tuned for good sequential + random access performance
HDF5_CHUNK_ROWS = 8192


# ─── PGN Parsing (same as supervised.py for exact consistency) ──────────────

def parse_single_game(args) -> list:
    """
    Parse a single PGN game text into training examples.
    Returns list of (board_state, policy_index, game_result_for_current_player).
    
    Accepts a tuple of (pgn_text, min_elo) to support ELO filtering.
    """
    if isinstance(args, tuple):
        pgn_text, min_elo = args
    else:
        pgn_text = args
        min_elo = 0
    
    examples = []
    try:
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None:
            return examples
        
        # ELO filter (skip games below threshold)
        if min_elo > 0:
            try:
                white_elo = int(game.headers.get("WhiteElo", "0"))
                black_elo = int(game.headers.get("BlackElo", "0"))
                if white_elo < min_elo or black_elo < min_elo:
                    return examples
            except ValueError:
                pass  # If ELO can't be parsed, include the game
        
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


def count_games_in_file(pgn_path: str) -> int:
    """Fast count of games by counting [Event lines."""
    count = 0
    with open(pgn_path, 'r', errors='ignore') as f:
        for line in f:
            if line.startswith('[Event '):
                count += 1
    return count


def compute_file_hash(filepath: str, block_size: int = 65536) -> str:
    """Compute SHA-256 hash of a file for integrity verification."""
    sha256 = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while True:
            block = f.read(block_size)
            if not block:
                break
            sha256.update(block)
    return sha256.hexdigest()


# ─── HDF5 Writer ────────────────────────────────────────────────────────────

class HDF5Writer:
    """
    Manages incremental writing of training data to HDF5.
    Uses resizable datasets so we don't need to know total size upfront.
    """
    
    def __init__(self, output_path: str, compression: str = "lzf",
                 compression_level: int = 4):
        self.output_path = output_path
        self.compression = compression
        self.compression_opts = compression_level if compression == "gzip" else None
        
        # Buffers
        self.states_buf = []
        self.policies_buf = []
        self.values_buf = []
        self.buf_count = 0
        self.total_written = 0
        
        # Create HDF5 file
        self.f = h5py.File(output_path, 'w')
        
        # Create resizable datasets
        # States stored as uint8 (binary 0/1 planes) -- 4x smaller than float32
        # Must cast to .float() or .half() in training loop before feeding to model
        self.ds_states = self.f.create_dataset(
            'states',
            shape=(0, 18, 8, 8),
            maxshape=(None, 18, 8, 8),
            dtype=np.uint8,
            chunks=(HDF5_CHUNK_ROWS, 18, 8, 8),
            compression=self.compression,
            compression_opts=self.compression_opts,
        )
        
        self.ds_policies = self.f.create_dataset(
            'policies',
            shape=(0,),
            maxshape=(None,),
            dtype=np.int64,
            chunks=(HDF5_CHUNK_ROWS,),
            compression=self.compression,
            compression_opts=self.compression_opts,
        )
        
        self.ds_values = self.f.create_dataset(
            'values',
            shape=(0,),
            maxshape=(None,),
            dtype=np.float32,
            chunks=(HDF5_CHUNK_ROWS,),
            compression=self.compression,
            compression_opts=self.compression_opts,
        )
    
    def add_examples(self, states, policies, values):
        """Add a batch of examples to the buffer."""
        self.states_buf.append(states)
        self.policies_buf.append(policies)
        self.values_buf.append(values)
        self.buf_count += len(states)
        
        if self.buf_count >= FLUSH_THRESHOLD:
            self.flush()
    
    def flush(self):
        """Write buffered data to HDF5 file."""
        if self.buf_count == 0:
            return
        
        # Concatenate buffers and cast states to uint8 for compact storage
        states = np.concatenate(self.states_buf, axis=0).astype(np.uint8)
        policies = np.concatenate(self.policies_buf, axis=0)
        values = np.concatenate(self.values_buf, axis=0)
        
        n = len(states)
        old_size = self.total_written
        new_size = old_size + n
        
        # Resize datasets
        self.ds_states.resize(new_size, axis=0)
        self.ds_policies.resize(new_size, axis=0)
        self.ds_values.resize(new_size, axis=0)
        
        # Write data
        self.ds_states[old_size:new_size] = states
        self.ds_policies[old_size:new_size] = policies
        self.ds_values[old_size:new_size] = values
        
        self.total_written = new_size
        
        # Clear buffers
        self.states_buf = []
        self.policies_buf = []
        self.values_buf = []
        self.buf_count = 0
        
        del states, policies, values
        gc.collect()
    
    def finalize(self, metadata: dict):
        """Flush remaining data and write metadata attributes."""
        self.flush()
        
        # Store metadata as HDF5 attributes
        for key, value in metadata.items():
            if isinstance(value, dict):
                self.f.attrs[key] = json.dumps(value)
            else:
                self.f.attrs[key] = value
        
        self.f.close()
    
    @property
    def count(self):
        return self.total_written + self.buf_count


def parse_game_batch(games_text: list, num_workers: int, min_elo: int = 0):
    """Parse a batch of game texts using multiprocessing. Returns numpy arrays."""
    args_list = [(g, min_elo) for g in games_text]
    
    try:
        with mp.Pool(num_workers) as pool:
            results = pool.map(parse_single_game, args_list, chunksize=100)
    except Exception:
        # Fallback to single-process
        results = [parse_single_game(a) for a in args_list]
    
    all_states = []
    all_policies = []
    all_values = []
    
    for game_examples in results:
        for state, policy_idx, value in game_examples:
            all_states.append(state)
            all_policies.append(policy_idx)
            all_values.append(value)
    
    if not all_states:
        return (np.empty((0, 18, 8, 8), dtype=np.uint8),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.float32))
    
    # Store as uint8 (binary planes) -- 4x smaller than float32
    states = np.array(all_states, dtype=np.uint8)
    policies = np.array(all_policies, dtype=np.int64)
    values = np.array(all_values, dtype=np.float32)
    
    del all_states, all_policies, all_values, results
    return states, policies, values


# ─── Main Converter ─────────────────────────────────────────────────────────

def convert_pgn_to_hdf5(pgn_path: str, output_path: str,
                         min_elo: int = 0, max_games: int = 0,
                         compression: str = "lzf",
                         compression_level: int = 4,
                         num_workers: int = None):
    """
    Convert a PGN file to HDF5 format.
    
    Args:
        pgn_path: Path to input PGN file
        output_path: Path for output HDF5 file
        min_elo: Minimum ELO for both players (0 = no filter)
        max_games: Maximum number of games to process (0 = all)
        compression: 'lzf' (fast) or 'gzip' (small)
        compression_level: gzip level 1-9 (ignored for lzf)
        num_workers: Number of parallel workers (default: auto)
    """
    if num_workers is None:
        # 16 workers = half of Ryzen 9 9950X's 32 threads
        num_workers = 16
    
    print(f"\n{'=' * 70}")
    print(f"  ChessWala -- PGN -> HDF5 Converter")
    print(f"{'=' * 70}")
    print(f"  Input:       {pgn_path}")
    print(f"  Output:      {output_path}")
    print(f"  Compression: {compression}" +
          (f" (level {compression_level})" if compression == "gzip" else ""))
    print(f"  Workers:     {num_workers}")
    print(f"  Min ELO:     {min_elo if min_elo > 0 else 'No filter'}")
    print(f"  Max games:   {max_games if max_games > 0 else 'All'}")
    print(f"{'=' * 70}\n")
    
    # Count games first
    print("  Counting games...")
    total_games = count_games_in_file(pgn_path)
    games_to_process = min(total_games, max_games) if max_games > 0 else total_games
    print(f"  Total games in PGN: {total_games:,}")
    print(f"  Games to process:   {games_to_process:,}")
    
    input_size = os.path.getsize(pgn_path)
    print(f"  Input file size:    {input_size / (1024**3):.2f} GB")
    
    # Initialize HDF5 writer
    writer = HDF5Writer(output_path, compression, compression_level)
    
    # Parse PGN and write to HDF5
    start_time = time.time()
    games_read = 0
    games_parsed = 0
    game_batch = []
    current_game_lines = []
    
    # Stats
    stats = {
        'games_total': 0,
        'games_with_result': 0,
        'games_filtered_elo': 0,
        'positions_total': 0,
        'white_wins': 0,
        'black_wins': 0,
        'draws': 0,
    }
    
    print(f"\n  Processing PGN file...\n")
    pbar = tqdm(total=games_to_process, desc="  Games", unit="game",
                bar_format='  {l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
    
    with open(pgn_path, 'r', errors='ignore') as f:
        for line in f:
            if line.startswith('[Event ') and current_game_lines:
                game_text = '\n'.join(current_game_lines)
                game_batch.append(game_text)
                games_read += 1
                current_game_lines = []
                
                # Check max games limit
                if max_games > 0 and games_read >= max_games:
                    break
                
                # Process batch when full
                if len(game_batch) >= PARSE_BATCH_SIZE:
                    states, policies, values = parse_game_batch(
                        game_batch, num_workers, min_elo
                    )
                    
                    if len(states) > 0:
                        writer.add_examples(states, policies, values)
                        stats['positions_total'] += len(states)
                    
                    games_parsed += len(game_batch)
                    pbar.update(len(game_batch))
                    game_batch = []
                    
                    del states, policies, values
                    gc.collect()
            
            current_game_lines.append(line.rstrip())
    
    # Process remaining games
    if current_game_lines:
        game_batch.append('\n'.join(current_game_lines))
    
    if game_batch:
        states, policies, values = parse_game_batch(
            game_batch, num_workers, min_elo
        )
        
        if len(states) > 0:
            writer.add_examples(states, policies, values)
            stats['positions_total'] += len(states)
        
        games_parsed += len(game_batch)
        pbar.update(len(game_batch))
        
        del states, policies, values
        gc.collect()
    
    pbar.close()
    
    elapsed = time.time() - start_time
    
    # Build metadata
    metadata = {
        'format_version': 1,
        'created_at': datetime.now().isoformat(),
        'source_file': os.path.basename(pgn_path),
        'source_size_bytes': input_size,
        'total_positions': writer.total_written + writer.buf_count,
        'games_processed': games_parsed,
        'min_elo_filter': min_elo,
        'compression': compression,
        'encoding_planes': 18,
        'board_size': 8,
        'policy_size': 4672,
        'encoding_description': json.dumps({
            'planes_0_5': 'White pieces (P, N, B, R, Q, K)',
            'planes_6_11': 'Black pieces (p, n, b, r, q, k)',
            'plane_12': 'White kingside castling',
            'plane_13': 'White queenside castling',
            'plane_14': 'Black kingside castling',
            'plane_15': 'Black queenside castling',
            'plane_16': 'Turn (1.0 = current player)',
            'plane_17': 'En passant square',
            'perspective': 'Current player (board flipped for Black)',
        }),
        'conversion_time_seconds': elapsed,
        'converter_script': 'convert_pgn_to_hdf5.py',
    }
    
    # Finalize and close
    writer.finalize(metadata)
    
    output_size = os.path.getsize(output_path)
    total_positions = metadata['total_positions']
    
    print(f"\n{'=' * 70}")
    print(f"  Conversion Complete!")
    print(f"{'=' * 70}")
    print(f"  Positions extracted: {total_positions:,}")
    print(f"  Games processed:     {games_parsed:,}")
    print(f"  Input size:          {input_size / (1024**3):.2f} GB (PGN text)")
    print(f"  Output size:         {output_size / (1024**3):.2f} GB (HDF5 {compression})")
    print(f"  Compression ratio:   {input_size / max(1, output_size):.1f}x")
    print(f"  Time elapsed:        {elapsed / 60:.1f} minutes")
    print(f"  Speed:               {games_parsed / max(1, elapsed):.0f} games/sec")
    print(f"  Output file:         {output_path}")
    print(f"{'=' * 70}\n")
    
    return output_path


# ─── Verification ────────────────────────────────────────────────────────────

def verify_hdf5(hdf5_path: str, sample_count: int = 10):
    """Verify the HDF5 file integrity and print summary stats."""
    print(f"\n  Verifying: {hdf5_path}")
    
    with h5py.File(hdf5_path, 'r') as f:
        # Check datasets exist
        assert 'states' in f, "Missing 'states' dataset"
        assert 'policies' in f, "Missing 'policies' dataset"
        assert 'values' in f, "Missing 'values' dataset"
        
        n = len(f['states'])
        assert n == len(f['policies']) == len(f['values']), \
            f"Dataset length mismatch: {n} vs {len(f['policies'])} vs {len(f['values'])}"
        
        print(f"  [OK] Total positions: {n:,}")
        print(f"  [OK] States shape:    {f['states'].shape} ({f['states'].dtype})")
        print(f"  [OK] Policies shape:  {f['policies'].shape} ({f['policies'].dtype})")
        print(f"  [OK] Values shape:    {f['values'].shape} ({f['values'].dtype})")
        print(f"  [OK] Compression:     {f['states'].compression}")
        
        # Check metadata
        print(f"\n  Metadata:")
        for key in f.attrs:
            val = f.attrs[key]
            if isinstance(val, str) and len(val) > 100:
                val = val[:100] + "..."
            print(f"    {key}: {val}")
        
        # Sample some data to verify ranges
        if n > 0:
            sample_idx = np.random.choice(n, min(sample_count, n), replace=False)
            sample_states = f['states'][sorted(sample_idx)]
            sample_policies = f['policies'][sorted(sample_idx)]
            sample_values = f['values'][sorted(sample_idx)]
            
            print(f"\n  Sample check ({len(sample_idx)} positions):")
            print(f"    States min/max:   {sample_states.min():.1f} / {sample_states.max():.1f}")
            print(f"    Policy min/max:   {sample_policies.min()} / {sample_policies.max()}")
            print(f"    Values min/max:   {sample_values.min():.1f} / {sample_values.max():.1f}")
            
            # Verify board encoding has valid values (supports both uint8 and float32)
            states_dtype = f['states'].dtype
            if states_dtype == np.uint8:
                assert sample_states.min() >= 0, "States contain negative values"
                assert sample_states.max() <= 1, "States > 1 (expected binary 0/1)"
            else:
                assert sample_states.min() >= 0.0, "States contain negative values"
                assert sample_states.max() <= 1.0, "States contain values > 1.0"
            assert sample_policies.min() >= 0, "Negative policy index"
            assert sample_policies.max() < 4672, "Policy index out of range"
            assert sample_values.min() >= -1.0, "Value below -1.0"
            assert sample_values.max() <= 1.0, "Value above 1.0"
            
            # Value distribution
            values_all = f['values'][:]
            n_white_wins = np.sum(values_all > 0.5)
            n_black_wins = np.sum(values_all < -0.5)
            n_draws = np.sum(np.abs(values_all) < 0.5)
            print(f"\n  Value distribution:")
            print(f"    Current player wins: {n_white_wins:,} ({n_white_wins/n:.1%})")
            print(f"    Current player loses: {n_black_wins:,} ({n_black_wins/n:.1%})")
            print(f"    Draws:                {n_draws:,} ({n_draws/n:.1%})")
            del values_all
        
        print(f"\n  [OK] All checks passed!")

        # Remind about dtype casting
        if f['states'].dtype == np.uint8:
            print("\n  [!] REMINDER: States are uint8. In your training loop, cast with:")
            print("      batch_states = batch_states.float()   # or .half() for FP16")
            print("      (HDF5ChessDataset in supervised.py handles this automatically)")


# ─── CLI Entry Point ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="ChessWala -- Convert PGN files to HDF5 binary format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python convert_pgn_to_hdf5.py                           # Convert all PGN files
  python convert_pgn_to_hdf5.py --min-elo 1800            # Only 1800+ ELO games
  python convert_pgn_to_hdf5.py --max-games 500000        # Limit to 500K games
  python convert_pgn_to_hdf5.py --compression gzip        # Max compression
  python convert_pgn_to_hdf5.py --verify-only             # Verify existing file
        """)
    
    parser.add_argument('--input', type=str, default=None,
                        help='Input PGN file (default: all files in data/pgn/)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output HDF5 file (default: data/processed/<name>.h5)')
    parser.add_argument('--min-elo', type=int, default=0,
                        help='Minimum ELO for both players (default: 0 = no filter)')
    parser.add_argument('--max-games', type=int, default=0,
                        help='Maximum games to process (default: 0 = all)')
    parser.add_argument('--compression', choices=['lzf', 'gzip', 'none'],
                        default='lzf',
                        help='Compression algorithm (default: lzf)')
    parser.add_argument('--compression-level', type=int, default=4,
                        help='Gzip compression level 1-9 (default: 4)')
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of parallel workers (default: auto)')
    parser.add_argument('--verify-only', action='store_true',
                        help='Only verify an existing HDF5 file')
    
    args = parser.parse_args()
    
    # Windows multiprocessing safety
    mp.set_start_method('spawn', force=True)
    
    # Handle verify-only mode
    if args.verify_only:
        if args.output:
            verify_hdf5(args.output)
        else:
            # Find all .h5 files in processed dir
            import glob
            h5_files = glob.glob(os.path.join(config.PROCESSED_DIR, "*.h5"))
            if not h5_files:
                print("No HDF5 files found in data/processed/")
                sys.exit(1)
            for h5f in h5_files:
                verify_hdf5(h5f)
        return
    
    # Find PGN files
    if args.input:
        pgn_files = [args.input]
    else:
        import glob
        pgn_files = sorted(glob.glob(os.path.join(config.PGN_DIR, "*.pgn")))
    
    if not pgn_files:
        print("\n  [!] No PGN files found!")
        print("  Place your PGN files in data/pgn/ and try again.")
        sys.exit(1)
    
    # Convert each PGN file
    for pgn_path in pgn_files:
        if args.output:
            output_path = args.output
        else:
            base_name = os.path.splitext(os.path.basename(pgn_path))[0]
            if args.min_elo > 0:
                base_name += f"_elo{args.min_elo}"
            output_path = os.path.join(config.PROCESSED_DIR, f"{base_name}.h5")
        
        print(f"\n  Converting: {os.path.basename(pgn_path)}")
        
        compression = args.compression if args.compression != 'none' else None
        
        convert_pgn_to_hdf5(
            pgn_path=pgn_path,
            output_path=output_path,
            min_elo=args.min_elo,
            max_games=args.max_games,
            compression=compression,
            compression_level=args.compression_level,
            num_workers=args.workers,
        )
        
        # Verify the output
        verify_hdf5(output_path)
    
    print("\n  All conversions complete! [OK]")
    print(f"  HDF5 files are in: {config.PROCESSED_DIR}")
    print(f"\n  Next step: Run 2_train_supervised.py (it will auto-detect HDF5 files)")


if __name__ == "__main__":
    main()
