"""
=============================================================================
 ChessWala — Lichess Dataset Filter
=============================================================================
 Takes a Lichess .pgn.zst file, decompresses it on-the-fly, and extracts
 only games where BOTH players are rated 2200+.
 
 This avoids needing to decompress the full 200GB+ PGN to disk.
 Instead it streams directly: .zst -> filter -> filtered .pgn
 
 Usage:
   python filter_lichess.py "path/to/lichess_db_standard_rated_2025-12.pgn.zst"
   
 Output will be saved to: data/pgn/lichess_2025-12_2200plus.pgn
=============================================================================
"""
import os
import sys
import time
import zstandard as zstd
import io

# Where to save the filtered output
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pgn")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MIN_ELO = 2200


def filter_lichess_zst(zst_path: str, min_elo: int = MIN_ELO):
    """
    Stream-decompress a .pgn.zst file and filter games by ELO rating.
    This never writes the full decompressed file to disk — saves ~170GB+ of space.
    """
    if not os.path.exists(zst_path):
        print(f"ERROR: File not found: {zst_path}")
        sys.exit(1)
    
    # Extract month from filename for output naming
    basename = os.path.basename(zst_path)
    # Try to extract date like "2025-12" from filename
    import re
    date_match = re.search(r'(\d{4}-\d{2})', basename)
    date_str = date_match.group(1) if date_match else "filtered"
    
    output_path = os.path.join(OUTPUT_DIR, f"lichess_{date_str}_{min_elo}plus.pgn")
    
    if os.path.exists(output_path):
        size_mb = os.path.getsize(output_path) / 1024 / 1024
        print(f"Output already exists: {output_path} ({size_mb:.1f} MB)")
        print("Delete it first if you want to re-filter.")
        return output_path
    
    file_size = os.path.getsize(zst_path)
    print("=" * 60)
    print("  ChessWala -- Lichess Dataset Filter")
    print("=" * 60)
    print(f"  Input:      {basename}")
    print(f"  Size:       {file_size / 1024 / 1024 / 1024:.1f} GB")
    print(f"  Min ELO:    {min_elo}")
    print(f"  Output:     {output_path}")
    print("=" * 60)
    print()
    print("  Streaming decompression + filtering...")
    print("  (This reads the .zst directly -- no need to decompress to disk)")
    print()
    
    dctx = zstd.ZstdDecompressor()
    
    total_games = 0
    kept_games = 0
    current_game_lines = []
    white_elo = 0
    black_elo = 0
    in_headers = True
    bytes_read = 0
    
    start_time = time.time()
    last_report = start_time
    
    tmp_output = output_path + ".tmp"
    
    try:
        with open(zst_path, 'rb') as compressed_file:
            reader = dctx.stream_reader(compressed_file)
            # Wrap in a text reader for line-by-line processing
            text_stream = io.TextIOWrapper(reader, encoding='utf-8', errors='replace')
            
            with open(tmp_output, 'w', encoding='utf-8') as out_file:
                for line in text_stream:
                    current_game_lines.append(line)
                    
                    # Parse ELO from headers
                    if line.startswith('[WhiteElo "'):
                        try:
                            white_elo = int(line.split('"')[1])
                        except (IndexError, ValueError):
                            white_elo = 0
                    
                    elif line.startswith('[BlackElo "'):
                        try:
                            black_elo = int(line.split('"')[1])
                        except (IndexError, ValueError):
                            black_elo = 0
                    
                    # Detect end of game (empty line after moves)
                    # Lichess PGN format: headers, empty line, moves, empty line
                    elif line.startswith('[Event ') and total_games > 0:
                        # Previous game just ended, process it
                        total_games += 1
                        
                        if white_elo >= min_elo and black_elo >= min_elo:
                            # Write all lines of this game except the new [Event line
                            for game_line in current_game_lines[:-1]:
                                out_file.write(game_line)
                            kept_games += 1
                        
                        # Start new game with the current [Event line
                        current_game_lines = [line]
                        white_elo = 0
                        black_elo = 0
                        
                        # Progress reporting
                        now = time.time()
                        if now - last_report >= 5.0:  # Report every 5 seconds
                            elapsed = now - start_time
                            rate = total_games / elapsed
                            pct = (kept_games / max(1, total_games)) * 100
                            print(
                                f"  Processed: {total_games:>12,} games | "
                                f"Kept: {kept_games:>8,} ({pct:.1f}%) | "
                                f"Rate: {rate:,.0f} games/sec | "
                                f"Time: {elapsed:.0f}s"
                            )
                            last_report = now
                
                # Handle the very last game
                total_games += 1
                if white_elo >= min_elo and black_elo >= min_elo:
                    for game_line in current_game_lines:
                        out_file.write(game_line)
                    kept_games += 1
        
        # Atomic rename
        if os.path.exists(output_path):
            os.remove(output_path)
        os.rename(tmp_output, output_path)
        
    except KeyboardInterrupt:
        print("\n\n  Interrupted! Saving what we have so far...")
        if os.path.exists(tmp_output):
            if os.path.exists(output_path):
                os.remove(output_path)
            os.rename(tmp_output, output_path)
        print(f"  Partial output saved to: {output_path}")
    
    except Exception as e:
        print(f"\n  ERROR: {e}")
        if os.path.exists(tmp_output):
            os.remove(tmp_output)
        raise
    
    elapsed = time.time() - start_time
    output_size = os.path.getsize(output_path) / 1024 / 1024
    
    print()
    print("=" * 60)
    print("  DONE!")
    print("=" * 60)
    print(f"  Total games processed: {total_games:,}")
    print(f"  Games kept (>={min_elo}):  {kept_games:,}")
    print(f"  Filter rate:           {kept_games/max(1,total_games)*100:.1f}%")
    print(f"  Output size:           {output_size:.1f} MB")
    print(f"  Time elapsed:          {elapsed/60:.1f} minutes")
    print(f"  Output saved to:       {output_path}")
    print()
    print("  Next step: python 2_train_supervised.py")
    print("=" * 60)
    
    return output_path



if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python filter_lichess.py <path_to_lichess.pgn.zst>")
        print()
        print("Example:")
        print('  python filter_lichess.py "C:\\Users\\Saad\\Downloads\\lichess_db_standard_rated_2025-12.pgn.zst"')
        sys.exit(1)
    
    zst_path = sys.argv[1]
    filter_lichess_zst(zst_path)
