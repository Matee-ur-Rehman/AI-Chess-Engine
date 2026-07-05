"""
=============================================================================
 ChessWala -- Dataset Downloader (with Pause/Resume/Stop)
=============================================================================
 Downloads chess game databases for supervised pretraining.

 Controls during download:
   [P] Pause download    -- saves progress, frees your bandwidth
   [R] Resume download   -- continues from where you left off
   [Q] Quit / Stop       -- saves progress and exits cleanly

 Resumable: If you close the script or lose power, just run it again.
 It will automatically continue from where it stopped.
=============================================================================
"""
import os
import sys
import time
import threading
import requests
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ─── Download State Machine ─────────────────────────────────────────────────

class DownloadState:
    DOWNLOADING = "downloading"
    PAUSED = "paused"
    STOPPED = "stopped"
    COMPLETED = "completed"


class ResumableDownloader:
    """
    Downloads large files with full pause/resume/stop support.
    Uses HTTP Range headers to resume from where it left off.
    Saves progress metadata so it survives restarts and power outages.
    """

    def __init__(self):
        self.state = DownloadState.STOPPED
        self._lock = threading.Lock()
        self._pause_event = threading.Event()
        self._pause_event.set()  # Start unpaused
        self._stop_flag = False

    def pause(self):
        with self._lock:
            if self.state == DownloadState.DOWNLOADING:
                self.state = DownloadState.PAUSED
                self._pause_event.clear()
                print("\n  [PAUSED] Download paused. Press [R] to resume or [Q] to quit.")

    def resume(self):
        with self._lock:
            if self.state == DownloadState.PAUSED:
                self.state = DownloadState.DOWNLOADING
                self._pause_event.set()
                print("\n  [RESUMED] Download continuing...")

    def stop(self):
        with self._lock:
            self._stop_flag = True
            self.state = DownloadState.STOPPED
            self._pause_event.set()  # Unblock if paused so thread can exit

    def download(self, url: str, dest_path: str, description: str = "Downloading") -> bool:
        """
        Download a file with pause/resume support.

        - If dest_path already exists (completed), returns True immediately.
        - If dest_path.part exists (partial), resumes from that point.
        - Saves a .meta JSON file alongside the partial file to track progress.
        """
        if os.path.exists(dest_path):
            size_mb = os.path.getsize(dest_path) / 1024 / 1024
            print(f"  Already downloaded: {os.path.basename(dest_path)} ({size_mb:.1f} MB)")
            return True

        part_path = dest_path + ".part"
        meta_path = dest_path + ".meta"

        # Check how much we already have
        downloaded_bytes = 0
        if os.path.exists(part_path):
            downloaded_bytes = os.path.getsize(part_path)

        # Get total file size with a HEAD request
        total_size = 0
        try:
            head = requests.head(url, timeout=15, allow_redirects=True)
            total_size = int(head.headers.get('content-length', 0))
            accepts_ranges = head.headers.get('accept-ranges', 'none').lower() != 'none'
        except Exception as e:
            print(f"  Warning: Could not get file info: {e}")
            accepts_ranges = True  # Try anyway

        if downloaded_bytes > 0 and total_size > 0:
            pct = downloaded_bytes / total_size * 100
            print(f"  Resuming download from {downloaded_bytes / 1024 / 1024:.1f} MB "
                  f"/ {total_size / 1024 / 1024:.1f} MB ({pct:.1f}%)")
        elif downloaded_bytes > 0:
            print(f"  Resuming download from {downloaded_bytes / 1024 / 1024:.1f} MB")

        if total_size > 0 and downloaded_bytes >= total_size:
            # Download was already complete, just rename
            print(f"  Download already complete, finalizing...")
            os.rename(part_path, dest_path)
            self._cleanup_meta(meta_path)
            return True

        # Set up Range header for resume
        headers = {}
        if downloaded_bytes > 0 and accepts_ranges:
            headers['Range'] = f'bytes={downloaded_bytes}-'

        # Start download
        self.state = DownloadState.DOWNLOADING
        self._stop_flag = False
        self._pause_event.set()

        try:
            response = requests.get(url, headers=headers, stream=True, timeout=30)

            # If server returns 200 (not 206), it doesn't support Range -- restart
            if response.status_code == 200 and downloaded_bytes > 0:
                print("  Server doesn't support resume, restarting download...")
                downloaded_bytes = 0
                total_size = int(response.headers.get('content-length', 0))
            elif response.status_code == 206:
                # Partial content -- good, we're resuming
                content_range = response.headers.get('content-range', '')
                if '/' in content_range:
                    total_size = int(content_range.split('/')[-1])
            elif response.status_code != 200:
                print(f"  ERROR: Server returned HTTP {response.status_code}")
                return False

            # Open file in append mode (resume) or write mode (fresh start)
            mode = 'ab' if downloaded_bytes > 0 and response.status_code == 206 else 'wb'
            if mode == 'wb':
                downloaded_bytes = 0

            chunk_size = 1024 * 256  # 256KB chunks
            last_print = time.time()
            start_time = time.time()
            session_start_bytes = downloaded_bytes

            with open(part_path, mode) as f:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    # Check stop flag
                    if self._stop_flag:
                        self._save_meta(meta_path, downloaded_bytes, total_size)
                        print(f"\n  [STOPPED] Progress saved at "
                              f"{downloaded_bytes / 1024 / 1024:.1f} MB. "
                              f"Run again to resume.")
                        return False

                    # Check pause -- this blocks until resumed
                    self._pause_event.wait()

                    if chunk:
                        f.write(chunk)
                        downloaded_bytes += len(chunk)

                    # Print progress every 2 seconds
                    now = time.time()
                    if now - last_print >= 2.0:
                        elapsed = now - start_time
                        session_bytes = downloaded_bytes - session_start_bytes
                        speed = session_bytes / max(0.1, elapsed)

                        if total_size > 0:
                            pct = downloaded_bytes / total_size * 100
                            remaining = (total_size - downloaded_bytes) / max(1, speed)
                            mins, secs = divmod(int(remaining), 60)
                            hrs, mins = divmod(mins, 60)

                            bar_width = 30
                            filled = int(bar_width * downloaded_bytes / total_size)
                            bar = "#" * filled + "-" * (bar_width - filled)

                            print(
                                f"\r  [{bar}] {pct:5.1f}% | "
                                f"{downloaded_bytes/1024/1024:.0f}/{total_size/1024/1024:.0f} MB | "
                                f"{speed/1024/1024:.1f} MB/s | "
                                f"ETA: {hrs}h{mins:02d}m{secs:02d}s   ",
                                end="", flush=True
                            )
                        else:
                            print(
                                f"\r  Downloaded: {downloaded_bytes/1024/1024:.1f} MB | "
                                f"{speed/1024/1024:.1f} MB/s   ",
                                end="", flush=True
                            )

                        last_print = now

                        # Save meta periodically (every ~10 seconds effectively)
                        self._save_meta(meta_path, downloaded_bytes, total_size)

            # Download complete
            print(f"\n  Download complete: {downloaded_bytes / 1024 / 1024:.1f} MB")

            # Rename .part to final name
            if os.path.exists(dest_path):
                os.remove(dest_path)
            os.rename(part_path, dest_path)
            self._cleanup_meta(meta_path)

            self.state = DownloadState.COMPLETED
            return True

        except KeyboardInterrupt:
            self._save_meta(meta_path, downloaded_bytes, total_size)
            print(f"\n  [INTERRUPTED] Progress saved. Run again to resume.")
            return False

        except Exception as e:
            self._save_meta(meta_path, downloaded_bytes, total_size)
            print(f"\n  ERROR: {e}")
            print(f"  Progress saved at {downloaded_bytes/1024/1024:.1f} MB. Run again to resume.")
            return False

    def _save_meta(self, meta_path, downloaded, total):
        try:
            tmp = meta_path + ".tmp"
            with open(tmp, 'w') as f:
                json.dump({
                    'downloaded_bytes': downloaded,
                    'total_bytes': total,
                    'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
                }, f)
            if os.path.exists(meta_path):
                os.remove(meta_path)
            os.rename(tmp, meta_path)
        except:
            pass

    def _cleanup_meta(self, meta_path):
        try:
            if os.path.exists(meta_path):
                os.remove(meta_path)
        except:
            pass


# ─── Keyboard Listener ──────────────────────────────────────────────────────

def start_key_listener(downloader: ResumableDownloader):
    """
    Runs in a background thread, listening for P/R/Q keypresses.
    Works on Windows using msvcrt.
    """
    def listener():
        try:
            import msvcrt
            while downloader.state not in (DownloadState.STOPPED, DownloadState.COMPLETED):
                if msvcrt.kbhit():
                    key = msvcrt.getch().decode('utf-8', errors='ignore').lower()
                    if key == 'p':
                        downloader.pause()
                    elif key == 'r':
                        downloader.resume()
                    elif key == 'q':
                        downloader.stop()
                        break
                time.sleep(0.1)
        except ImportError:
            # Non-Windows fallback (won't have real-time key detection)
            pass

    thread = threading.Thread(target=listener, daemon=True)
    thread.start()
    return thread


# ─── Sample Data Generator ──────────────────────────────────────────────────

def download_sample_data():
    """Generate a small sample dataset for testing the pipeline."""
    print("\n" + "=" * 60)
    print("  Generating Sample Dataset")
    print("=" * 60)

    sample_path = os.path.join(config.PGN_DIR, "sample_games.pgn")

    if os.path.exists(sample_path):
        print("  Sample data already exists")
        return

    print("  Generating sample training games...")

    import chess
    import chess.pgn
    import random

    games_pgn = []
    for game_idx in range(1000):
        game = chess.pgn.Game()
        game.headers["Event"] = "Sample Training"
        game.headers["White"] = "Player1"
        game.headers["Black"] = "Player2"
        game.headers["WhiteElo"] = "2400"
        game.headers["BlackElo"] = "2400"

        board = game.board()
        node = game
        move_count = 0

        while not board.is_game_over() and move_count < 80:
            legal_moves = list(board.legal_moves)
            if not legal_moves:
                break
            scored = []
            for m in legal_moves:
                score = random.random()
                if board.is_capture(m): score += 0.3
                to_file = chess.square_file(m.to_square)
                to_rank = chess.square_rank(m.to_square)
                center_dist = abs(to_file - 3.5) + abs(to_rank - 3.5)
                score -= center_dist * 0.02
                scored.append((score, m))
            scored.sort(key=lambda x: -x[0])
            move = scored[0][1]
            node = node.add_variation(move)
            board.push(move)
            move_count += 1

        game.headers["Result"] = board.result()
        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
        games_pgn.append(game.accept(exporter))

    with open(sample_path, 'w') as f:
        for pgn_text in games_pgn:
            f.write(pgn_text)
            f.write('\n\n')

    print(f"  Created {len(games_pgn)} sample games")
    print(f"  Saved to: {sample_path}")
    print("\n  [!] This is SAMPLE data for testing the pipeline.")
    print("  For real training, download Lichess or CCRL data.")


# ─── Lichess Downloader ─────────────────────────────────────────────────────

def download_lichess_data(year: int, month: int):
    """Download a Lichess monthly database with pause/resume support."""
    month_str = f"{year}-{month:02d}"
    url = f"https://database.lichess.org/standard/lichess_db_standard_rated_{month_str}.pgn.zst"

    zst_filename = f"lichess_{month_str}.pgn.zst"
    zst_path = os.path.join(config.PGN_DIR, zst_filename)

    print("\n" + "=" * 60)
    print(f"  Downloading Lichess {month_str}")
    print("=" * 60)
    print(f"  URL:    {url}")
    print(f"  Output: {zst_path}")
    print()
    print("  +-----------------------------------------+")
    print("  |  CONTROLS:                              |")
    print("  |    [P] = Pause    (free your bandwidth)  |")
    print("  |    [R] = Resume   (continue download)    |")
    print("  |    [Q] = Quit     (save & exit)          |")
    print("  +-----------------------------------------+")
    print()

    downloader = ResumableDownloader()
    key_thread = start_key_listener(downloader)

    success = downloader.download(url, zst_path, f"lichess_{month_str}")

    if success:
        print(f"\n  Download complete: {zst_path}")
        print(f"\n  Next step: Filter the dataset with:")
        print(f'  python filter_lichess.py "{zst_path}"')
        print(f"\n  Then run: python 2_train_supervised.py")
    else:
        if downloader.state == DownloadState.STOPPED:
            print(f"\n  Download paused/stopped. Run this script again to resume.")


# ─── Main Menu ───────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  ChessWala -- Dataset Downloader")
    print("=" * 60)
    print(f"  Data directory: {config.PGN_DIR}")
    print()

    # Show existing files
    existing = [f for f in os.listdir(config.PGN_DIR) if not f.endswith(('.tmp', '.meta'))]
    if existing:
        print(f"  Found {len(existing)} existing file(s):")
        for f in existing:
            size = os.path.getsize(os.path.join(config.PGN_DIR, f))
            if size > 1024 * 1024 * 1024:
                print(f"    {f} ({size/1024/1024/1024:.2f} GB)")
            else:
                print(f"    {f} ({size/1024/1024:.1f} MB)")

    # Check for partial downloads
    partials = [f for f in os.listdir(config.PGN_DIR) if f.endswith('.part')]
    if partials:
        print(f"\n  Found {len(partials)} partial download(s) (will auto-resume):")
        for f in partials:
            size = os.path.getsize(os.path.join(config.PGN_DIR, f))
            print(f"    {f} ({size/1024/1024/1024:.2f} GB downloaded so far)")

    print()
    print("  Choose an option:")
    print("  [1] Sample data (instant, for testing pipeline)")
    print("  [2] Download Lichess dataset (pausable/resumable)")
    print()

    choice = input("  Enter choice (1/2): ").strip()

    if choice == "1":
        download_sample_data()
    elif choice == "2":
        print()
        year = input("  Year (e.g., 2025): ").strip() or "2025"
        month = input("  Month (e.g., 12): ").strip() or "12"
        try:
            download_lichess_data(int(year), int(month))
        except Exception as e:
            print(f"\n  Error: {e}")
    else:
        print("  Generating sample data by default...")
        download_sample_data()

    print("\n" + "=" * 60)
    print("  Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
