"""
PGN Elo Filter — Streams through a large PGN file and writes out only games
where BOTH players have an Elo rating of 2200 or higher.

Usage:
    python filter_elo.py

The script processes the file line-by-line so it can handle files of any size
without running out of memory. Progress is printed every 100,000 games.
"""

import re
import os
import sys
import time

# ─── Configuration ───────────────────────────────────────────────────────────
INPUT_FILE  = r"d:\Antigravity All\Chess Wala\Project\data\pgn\lichess_2020-02.pgn"
OUTPUT_FILE = r"d:\Antigravity All\Chess Wala\Project\data\pgn\lichess_2020-02_2200plus.pgn"
MIN_ELO     = 2200
# ─────────────────────────────────────────────────────────────────────────────

ELO_RE = re.compile(r'\[(?:WhiteElo|BlackElo)\s+"(\d+)"\]')


def format_size(nbytes: int) -> str:
    """Human-readable file size."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if nbytes < 1024:
            return f"{nbytes:.2f} {unit}"
        nbytes /= 1024
    return f"{nbytes:.2f} PB"


def format_time(seconds: float) -> str:
    """Human-readable elapsed time."""
    h, rem = divmod(int(seconds), 3600)
    m, s   = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def main() -> None:
    # Fix Windows console encoding for Unicode output
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    input_size = os.path.getsize(INPUT_FILE)
    print(f"╔══════════════════════════════════════════════════════════════╗")
    print(f"║  PGN Elo Filter  –  minimum Elo: {MIN_ELO}                      ║")
    print(f"╠══════════════════════════════════════════════════════════════╣")
    print(f"║  Input : {os.path.basename(INPUT_FILE):<51}║")
    print(f"║  Size  : {format_size(input_size):<51}║")
    print(f"║  Output: {os.path.basename(OUTPUT_FILE):<51}║")
    print(f"╚══════════════════════════════════════════════════════════════╝")
    print()

    total_games    = 0
    kept_games     = 0
    bytes_read     = 0
    start_time     = time.time()

    # Accumulate lines for the current game
    game_lines: list[str] = []
    white_elo: int | None  = None
    black_elo: int | None  = None
    in_headers             = False

    with open(INPUT_FILE, "r", encoding="utf-8", errors="replace") as fin, \
         open(OUTPUT_FILE, "w", encoding="utf-8", newline="\n") as fout:

        for line in fin:
            bytes_read += len(line.encode("utf-8", errors="replace"))
            stripped = line.strip()

            # Detect start of a new game (first header tag after blank / moves)
            if stripped.startswith("[Event "):
                # If we already have a buffered game, decide whether to write it
                if game_lines:
                    total_games += 1
                    if (white_elo is not None and white_elo >= MIN_ELO and
                            black_elo is not None and black_elo >= MIN_ELO):
                        fout.writelines(game_lines)
                        kept_games += 1

                    # Progress report
                    if total_games % 100_000 == 0:
                        elapsed = time.time() - start_time
                        pct = bytes_read / input_size * 100
                        speed = bytes_read / elapsed if elapsed > 0 else 0
                        eta = (input_size - bytes_read) / speed if speed > 0 else 0
                        print(
                            f"  [{pct:5.1f}%]  "
                            f"Games scanned: {total_games:>12,}  |  "
                            f"Kept: {kept_games:>10,}  |  "
                            f"Elapsed: {format_time(elapsed)}  |  "
                            f"ETA: {format_time(eta)}  |  "
                            f"Speed: {format_size(speed)}/s"
                        )

                # Reset for new game
                game_lines = []
                white_elo  = None
                black_elo  = None
                in_headers = True

            # Parse Elo from header tags
            if in_headers and stripped.startswith("["):
                m = ELO_RE.match(stripped)
                if m:
                    elo_val = int(m.group(1))
                    if "WhiteElo" in stripped:
                        white_elo = elo_val
                    else:
                        black_elo = elo_val
            elif in_headers and stripped == "":
                in_headers = False  # blank line after headers → moves section

            game_lines.append(line)

        # Handle the very last game in the file
        if game_lines:
            total_games += 1
            if (white_elo is not None and white_elo >= MIN_ELO and
                    black_elo is not None and black_elo >= MIN_ELO):
                fout.writelines(game_lines)
                kept_games += 1

    elapsed = time.time() - start_time
    out_size = os.path.getsize(OUTPUT_FILE)

    print()
    print(f"╔══════════════════════════════════════════════════════════════╗")
    print(f"║  DONE                                                      ║")
    print(f"╠══════════════════════════════════════════════════════════════╣")
    print(f"║  Total games scanned : {total_games:>12,}                       ║")
    print(f"║  Games kept (≥{MIN_ELO})   : {kept_games:>12,}                       ║")
    print(f"║  Filter ratio        : {kept_games/total_games*100 if total_games else 0:>11.2f}%                       ║")
    print(f"║  Output file size    : {format_size(out_size):>12}                       ║")
    print(f"║  Elapsed time        : {format_time(elapsed):>12}                       ║")
    print(f"╚══════════════════════════════════════════════════════════════╝")


if __name__ == "__main__":
    main()
