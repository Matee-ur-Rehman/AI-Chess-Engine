"""
ChessWala — Step 4: Play & Analyze
Launch the chess GUI to play against your trained AI or analyze games.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gui.app import run_gui

if __name__ == "__main__":
    print()
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║       ChessWala — Play & Analyze             ║")
    print("  ╚══════════════════════════════════════════════╝")
    print()
    run_gui()
