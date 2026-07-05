"""
=============================================================================
 ChessWala -- Step 1: Download Training Data
=============================================================================
 Download chess game databases for training.

 Controls during download:
   [P] = Pause    (saves progress, frees your internet)
   [R] = Resume   (continues from where it paused)
   [Q] = Quit     (saves progress and exits)

 If you close this script or lose power, just run it again --
 it will automatically resume from where it left off.

 Usage:
   python 1_download_data.py
=============================================================================
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.download_data import main

if __name__ == "__main__":
    main()
