# ♟️ ChessWala — AI Chess Engine

ChessWala is an AlphaZero-style chess engine built entirely in Python. It combines a deep residual neural network with Monte Carlo Tree Search (MCTS) to play and analyze chess at a strong level. The engine features an interactive desktop GUI for playing against the AI, along with a move-by-move game analyzer that classifies every move — just like Chess.com.



## Purpose

The goal of ChessWala was to implement the core ideas behind DeepMind's AlphaZero algorithm in a practical, end-to-end chess engine — from data collection and neural network training to self-play reinforcement learning and a fully interactive GUI.

This project demonstrates the real-world application of:
- Deep learning for game position evaluation
- Reinforcement learning through self-play
- Tree search algorithms (MCTS) for decision making
- End-to-end AI pipeline design — from raw data to a playable product


## Features

- **AI Gameplay** — Play against a trained neural network that uses MCTS to search and evaluate positions
- **Game Analyzer** — Analyze any chess game move-by-move with accuracy scores and detailed move classifications
- **Move Classification** — Every move is rated as one of: ‼ Brilliant · ! Great · ★ Best · ✓ Good · ?! Inaccuracy · ? Mistake · ?? Blunder
- **Accuracy Scoring** — Calculates an overall accuracy percentage for both White and Black
- **Interactive GUI** — Clean desktop interface built with PyQt6, featuring a flippable board, move history, and PGN export
- **Opening Detection** — Identifies common chess openings automatically


##  How It Works

ChessWala is based on the **AlphaZero architecture** (DeepMind, 2017) and trained in two phases:

### Neural Network
A deep residual network takes a board state encoded as **18 input planes** and outputs two things simultaneously:
- **Policy** — a probability distribution over all 4,672 possible chess moves
- **Value** — a scalar evaluation of the position in the range [-1, 1]

### MCTS (Monte Carlo Tree Search)
At each position, the engine runs hundreds of simulations guided by the neural network's policy and value outputs to find the strongest move. More simulations = stronger play.

### Training Pipeline
The model was trained in two phases:
- **Phase 1 — Supervised Pretraining:** The network was first trained on up to 5 million real chess positions from Lichess PGN data, learning the basics of chess from human games
- **Phase 2 — Self-Play Reinforcement Learning:** The model then played against itself repeatedly, improving through trial and error without any human guidance — the same approach used by AlphaZero


## Project Structure

- `analysis/` — Game analyzer — move classification & accuracy scoring
- `checkpoints/` — Trained model weights (.pt files)
- `data/` — PGN data, processed datasets, self-play games
- `gui/` — GUI components (PyQt6)
- `mcts/` — Monte Carlo Tree Search implementation
- `model/` — Neural network architecture & board encoding
- `training/` — Supervised and self-play training scripts
- `config.py` — Central configuration (model size, MCTS params, paths)
- `chess_gui.py` — Main GUI implementation
- `4_play_gui.py` — Entry point — launches the chess GUI
- `requirements.txt` — Python dependencies


## Trained Model

The trained model weights are included in the `checkpoints/` folder:

| File | Description |
|---|---|
| `best_model.pt` | Best performing model checkpoint overall |
| `selfplay_latest.pt` | Latest self-play reinforcement learning checkpoint |
| `supervised_latest.pt` | Supervised pretraining checkpoint |

The model was trained on an **RTX 5070 Ti (16GB VRAM)** with:
- Up to **5 million positions** for supervised pretraining
- Multiple **self-play reinforcement learning** iterations for further improvement


## Author

**Matee ur Rehman**
BS Computer Science — COMSATS University Islamabad, Wah Campus

-  Email: mateeurrehman512@gmail.com
-  LinkedIn: [linkedin.com/in/matee-ur-rehman-5a8a66357]
---

## Acknowledgements

- [AlphaZero paper](https://arxiv.org/abs/1712.01815) — DeepMind (Silver et al., 2017) — core architecture reference
- [python-chess](https://python-chess.readthedocs.io/) — Chess move generation and board logic
- [Lichess](https://lichess.org/api) — Open-source PGN data used for supervised pretraining
- [PyQt6](https://www.riverbankcomputing.com/software/pyqt/) — Desktop GUI framework

