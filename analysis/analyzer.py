"""
=============================================================================
 ChessWala — Game Analyzer
=============================================================================
 Analyze chess games move-by-move, classifying each move like Chess.com:
   ‼ Brilliant — Hard-to-find best move
   ! Great     — Top 2 move, significant advantage
   ★ Best      — Engine's #1 choice
   ✓ Good      — Within 30 centipawns of best
   ?! Inaccuracy — 30-100 centipawns lost
   ?  Mistake   — 100-300 centipawns lost
   ?? Blunder   — 300+ centipawns lost
 
 Also provides:
   - Position evaluation after each move
   - Best alternative moves
   - Accuracy score (like Chess.com's accuracy %)
   - Opening identification
=============================================================================
"""
import os
import sys
import chess
import chess.pgn
import numpy as np
import torch
import io
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.network import AlphaZeroNetwork, load_model
from model.encoding import encode_board_for_current_player, move_to_policy_index
from mcts.mcts import MCTS


@dataclass
class MoveAnalysis:
    """Analysis result for a single move."""
    move_number: int
    move: chess.Move
    san: str
    classification: str          # "brilliant", "great", "best", "good", "inaccuracy", "mistake", "blunder"
    symbol: str                  # "‼", "!", "★", "✓", "?!", "?", "??"
    eval_before: float           # Position eval before the move (centipawns, from white's perspective)
    eval_after: float            # Position eval after the move
    centipawn_loss: float        # How much value was lost vs best move
    best_move: Optional[chess.Move] = None
    best_move_san: Optional[str] = None
    best_eval: Optional[float] = None
    is_white: bool = True
    prior_probability: float = 0.0  # Neural network's prior for this move


@dataclass
class GameAnalysis:
    """Complete analysis of a chess game."""
    moves: List[MoveAnalysis] = field(default_factory=list)
    white_accuracy: float = 0.0
    black_accuracy: float = 0.0
    opening_name: str = "Unknown"
    
    # Move counts by classification
    white_brilliants: int = 0
    white_greats: int = 0
    white_bests: int = 0
    white_goods: int = 0
    white_inaccuracies: int = 0
    white_mistakes: int = 0
    white_blunders: int = 0
    
    black_brilliants: int = 0
    black_greats: int = 0
    black_bests: int = 0
    black_goods: int = 0
    black_inaccuracies: int = 0
    black_mistakes: int = 0
    black_blunders: int = 0


# Classification symbols
CLASSIFICATION_SYMBOLS = {
    "brilliant": "‼",
    "great": "!",
    "best": "★",
    "good": "✓",
    "inaccuracy": "?!",
    "mistake": "?",
    "blunder": "??",
    "book": "📖",
}

CLASSIFICATION_COLORS = {
    "brilliant": "#1BACA6",    # Teal
    "great": "#5B8BB4",        # Blue
    "best": "#96BC4B",         # Green
    "good": "#A3C75C",         # Light green
    "inaccuracy": "#F7C631",   # Yellow
    "mistake": "#E58F2A",      # Orange
    "blunder": "#CA3431",      # Red
    "book": "#A87C5A",         # Brown
}


class GameAnalyzer:
    """
    Analyzes chess games using the trained AlphaZero model + MCTS.
    """
    
    def __init__(self, model=None, model_path: str = None, simulations: int = None):
        """
        Initialize the analyzer.
        
        Args:
            model: Pre-loaded AlphaZeroNetwork (optional)
            model_path: Path to model checkpoint (used if model is None)
            simulations: MCTS simulations per position (default: config.ANALYSIS_DEPTH)
        """
        self.device = config.DEVICE
        self.simulations = simulations or config.ANALYSIS_DEPTH
        
        if model is not None:
            self.model = model
        elif model_path is not None:
            self.model = load_model(model_path, self.device)
        elif os.path.exists(config.BEST_MODEL_PATH):
            self.model = load_model(config.BEST_MODEL_PATH, self.device)
        else:
            raise ValueError("No model provided and no best model found at checkpoint path")
        
        self.model.eval()
        
        self.mcts = MCTS(
            self.model,
            num_simulations=self.simulations,
            add_noise=False,
            device=self.device
        )
    
    def evaluate_position(self, board: chess.Board) -> Tuple[float, chess.Move, float]:
        """
        Evaluate a position using MCTS.
        
        Returns:
            (eval_score, best_move, best_move_prior)
            eval_score is in centipawns from white's perspective
        """
        if board.is_game_over():
            result = board.result()
            if result == "1-0":
                return 10000.0, None, 0.0
            elif result == "0-1":
                return -10000.0, None, 0.0
            return 0.0, None, 0.0
        
        root = self.mcts.search(board)
        
        # Get value from white's perspective
        value = root.q_value
        if board.turn == chess.BLACK:
            value = -value
        
        # Convert to centipawns (rough conversion: value * 500)
        eval_cp = value * 500.0
        
        # Get best move (most visited)
        best_child = None
        best_visits = -1
        for move, child in root.children.items():
            if child.visit_count > best_visits:
                best_visits = child.visit_count
                best_child = child
        
        best_move = best_child.move if best_child else None
        best_prior = best_child.prior if best_child else 0.0
        
        return eval_cp, best_move, best_prior
    
    def classify_move(
        self,
        centipawn_loss: float,
        is_best_move: bool,
        prior_probability: float,
        is_top2: bool,
        advantage_gain: float
    ) -> Tuple[str, str]:
        """
        Classify a move based on centipawn loss and other factors.
        
        Returns:
            (classification, symbol)
        """
        if is_best_move:
            # Check if it's brilliant (best move but hard to find)
            if prior_probability < 0.05 and advantage_gain > 50:
                return "brilliant", CLASSIFICATION_SYMBOLS["brilliant"]
            # Check if it's a great move
            if is_top2 and advantage_gain > 30:
                return "great", CLASSIFICATION_SYMBOLS["great"]
            return "best", CLASSIFICATION_SYMBOLS["best"]
        
        # Not the best move — classify by centipawn loss
        cp_loss = abs(centipawn_loss)
        
        if cp_loss < 10:
            return "best", CLASSIFICATION_SYMBOLS["best"]
        elif cp_loss < 30:
            return "good", CLASSIFICATION_SYMBOLS["good"]
        elif cp_loss < 100:
            return "inaccuracy", CLASSIFICATION_SYMBOLS["inaccuracy"]
        elif cp_loss < 300:
            return "mistake", CLASSIFICATION_SYMBOLS["mistake"]
        else:
            return "blunder", CLASSIFICATION_SYMBOLS["blunder"]
    
    def analyze_game(
        self,
        board_or_pgn,
        progress_callback=None
    ) -> GameAnalysis:
        """
        Analyze an entire game move by move.
        
        Args:
            board_or_pgn: Either a chess.Board with move stack, a PGN string,
                         or a chess.pgn.Game object
            progress_callback: Optional function called with (current_move, total_moves)
            
        Returns:
            GameAnalysis with all move classifications
        """
        # Parse input
        if isinstance(board_or_pgn, str):
            game = chess.pgn.read_game(io.StringIO(board_or_pgn))
            if game is None:
                raise ValueError("Could not parse PGN string")
            moves = list(game.mainline_moves())
            board = game.board()
        elif isinstance(board_or_pgn, chess.pgn.Game):
            moves = list(board_or_pgn.mainline_moves())
            board = board_or_pgn.board()
        elif isinstance(board_or_pgn, chess.Board):
            moves = list(board_or_pgn.move_stack)
            board = chess.Board()
        else:
            raise ValueError("Input must be a Board, PGN string, or pgn.Game")
        
        analysis = GameAnalysis()
        total_moves = len(moves)
        
        white_accuracy_scores = []
        black_accuracy_scores = []
        
        # Evaluate initial position
        prev_eval, _, _ = self.evaluate_position(board)
        
        for move_idx, move in enumerate(moves):
            is_white = board.turn == chess.WHITE
            move_number = board.fullmove_number
            san = board.san(move)
            
            if progress_callback:
                progress_callback(move_idx + 1, total_moves)
            
            # Find the best move in this position
            best_eval, best_move, best_prior = self.evaluate_position(board)
            
            # Get the prior probability for the actual move played
            encoded = encode_board_for_current_player(board)
            tensor = torch.from_numpy(encoded).unsqueeze(0).to(self.device)
            with torch.no_grad():
                policy_logits, _ = self.model(tensor)
                policy_probs = torch.softmax(policy_logits, dim=-1).squeeze(0)
            
            played_idx = move_to_policy_index(move, board)
            played_prior = policy_probs[played_idx].item() if 0 <= played_idx < 4672 else 0.0
            
            # Play the move and evaluate the resulting position
            board.push(move)
            after_eval, _, _ = self.evaluate_position(board)
            
            # Calculate centipawn loss from the perspective of the player
            if is_white:
                cp_loss = best_eval - after_eval
            else:
                cp_loss = (-best_eval) - (-after_eval)
                cp_loss = -cp_loss  # Simplify: loss is positive when move is worse
            
            # Determine if this was the best move
            is_best = (best_move == move)
            
            # Check if it's a top-2 move (would need to look at MCTS children)
            is_top2 = is_best  # Simplified
            
            # Advantage gain (for brilliant/great detection)
            if is_white:
                advantage_gain = after_eval - prev_eval
            else:
                advantage_gain = -(after_eval - prev_eval)
            
            # Classify
            classification, symbol = self.classify_move(
                cp_loss, is_best, played_prior, is_top2, advantage_gain
            )
            
            # Create move analysis
            move_analysis = MoveAnalysis(
                move_number=move_number,
                move=move,
                san=san,
                classification=classification,
                symbol=symbol,
                eval_before=prev_eval,
                eval_after=after_eval,
                centipawn_loss=max(0, cp_loss),
                best_move=best_move,
                best_move_san=board.san(best_move) if best_move and not board.is_game_over() else None,
                best_eval=best_eval,
                is_white=is_white,
                prior_probability=played_prior
            )
            
            # For best_move_san, we need to go back one step
            if best_move and best_move != move:
                temp_board = board.copy()
                temp_board.pop()
                try:
                    move_analysis.best_move_san = temp_board.san(best_move)
                except:
                    move_analysis.best_move_san = str(best_move)
            
            analysis.moves.append(move_analysis)
            
            # Track accuracy
            accuracy_score = max(0, min(100, 100 - abs(cp_loss) * 0.5))
            if is_white:
                white_accuracy_scores.append(accuracy_score)
                # Count classifications
                if classification == "brilliant": analysis.white_brilliants += 1
                elif classification == "great": analysis.white_greats += 1
                elif classification == "best": analysis.white_bests += 1
                elif classification == "good": analysis.white_goods += 1
                elif classification == "inaccuracy": analysis.white_inaccuracies += 1
                elif classification == "mistake": analysis.white_mistakes += 1
                elif classification == "blunder": analysis.white_blunders += 1
            else:
                black_accuracy_scores.append(accuracy_score)
                if classification == "brilliant": analysis.black_brilliants += 1
                elif classification == "great": analysis.black_greats += 1
                elif classification == "best": analysis.black_bests += 1
                elif classification == "good": analysis.black_goods += 1
                elif classification == "inaccuracy": analysis.black_inaccuracies += 1
                elif classification == "mistake": analysis.black_mistakes += 1
                elif classification == "blunder": analysis.black_blunders += 1
            
            prev_eval = after_eval
        
        # Calculate overall accuracy
        if white_accuracy_scores:
            analysis.white_accuracy = sum(white_accuracy_scores) / len(white_accuracy_scores)
        if black_accuracy_scores:
            analysis.black_accuracy = sum(black_accuracy_scores) / len(black_accuracy_scores)
        
        return analysis
    
    def format_analysis(self, analysis: GameAnalysis) -> str:
        """Format analysis results as a readable string."""
        lines = []
        lines.append("=" * 60)
        lines.append("  Game Analysis")
        lines.append("=" * 60)
        lines.append(f"  White accuracy: {analysis.white_accuracy:.1f}%")
        lines.append(f"  Black accuracy: {analysis.black_accuracy:.1f}%")
        lines.append("")
        
        # Summary table
        lines.append(f"  {'Category':<15} {'White':>6} {'Black':>6}")
        lines.append(f"  {'─'*30}")
        lines.append(f"  {'‼ Brilliant':<15} {analysis.white_brilliants:>6} {analysis.black_brilliants:>6}")
        lines.append(f"  {'! Great':<15} {analysis.white_greats:>6} {analysis.black_greats:>6}")
        lines.append(f"  {'★ Best':<15} {analysis.white_bests:>6} {analysis.black_bests:>6}")
        lines.append(f"  {'✓ Good':<15} {analysis.white_goods:>6} {analysis.black_goods:>6}")
        lines.append(f"  {'?! Inaccuracy':<15} {analysis.white_inaccuracies:>6} {analysis.black_inaccuracies:>6}")
        lines.append(f"  {'? Mistake':<15} {analysis.white_mistakes:>6} {analysis.black_mistakes:>6}")
        lines.append(f"  {'?? Blunder':<15} {analysis.white_blunders:>6} {analysis.black_blunders:>6}")
        lines.append("")
        
        # Move-by-move
        lines.append(f"  {'Move':<8} {'Played':<10} {'Class':<12} {'CPL':>6} {'Best':>10} {'Eval':>8}")
        lines.append(f"  {'─'*58}")
        
        for m in analysis.moves:
            color = "w" if m.is_white else "b"
            move_str = f"{m.move_number}{'. ' if m.is_white else '...'}"
            best_str = m.best_move_san or ""
            eval_str = f"{m.eval_after/100:+.2f}"
            cpl_str = f"{m.centipawn_loss:.0f}"
            
            lines.append(
                f"  {move_str:<8} {m.san:<10} {m.symbol + ' ' + m.classification:<12} "
                f"{cpl_str:>6} {best_str:>10} {eval_str:>8}"
            )
        
        return "\n".join(lines)


if __name__ == "__main__":
    # Test with a sample game
    print("Game Analyzer initialized")
    print("Use analyze_game() with a PGN string or chess.Board to analyze a game")
