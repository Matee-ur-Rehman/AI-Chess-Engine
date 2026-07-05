"""
=============================================================================
 ChessWala — Monte Carlo Tree Search (MCTS)
=============================================================================
 Implements MCTS with PUCT exploration (AlphaZero style).
 
 Key features:
   - Neural network guided search (policy prior + value evaluation)
   - Dirichlet noise at root for exploration during self-play
   - Temperature-based move selection
   - Batch inference support for GPU efficiency
   - Virtual loss for parallel search (future)
=============================================================================
"""
import math
import numpy as np
import chess
import torch
import torch.nn.functional as F

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    MCTS_C_PUCT, MCTS_DIRICHLET_ALPHA, MCTS_DIRICHLET_EPSILON,
    MCTS_SIMULATIONS, MCTS_TEMPERATURE_MOVES, DEVICE
)
from model.encoding import (
    encode_board_for_current_player, move_to_policy_index,
    get_legal_move_indices, get_legal_move_mask
)


class MCTSNode:
    """
    A node in the MCTS tree.
    
    Attributes:
        parent: Parent node (None for root)
        move: The chess.Move that led to this node
        prior: Prior probability from the policy network
        children: Dict mapping move → child MCTSNode
        visit_count: Number of times this node has been visited
        value_sum: Sum of all backpropagated values
        board: The chess.Board state at this node (only stored for leaf/root)
    """
    
    __slots__ = [
        'parent', 'move', 'prior', 'children',
        'visit_count', 'value_sum', 'is_expanded', 'board'
    ]
    
    def __init__(self, parent=None, move=None, prior: float = 0.0):
        self.parent = parent
        self.move = move
        self.prior = prior
        self.children = {}
        self.visit_count = 0
        self.value_sum = 0.0
        self.is_expanded = False
        self.board = None
    
    @property
    def q_value(self) -> float:
        """Average value (Q) of this node."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count
    
    def ucb_score(self, c_puct: float = MCTS_C_PUCT) -> float:
        """
        PUCT score = Q_scaled(s,a) + c_puct * P(s,a) * sqrt(N(s)) / (1 + N(s,a))
        
        Q is scaled from [-1, 1] to [0, 1] so exploration works correctly
        when Q values are negative (article reference: Q/2 + 0.5).
        """
        if self.parent is None:
            return 0.0
        
        # Scale Q from [-1,1] to [0,1] for proper PUCT behavior
        q_scaled = (self.q_value + 1.0) / 2.0
        exploration = c_puct * self.prior * math.sqrt(self.parent.visit_count) / (1 + self.visit_count)
        return q_scaled + exploration
    
    def select_child(self) -> 'MCTSNode':
        """Select the child with the highest UCB score."""
        return max(self.children.values(), key=lambda c: c.ucb_score())
    
    def is_leaf(self) -> bool:
        """Check if this is a leaf node (not expanded)."""
        return not self.is_expanded
    
    def is_root(self) -> bool:
        """Check if this is the root node."""
        return self.parent is None


class MCTS:
    """
    Monte Carlo Tree Search engine powered by a neural network.
    
    Args:
        model: AlphaZero neural network
        num_simulations: Number of MCTS simulations per move
        c_puct: Exploration constant
        add_noise: Whether to add Dirichlet noise at root (for training)
        device: torch device
    """
    
    def __init__(
        self,
        model,
        num_simulations: int = MCTS_SIMULATIONS,
        c_puct: float = MCTS_C_PUCT,
        add_noise: bool = True,
        device=None
    ):
        self.model = model
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.add_noise = add_noise
        self.device = device or DEVICE
    
    def search(self, board: chess.Board) -> MCTSNode:
        """
        Run MCTS from the given position and return the root node.
        
        Args:
            board: Current chess position
            
        Returns:
            Root MCTSNode with visit statistics
        """
        # Create root node
        root = MCTSNode()
        root.board = board.copy()
        
        # Expand root
        self._expand(root)
        
        # Add Dirichlet noise to root for exploration
        if self.add_noise and root.children:
            self._add_dirichlet_noise(root)
        
        # Run simulations
        for _ in range(self.num_simulations):
            node = root
            scratch_board = board.copy()
            
            # Selection: traverse tree using UCB
            while not node.is_leaf() and node.children:
                node = node.select_child()
                scratch_board.push(node.move)
            
            # Check for terminal state
            if scratch_board.is_game_over():
                result = scratch_board.result()
                if result == "1-0":
                    value = 1.0 if scratch_board.turn == chess.BLACK else -1.0
                elif result == "0-1":
                    value = 1.0 if scratch_board.turn == chess.WHITE else -1.0
                else:
                    value = 0.0
                # Value is from perspective of player at this node
                # Since game is over, negate for the player who just moved
            else:
                # Expansion
                node.board = scratch_board.copy()
                value = self._expand(node)
                # Value returned is from current player's perspective at the leaf
                # Negate it because we'll backprop to the parent (opponent)
                value = -value
            
            # Backpropagation
            self._backpropagate(node, value)
        
        return root
    
    def get_action_probabilities(
        self,
        board: chess.Board,
        temperature: float = 1.0
    ) -> tuple:
        """
        Run MCTS and return move probabilities.
        
        Args:
            board: Current chess position
            temperature: Controls exploration (1.0 = proportional to visits, 0 = greedy)
            
        Returns:
            (moves, probabilities) — lists of legal moves and their visit-count probabilities
        """
        root = self.search(board)
        
        moves = []
        visit_counts = []
        
        for move, child in root.children.items():
            moves.append(move)
            visit_counts.append(child.visit_count)
        
        if not moves:
            return [], []
        
        visit_counts = np.array(visit_counts, dtype=np.float64)
        
        if temperature == 0:
            # Greedy: pick the most visited move
            probs = np.zeros_like(visit_counts)
            probs[np.argmax(visit_counts)] = 1.0
        else:
            # Temperature-scaled
            visit_counts = visit_counts ** (1.0 / temperature)
            total = visit_counts.sum()
            if total > 0:
                probs = visit_counts / total
            else:
                probs = np.ones_like(visit_counts) / len(visit_counts)
        
        return moves, probs.tolist()
    
    def get_best_move(self, board: chess.Board) -> chess.Move:
        """Get the best move (greedy, no temperature)."""
        moves, probs = self.get_action_probabilities(board, temperature=0)
        if not moves:
            return None
        return moves[np.argmax(probs)]
    
    def get_position_value(self, board: chess.Board) -> float:
        """
        Evaluate a position using the neural network directly (no search).
        Returns value from the current player's perspective.
        """
        self.model.eval()
        encoded = encode_board_for_current_player(board)
        tensor = torch.from_numpy(encoded).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            _, value = self.model(tensor)
        
        return value.item()
    
    def _expand(self, node: MCTSNode) -> float:
        """
        Expand a leaf node using the neural network.
        Returns the value estimate for this position.
        """
        board = node.board
        
        # Check terminal
        if board.is_game_over():
            result = board.result()
            if result == "1-0":
                return 1.0 if board.turn == chess.WHITE else -1.0
            elif result == "0-1":
                return -1.0 if board.turn == chess.WHITE else 1.0
            return 0.0
        
        # Neural network inference
        self.model.eval()
        encoded = encode_board_for_current_player(board)
        tensor = torch.from_numpy(encoded).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            policy_logits, value = self.model(tensor)
        
        value = value.item()
        
        # Get legal moves and their policy indices
        legal_moves = get_legal_move_indices(board)
        
        if not legal_moves:
            node.is_expanded = True
            return value
        
        # Mask illegal moves and apply softmax
        policy = policy_logits.squeeze(0).cpu()
        mask = torch.full((4672,), float('-inf'))
        for idx in legal_moves:
            mask[idx] = 0.0
        
        masked_logits = policy + mask
        priors = F.softmax(masked_logits, dim=0).numpy()
        
        # Create child nodes
        for idx, move in legal_moves.items():
            child = MCTSNode(parent=node, move=move, prior=float(priors[idx]))
            node.children[move] = child
        
        node.is_expanded = True
        return value
    
    def _backpropagate(self, node: MCTSNode, value: float):
        """
        Backpropagate the value up the tree.
        Value alternates sign at each level (opponent's perspective).
        """
        while node is not None:
            node.visit_count += 1
            node.value_sum += value
            value = -value  # Flip for opponent
            node = node.parent
    
    def _add_dirichlet_noise(self, node: MCTSNode):
        """Add Dirichlet noise to root node priors for exploration."""
        if not node.children:
            return
        
        noise = np.random.dirichlet(
            [MCTS_DIRICHLET_ALPHA] * len(node.children)
        )
        
        for i, child in enumerate(node.children.values()):
            child.prior = (
                (1 - MCTS_DIRICHLET_EPSILON) * child.prior +
                MCTS_DIRICHLET_EPSILON * noise[i]
            )


def get_mcts_policy_target(
    root: MCTSNode,
    board: chess.Board
) -> np.ndarray:
    """
    Convert MCTS visit counts to a policy target vector (4672-dim).
    Used as the training target for the policy head.
    """
    policy = np.zeros(4672, dtype=np.float32)
    total_visits = sum(child.visit_count for child in root.children.values())
    
    if total_visits == 0:
        return policy
    
    for move, child in root.children.items():
        idx = move_to_policy_index(move, board)
        if 0 <= idx < 4672:
            policy[idx] = child.visit_count / total_visits
    
    return policy


if __name__ == "__main__":
    # Quick test with a random model
    from model.network import create_model
    
    model = create_model()
    mcts = MCTS(model, num_simulations=50, add_noise=False)
    
    board = chess.Board()
    print("Running MCTS on starting position (50 simulations)...")
    
    moves, probs = mcts.get_action_probabilities(board, temperature=1.0)
    
    print(f"\nTop 5 moves:")
    sorted_moves = sorted(zip(moves, probs), key=lambda x: -x[1])
    for move, prob in sorted_moves[:5]:
        print(f"  {board.san(move):8s}  {prob:.3f}")
    
    value = mcts.get_position_value(board)
    print(f"\nPosition value: {value:.4f}")
