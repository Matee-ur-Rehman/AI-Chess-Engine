"""
=============================================================================
 ChessWala — Board Encoding
=============================================================================
 Converts python-chess Board objects to tensor representations and back.
 
 Encoding: 18 planes of 8×8
   Planes 0-5:   White pieces (P, N, B, R, Q, K)
   Planes 6-11:  Black pieces (p, n, b, r, q, k)
   Plane 12:     White kingside castling right
   Plane 13:     White queenside castling right
   Plane 14:     Black kingside castling right
   Plane 15:     Black queenside castling right
   Plane 16:     Turn (1.0 = white to move)
   Plane 17:     En passant square

 Policy encoding: 73 × 8 × 8 = 4,672 possible moves
   56 queen-style moves (8 directions × 7 distances)
   8 knight moves
   9 underpromotion moves (3 piece types × 3 directions)
=============================================================================
"""
import chess
import numpy as np
import torch


# ─── Piece mapping ──────────────────────────────────────────────────────────
PIECE_TO_PLANE = {
    (chess.PAWN, chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4,
    (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10,
    (chess.KING, chess.BLACK): 11,
}

# ─── Move encoding lookup tables ────────────────────────────────────────────
# Queen-style moves: 8 directions × 7 distances = 56 planes
QUEEN_DIRECTIONS = [
    (0, 1), (1, 1), (1, 0), (1, -1),
    (0, -1), (-1, -1), (-1, 0), (-1, 1)
]

# Knight moves: 8 possible L-shapes
KNIGHT_MOVES = [
    (2, 1), (2, -1), (-2, 1), (-2, -1),
    (1, 2), (1, -2), (-1, 2), (-1, -2)
]

# Under-promotions (Queen promotion is encoded as queen-style move)
UNDERPROMO_PIECES = [chess.KNIGHT, chess.BISHOP, chess.ROOK]
UNDERPROMO_DIRECTIONS = [-1, 0, 1]  # Left capture, straight, right capture


def encode_board(board: chess.Board) -> np.ndarray:
    """
    Encode a chess board position as an 18×8×8 numpy array.
    The board is always encoded from White's perspective.
    """
    planes = np.zeros((18, 8, 8), dtype=np.float32)
    
    # Piece planes (0-11)
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is not None:
            plane_idx = PIECE_TO_PLANE[(piece.piece_type, piece.color)]
            rank = chess.square_rank(square)
            file = chess.square_file(square)
            planes[plane_idx, rank, file] = 1.0
    
    # Castling rights (12-15)
    if board.has_kingside_castling_rights(chess.WHITE):
        planes[12, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        planes[13, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        planes[14, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        planes[15, :, :] = 1.0
    
    # Turn (16)
    if board.turn == chess.WHITE:
        planes[16, :, :] = 1.0
    
    # En passant (17)
    if board.ep_square is not None:
        rank = chess.square_rank(board.ep_square)
        file = chess.square_file(board.ep_square)
        planes[17, rank, file] = 1.0
    
    return planes


def encode_board_for_current_player(board: chess.Board) -> np.ndarray:
    """
    Encode board from the current player's perspective.
    If it's Black's turn, the board is flipped vertically and piece colors swapped.
    This way the network always sees the position from 'its own' perspective.
    """
    if board.turn == chess.WHITE:
        return encode_board(board)
    
    # For Black's turn: flip the board
    planes = np.zeros((18, 8, 8), dtype=np.float32)
    
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is not None:
            # Swap colors for plane index
            swapped_color = not piece.color
            plane_idx = PIECE_TO_PLANE[(piece.piece_type, swapped_color)]
            # Flip rank
            rank = 7 - chess.square_rank(square)
            file = chess.square_file(square)
            planes[plane_idx, rank, file] = 1.0
    
    # Swap castling rights
    if board.has_kingside_castling_rights(chess.BLACK):
        planes[12, :, :] = 1.0  # "Our" kingside
    if board.has_queenside_castling_rights(chess.BLACK):
        planes[13, :, :] = 1.0  # "Our" queenside
    if board.has_kingside_castling_rights(chess.WHITE):
        planes[14, :, :] = 1.0  # "Opponent" kingside
    if board.has_queenside_castling_rights(chess.WHITE):
        planes[15, :, :] = 1.0  # "Opponent" queenside
    
    # Always "our turn" = 1.0
    planes[16, :, :] = 1.0
    
    # En passant (flipped)
    if board.ep_square is not None:
        rank = 7 - chess.square_rank(board.ep_square)
        file = chess.square_file(board.ep_square)
        planes[17, rank, file] = 1.0
    
    return planes


def move_to_policy_index(move: chess.Move, board: chess.Board) -> int:
    """
    Convert a chess.Move to a policy index (0-4671).
    
    The policy is encoded as a 73×8×8 tensor, flattened to 4,672.
    Index = plane_index * 64 + from_rank * 8 + from_file
    
    For Black's turn, coordinates are flipped.
    """
    from_sq = move.from_square
    to_sq = move.to_square
    
    from_rank = chess.square_rank(from_sq)
    from_file = chess.square_file(from_sq)
    to_rank = chess.square_rank(to_sq)
    to_file = chess.square_file(to_sq)
    
    # If Black's turn, flip coordinates
    if board.turn == chess.BLACK:
        from_rank = 7 - from_rank
        to_rank = 7 - to_rank
    
    delta_rank = to_rank - from_rank
    delta_file = to_file - from_file
    
    plane = -1
    
    # Check for underpromotion
    if move.promotion is not None and move.promotion != chess.QUEEN:
        # Underpromotion planes: 64-72
        promo_idx = UNDERPROMO_PIECES.index(move.promotion)
        dir_idx = UNDERPROMO_DIRECTIONS.index(delta_file)
        plane = 64 + promo_idx * 3 + dir_idx
    
    # Check for knight move
    elif (delta_rank, delta_file) in KNIGHT_MOVES:
        plane = 56 + KNIGHT_MOVES.index((delta_rank, delta_file))
    
    # Queen-style move (including queen promotion)
    else:
        # Normalize direction
        if delta_rank != 0:
            dr = delta_rank // abs(delta_rank)
        else:
            dr = 0
        if delta_file != 0:
            df = delta_file // abs(delta_file)
        else:
            df = 0
        
        direction = (dr, df)
        if direction in QUEEN_DIRECTIONS:
            dir_idx = QUEEN_DIRECTIONS.index(direction)
            distance = max(abs(delta_rank), abs(delta_file)) - 1  # 0-indexed
            plane = dir_idx * 7 + distance
    
    if plane == -1:
        # Fallback — shouldn't happen for legal moves
        return 0
    
    return plane * 64 + from_rank * 8 + from_file


def policy_index_to_move(index: int, board: chess.Board) -> chess.Move:
    """
    Convert a policy index back to a chess.Move.
    Returns None if the decoded move is invalid.
    """
    plane = index // 64
    square_idx = index % 64
    from_rank = square_idx // 8
    from_file = square_idx % 8
    
    # If Black's turn, flip coordinates
    if board.turn == chess.BLACK:
        from_rank = 7 - from_rank
    
    from_sq = chess.square(from_file, from_rank)
    
    promotion = None
    
    if plane < 56:
        # Queen-style move
        dir_idx = plane // 7
        distance = (plane % 7) + 1  # 1-7
        dr, df = QUEEN_DIRECTIONS[dir_idx]
        delta_rank = dr * distance
        delta_file = df * distance
    elif plane < 64:
        # Knight move
        knight_idx = plane - 56
        delta_rank, delta_file = KNIGHT_MOVES[knight_idx]
    else:
        # Underpromotion
        promo_plane = plane - 64
        promo_idx = promo_plane // 3
        dir_idx = promo_plane % 3
        promotion = UNDERPROMO_PIECES[promo_idx]
        delta_file = UNDERPROMO_DIRECTIONS[dir_idx]
        delta_rank = 1  # Pawns always move forward
    
    to_rank = from_rank + delta_rank
    to_file = from_file + delta_file
    
    if board.turn == chess.BLACK:
        # We computed in flipped space, flip back
        from_rank_actual = 7 - from_rank
        to_rank = 7 - (from_rank + delta_rank) if board.turn == chess.BLACK else to_rank
        # Recompute
        from_rank = 7 - (square_idx // 8)  # Original unflipped
        to_rank = from_rank + (-(delta_rank) if board.turn == chess.BLACK else delta_rank)
        # Actually let's redo this properly
        from_rank = 7 - (square_idx // 8)
        from_sq = chess.square(from_file, from_rank)
        # Delta was computed in flipped space, so negate rank delta for black
        to_rank = from_rank - delta_rank
        to_file_actual = from_file + delta_file
        if 0 <= to_rank <= 7 and 0 <= to_file_actual <= 7:
            to_sq = chess.square(to_file_actual, to_rank)
        else:
            return None
    else:
        if 0 <= to_rank <= 7 and 0 <= to_file <= 7:
            to_sq = chess.square(to_file, to_rank)
        else:
            return None
    
    # Check for pawn promotion to queen (not encoded as underpromo)
    piece = board.piece_at(from_sq)
    if piece is not None and piece.piece_type == chess.PAWN:
        if (board.turn == chess.WHITE and chess.square_rank(to_sq) == 7) or \
           (board.turn == chess.BLACK and chess.square_rank(to_sq) == 0):
            if promotion is None:
                promotion = chess.QUEEN
    
    move = chess.Move(from_sq, to_sq, promotion=promotion)
    return move


def get_legal_move_mask(board: chess.Board) -> np.ndarray:
    """
    Create a binary mask over the 4,672-dim policy vector
    where 1.0 = legal move, 0.0 = illegal.
    """
    mask = np.zeros(4672, dtype=np.float32)
    for move in board.legal_moves:
        idx = move_to_policy_index(move, board)
        if 0 <= idx < 4672:
            mask[idx] = 1.0
    return mask


def get_legal_move_indices(board: chess.Board) -> dict:
    """
    Returns a dict mapping policy indices to chess.Move objects
    for all legal moves in the position.
    """
    mapping = {}
    for move in board.legal_moves:
        idx = move_to_policy_index(move, board)
        if 0 <= idx < 4672:
            mapping[idx] = move
    return mapping


def board_to_tensor(board: chess.Board) -> torch.Tensor:
    """Convenience: encode board and convert to PyTorch tensor."""
    return torch.from_numpy(encode_board_for_current_player(board))
