"""
ChessWala -- Chess GUI
Clean dark interface with two tabs: Play vs AI | Analyze Games
"""
import sys, os, chess, chess.pgn, io, datetime
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QPushButton, QComboBox, QTextEdit, QFileDialog,
    QFrame, QProgressBar, QTabWidget, QMessageBox, QDialog,
    QDialogButtonBox, QSizePolicy,
)
from PyQt6.QtCore import Qt, QRect, QPoint, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QPainter, QColor, QFont, QPixmap, QPen, QBrush

import config
from model.network import load_model, create_model
from mcts.mcts import MCTS

# ── Classification colours (for analysis) ────────────────────────────────────
CLASSIFICATION_COLORS = {
    "brilliant": "#1BACA6", "great": "#5B8BB4", "best": "#96BC4B",
    "good": "#96BC4B", "inaccuracy": "#F7C631", "mistake": "#E58F2A", "blunder": "#CA3431",
}
CLASSIFICATION_SYMBOLS = {
    "brilliant": "!!", "great": "!", "best": "*",
    "good": "ok", "inaccuracy": "?!", "mistake": "?", "blunder": "??",
}

# ── Dark palette ─────────────────────────────────────────────────────────────
BG_DARK      = "#0d0d0d"
BG_PANEL     = "#141414"
BG_CARD      = "#1a1a1a"
BG_INPUT     = "#111111"
BORDER       = "#2a2a2a"
BORDER_HOVER = "#3a3a3a"
TEXT_PRIMARY  = "#e0e0e0"
TEXT_DIM      = "#707070"
TEXT_ACCENT   = "#b0b0b0"
ACCENT_GREEN  = "#4ade80"

# ── Board colours (wooden theme) ─────────────────────────────────────────────
BOARD_LIGHT  = QColor("#E8D0A8")   # light wood
BOARD_DARK   = QColor("#B58863")   # dark wood
HIGHLIGHT_LAST = QColor(205, 210, 106, 100)  # subtle yellow for last move
HIGHLIGHT_SEL  = QColor(130, 170, 100, 130)  # green tint for selected square
COORD_LIGHT  = QColor("#A07850")   # coords drawn on light squares
COORD_DARK   = QColor("#E0C8A0")   # coords drawn on dark squares


# ═════════════════════════════════════════════════════════════════════════════
#  AI Worker
# ═════════════════════════════════════════════════════════════════════════════

class AIWorker(QThread):
    move_ready = pyqtSignal(object)

    def __init__(self, model, board, simulations, device):
        super().__init__()
        self.model = model
        self.board = board.copy()
        self.sims = simulations
        self.device = device

    def run(self):
        try:
            mcts = MCTS(self.model, num_simulations=self.sims,
                        add_noise=False, device=self.device)
            root = mcts.search(self.board)
            best = max(root.children.values(), key=lambda c: c.visit_count)
            self.move_ready.emit(best.move)
        except Exception as e:
            print(f"AI error: {e}")
            self.move_ready.emit(None)


# ═════════════════════════════════════════════════════════════════════════════
#  Analysis Worker
# ═════════════════════════════════════════════════════════════════════════════

class AnalysisWorker(QThread):
    progress = pyqtSignal(int, int)
    move_analyzed = pyqtSignal(int, str, str, str, float, float)
    finished = pyqtSignal(float, float)

    def __init__(self, model, moves, device, simulations=400):
        super().__init__()
        self.model = model
        self.moves = moves
        self.device = device
        self.sims = simulations
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        mcts = MCTS(self.model, num_simulations=self.sims,
                     add_noise=False, device=self.device)
        board = chess.Board()
        w_scores, b_scores = [], []

        # We need torch for prior probability extraction
        import torch
        from model.encoding import encode_board_for_current_player, move_to_policy_index

        prev_eval = 0.0  # track previous eval for advantage gain

        for i, move in enumerate(self.moves):
            if self._cancelled:
                break

            self.progress.emit(i + 1, len(self.moves))
            is_white = board.turn == chess.WHITE
            san = board.san(move)

            # ── Evaluate position BEFORE the move ────────────────────────
            root = mcts.search(board)
            best_child = (max(root.children.values(), key=lambda c: c.visit_count)
                          if root.children else None)
            best_eval = root.q_value
            if board.turn == chess.BLACK:
                best_eval = -best_eval
            best_cp = best_eval * 500

            # Check if this move IS the best move (most visited)
            is_best_move = (best_child is not None and best_child.move == move)

            # Get neural network prior probability for the played move
            # (low prior = hard to find = potentially brilliant)
            played_prior = 0.0
            try:
                encoded = encode_board_for_current_player(board)
                tensor = torch.from_numpy(encoded).unsqueeze(0).float().to(self.device)
                with torch.no_grad():
                    policy_logits, _ = self.model(tensor)
                    probs = torch.softmax(policy_logits, dim=-1).squeeze(0)
                played_idx = move_to_policy_index(move, board)
                if 0 <= played_idx < 4672:
                    played_prior = probs[played_idx].item()
            except Exception:
                played_prior = 0.5  # fallback — won't trigger brilliant

            # ── Evaluate position AFTER the move ─────────────────────────
            board.push(move)
            root2 = mcts.search(board)
            after_eval = root2.q_value if root2 else 0
            if board.turn == chess.BLACK:
                after_eval = -after_eval
            after_cp = after_eval * 500

            # ── Calculate centipawn loss ──────────────────────────────────
            cp_loss = (abs(best_cp - after_cp) if is_white
                       else abs((-best_cp) - (-after_cp)))
            cp_loss = max(0, cp_loss)

            # ── Advantage gain (for brilliant/great detection) ───────────
            # How much did this move improve the position vs previous?
            if is_white:
                advantage_gain = after_cp - prev_eval
            else:
                advantage_gain = -(after_cp - prev_eval)

            # ── Classify the move ────────────────────────────────────────
            if is_best_move and cp_loss < 10:
                # It's the engine's top choice
                if played_prior < 0.05 and advantage_gain > 50:
                    # Hard to find (low prior) + big advantage swing = brilliant
                    cls = "brilliant"
                elif advantage_gain > 30:
                    # Significant advantage gain = great
                    cls = "great"
                else:
                    cls = "best"
            elif cp_loss < 10:
                cls = "best"
            elif cp_loss < 30:
                cls = "good"
            elif cp_loss < 100:
                cls = "inaccuracy"
            elif cp_loss < 300:
                cls = "mistake"
            else:
                cls = "blunder"

            prev_eval = after_cp

            self.move_analyzed.emit(
                i, san, cls, CLASSIFICATION_SYMBOLS[cls], cp_loss, after_cp)
            score = max(0, min(100, 100 - cp_loss * 0.5))
            (w_scores if is_white else b_scores).append(score)

        wa = sum(w_scores) / max(1, len(w_scores)) if w_scores else 0
        ba = sum(b_scores) / max(1, len(b_scores)) if b_scores else 0
        self.finished.emit(wa, ba)


# ═════════════════════════════════════════════════════════════════════════════
#  Board Widget
# ═════════════════════════════════════════════════════════════════════════════

class BoardWidget(QWidget):
    move_made = pyqtSignal(object)

    def __init__(self, sq_size=72, parent=None):
        super().__init__(parent)
        self.sq = sq_size
        self.board = chess.Board()
        self.flipped = False
        self.selected = None
        self.legal_targets = []
        self.last_move = None
        self.dragging = False
        self.drag_piece = None
        self.drag_pos = QPoint(0, 0)
        self.drag_from = None
        self.interactive = True
        self.player_color = chess.WHITE

        self.margin = 22  # margin for coordinate labels
        total = self.sq * 8 + self.margin
        self.setFixedSize(total, total)
        self.setMouseTracking(True)
        self._load_pieces()

    def _load_pieces(self):
        """Load PNG piece images from gui/pieces/."""
        self.piece_pixmaps = {}
        pieces_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pieces")
        names = {
            'P': 'pawn', 'N': 'knight', 'B': 'bishop',
            'R': 'rook', 'Q': 'queen', 'K': 'king',
        }
        for cpfx, is_white in [('w', True), ('b', False)]:
            for sym, name in names.items():
                path = os.path.join(pieces_dir, f"{cpfx}_{name}.png")
                if os.path.exists(path):
                    pm = QPixmap(path).scaled(
                        self.sq, self.sq,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    key = sym if is_white else sym.lower()
                    self.piece_pixmaps[key] = pm

    # ── coordinate helpers ───────────────────────────────────────────────

    def _visual_col(self, file):
        """File (0-7) -> visual column, accounting for flip."""
        return (7 - file) if self.flipped else file

    def _visual_row(self, rank):
        """Rank (0-7) -> visual row, accounting for flip."""
        return rank if self.flipped else (7 - rank)

    def _sq_to_px(self, file, rank):
        """Chess file,rank -> pixel x,y of top-left of square."""
        col = self._visual_col(file)
        row = self._visual_row(rank)
        return col * self.sq + self.margin, row * self.sq

    def _px_to_sq(self, px, py):
        """Pixel x,y -> chess square, or None."""
        col = int((px - self.margin) // self.sq)
        row = int(py // self.sq)
        if not (0 <= col < 8 and 0 <= row < 8):
            return None
        if self.flipped:
            file = 7 - col
            rank = row
        else:
            file = col
            rank = 7 - row
        return chess.square(file, rank)

    # ── paint ────────────────────────────────────────────────────────────

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        m = self.margin

        # draw squares
        for rank in range(8):
            for file in range(8):
                x, y = self._sq_to_px(file, rank)
                is_light = (file + rank) % 2 == 0
                p.fillRect(x, y, self.sq, self.sq,
                           BOARD_LIGHT if is_light else BOARD_DARK)

                sq = chess.square(file, rank)
                if (self.last_move and
                        sq in (self.last_move.from_square, self.last_move.to_square)):
                    p.fillRect(x, y, self.sq, self.sq, HIGHLIGHT_LAST)
                if self.selected == sq:
                    p.fillRect(x, y, self.sq, self.sq, HIGHLIGHT_SEL)

        # legal-move indicators
        for sq in self.legal_targets:
            f = chess.square_file(sq)
            r = chess.square_rank(sq)
            x, y = self._sq_to_px(f, r)
            cx, cy = x + self.sq // 2, y + self.sq // 2
            p.setBrush(QColor(0, 0, 0, 55))
            p.setPen(Qt.PenStyle.NoPen)
            if self.board.piece_at(sq):
                p.drawEllipse(QPoint(cx, cy), self.sq // 2 - 3, self.sq // 2 - 3)
            else:
                p.drawEllipse(QPoint(cx, cy), 9, 9)

        # pieces (skip the piece being dragged)
        for sq in chess.SQUARES:
            piece = self.board.piece_at(sq)
            if piece and not (self.dragging and sq == self.drag_from):
                sym = piece.symbol()
                f = chess.square_file(sq)
                r = chess.square_rank(sq)
                x, y = self._sq_to_px(f, r)
                if sym in self.piece_pixmaps:
                    p.drawPixmap(x, y, self.piece_pixmaps[sym])

        # ── coordinate labels ────────────────────────────────────────────
        coord_font = QFont("Segoe UI", 9, QFont.Weight.Bold)
        p.setFont(coord_font)

        for i in range(8):
            # File labels (a-h) along the bottom row
            file_idx = (7 - i) if self.flipped else i
            file_label = chr(97 + file_idx)
            bx = i * self.sq + m
            by = 7 * self.sq  # bottom row
            is_light_sq = (file_idx + (0 if self.flipped else 0)) % 2 != 0
            # the square at bottom-right: rank=0(white)/rank=7(flipped)
            bottom_rank = 0 if not self.flipped else 7
            actual_light = (file_idx + bottom_rank) % 2 == 0
            p.setPen(COORD_LIGHT if actual_light else COORD_DARK)
            p.drawText(QRect(bx, by, self.sq, self.sq),
                       Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight,
                       f"{file_label} ")

            # Rank labels (1-8) along the left column
            rank_idx = i if self.flipped else (7 - i)
            rank_label = str(rank_idx + 1)
            rx = m   # left column
            ry = i * self.sq
            left_file = 0 if not self.flipped else 7
            actual_light_r = (left_file + rank_idx) % 2 == 0
            p.setPen(COORD_LIGHT if actual_light_r else COORD_DARK)
            p.drawText(QRect(rx, ry, self.sq, self.sq),
                       Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                       f" {rank_label}")

        # rank labels on left margin (outside the board)
        p.setFont(QFont("Segoe UI", 8))
        p.setPen(QColor(TEXT_DIM))
        for i in range(8):
            rank_idx = i if self.flipped else (7 - i)
            rank_label = str(rank_idx + 1)
            y_center = i * self.sq + self.sq // 2
            p.drawText(QRect(0, y_center - 8, m - 2, 16),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       rank_label)

        # file labels below the board
        for i in range(8):
            file_idx = (7 - i) if self.flipped else i
            file_label = chr(97 + file_idx)
            x_center = i * self.sq + m + self.sq // 2
            p.drawText(QRect(x_center - 8, 8 * self.sq + 2, 16, m - 2),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                       file_label)

        # dragged piece on top of everything
        if self.dragging and self.drag_piece:
            sym = self.drag_piece.symbol()
            if sym in self.piece_pixmaps:
                p.drawPixmap(self.drag_pos.x() - self.sq // 2,
                             self.drag_pos.y() - self.sq // 2,
                             self.piece_pixmaps[sym])
        p.end()

    # ── mouse interaction ────────────────────────────────────────────────

    def mousePressEvent(self, e):
        if not self.interactive or e.button() != Qt.MouseButton.LeftButton:
            return
        sq = self._px_to_sq(e.position().x(), e.position().y())
        if sq is None:
            return
        piece = self.board.piece_at(sq)

        # If we already selected a piece, try to make the move
        if self.selected is not None:
            move = chess.Move(self.selected, sq)
            promo = chess.Move(self.selected, sq, promotion=chess.QUEEN)
            if promo in self.board.legal_moves:
                move = promo
            if move in self.board.legal_moves:
                self._do_move(move)
                return
            # Clicked elsewhere -- deselect
            self.selected = None
            self.legal_targets = []
            self.update()

        # Select a piece of the current player
        if piece and piece.color == self.board.turn and piece.color == self.player_color:
            self.selected = sq
            self.legal_targets = [
                m.to_square for m in self.board.legal_moves if m.from_square == sq
            ]
            self.dragging = True
            self.drag_piece = piece
            self.drag_from = sq
            self.drag_pos = e.position().toPoint()
            self.update()

    def mouseMoveEvent(self, e):
        if self.dragging:
            self.drag_pos = e.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, e):
        if not self.dragging:
            return
        sq = self._px_to_sq(e.position().x(), e.position().y())
        self.dragging = False
        self.drag_piece = None
        if sq is not None and self.drag_from is not None:
            move = chess.Move(self.drag_from, sq)
            promo = chess.Move(self.drag_from, sq, promotion=chess.QUEEN)
            if promo in self.board.legal_moves:
                move = promo
            if move in self.board.legal_moves:
                self._do_move(move)
                return
        self.selected = None
        self.legal_targets = []
        self.update()

    def _do_move(self, move):
        self.board.push(move)
        self.last_move = move
        self.selected = None
        self.legal_targets = []
        self.update()
        self.move_made.emit(move)

    def reset(self):
        self.board.reset()
        self.last_move = None
        self.selected = None
        self.legal_targets = []
        self.interactive = True
        self.update()


# ═════════════════════════════════════════════════════════════════════════════
#  Game Over Dialog
# ═════════════════════════════════════════════════════════════════════════════

class GameOverDialog(QDialog):
    def __init__(self, parent, title_text, message_text):
        super().__init__(parent)
        self.setWindowTitle("Game Over")
        self.setFixedSize(360, 180)
        self.setStyleSheet(f"""
            QDialog {{ background: {BG_CARD}; border: 1px solid {BORDER}; }}
            QLabel {{ color: {TEXT_PRIMARY}; }}
            QPushButton {{
                background: {TEXT_PRIMARY}; color: {BG_DARK}; border: none;
                border-radius: 6px; padding: 8px 24px; font-weight: 600;
            }}
            QPushButton:hover {{ background: {TEXT_ACCENT}; }}
        """)

        lay = QVBoxLayout(self)
        lay.setSpacing(12)
        lay.setContentsMargins(24, 24, 24, 24)

        t = QLabel(title_text)
        t.setFont(QFont("Segoe UI", 16, QFont.Weight.Bold))
        t.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(t)

        m = QLabel(message_text)
        m.setFont(QFont("Segoe UI", 12))
        m.setAlignment(Qt.AlignmentFlag.AlignCenter)
        m.setStyleSheet(f"color: {TEXT_ACCENT};")
        lay.addWidget(m)

        lay.addSpacing(8)
        btn = QPushButton("OK")
        btn.clicked.connect(self.accept)
        lay.addWidget(btn, alignment=Qt.AlignmentFlag.AlignCenter)


# ═════════════════════════════════════════════════════════════════════════════
#  Separator helper
# ═════════════════════════════════════════════════════════════════════════════

def h_line():
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setStyleSheet(f"color: {BORDER};")
    line.setFixedHeight(1)
    return line


# ═════════════════════════════════════════════════════════════════════════════
#  Main Application
# ═════════════════════════════════════════════════════════════════════════════

class ChessApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ChessWala")
        self.setMinimumSize(1100, 750)
        self.setStyleSheet(self._global_style())

        self.device = config.DEVICE
        self.model = None
        self.ai_worker = None
        self.analysis_worker = None

        # game state
        self.move_list = []
        self.last_game_moves = []
        self.game_over = False

        self._load_model()
        self._build_ui()

    def _load_model(self):
        try:
            if os.path.exists(config.BEST_MODEL_PATH):
                self.model = load_model(config.BEST_MODEL_PATH, self.device)
            else:
                self.model = create_model(self.device)
            self.model.eval()
        except Exception:
            self.model = create_model(self.device)
            self.model.eval()

    # ── Build UI ─────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        root_lay = QHBoxLayout(root)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        # ── LEFT: board ──────────────────────────────────────────────────
        board_panel = QWidget()
        board_panel.setObjectName("boardPanel")
        board_lay = QVBoxLayout(board_panel)
        board_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        board_lay.setContentsMargins(32, 24, 16, 24)

        self.board_widget = BoardWidget(sq_size=72)
        self.board_widget.move_made.connect(self._on_player_move)
        board_lay.addWidget(self.board_widget,
                            alignment=Qt.AlignmentFlag.AlignCenter)

        # flip button under board
        flip_row = QHBoxLayout()
        self.btn_flip = QPushButton("Flip Board")
        self.btn_flip.setObjectName("smallBtn")
        self.btn_flip.clicked.connect(self._flip_board)
        flip_row.addStretch()
        flip_row.addWidget(self.btn_flip)
        flip_row.addStretch()
        board_lay.addLayout(flip_row)

        root_lay.addWidget(board_panel, stretch=3)

        # ── RIGHT: tabs ──────────────────────────────────────────────────
        right_panel = QWidget()
        right_panel.setObjectName("rightPanel")
        right_lay = QVBoxLayout(right_panel)
        right_lay.setContentsMargins(0, 16, 16, 16)
        right_lay.setSpacing(0)

        title = QLabel("ChessWala")
        title.setObjectName("appTitle")
        right_lay.addWidget(title)
        right_lay.addSpacing(12)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("mainTabs")
        self._build_play_tab()
        self._build_analysis_tab()
        right_lay.addWidget(self.tabs)

        root_lay.addWidget(right_panel, stretch=2)

    # ── Play Tab ─────────────────────────────────────────────────────────

    def _build_play_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        # colour picker + new game
        row = QHBoxLayout()
        row.addWidget(QLabel("Play as"))
        self.color_cb = QComboBox()
        self.color_cb.addItems(["White", "Black"])
        row.addWidget(self.color_cb)
        row.addStretch()
        self.btn_new = QPushButton("New Game")
        self.btn_new.setObjectName("accentBtn")
        self.btn_new.clicked.connect(self._new_game)
        row.addWidget(self.btn_new)
        lay.addLayout(row)

        lay.addWidget(h_line())

        # status
        self.status_lbl = QLabel("Press New Game to start")
        self.status_lbl.setObjectName("statusLabel")
        lay.addWidget(self.status_lbl)

        # move list
        lbl = QLabel("Moves")
        lbl.setObjectName("sectionLabel")
        lay.addWidget(lbl)

        self.move_text = QTextEdit()
        self.move_text.setReadOnly(True)
        self.move_text.setObjectName("moveList")
        lay.addWidget(self.move_text, stretch=1)

        lay.addWidget(h_line())

        # export (disabled until game over)
        self.btn_export = QPushButton("Export PGN")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export_pgn)
        lay.addWidget(self.btn_export)

        self.tabs.addTab(tab, "Play")

    # ── Analysis Tab ─────────────────────────────────────────────────────

    def _build_analysis_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        info = QLabel("Analyze the game you just played, or import a PGN file.")
        info.setObjectName("dimLabel")
        info.setWordWrap(True)
        lay.addWidget(info)

        row = QHBoxLayout()
        self.btn_analyze_last = QPushButton("Analyze Last Game")
        self.btn_analyze_last.setObjectName("accentBtn")
        self.btn_analyze_last.clicked.connect(self._analyze_last_game)

        self.btn_import = QPushButton("Import PGN")
        self.btn_import.clicked.connect(self._import_and_analyze)

        row.addWidget(self.btn_analyze_last)
        row.addWidget(self.btn_import)
        lay.addLayout(row)

        # progress + cancel row
        prog_row = QHBoxLayout()
        self.analysis_progress = QProgressBar()
        self.analysis_progress.setVisible(False)
        prog_row.addWidget(self.analysis_progress, stretch=1)

        self.btn_cancel_analysis = QPushButton("Cancel")
        self.btn_cancel_analysis.setVisible(False)
        self.btn_cancel_analysis.setObjectName("smallBtn")
        self.btn_cancel_analysis.clicked.connect(self._cancel_analysis)
        prog_row.addWidget(self.btn_cancel_analysis)
        lay.addLayout(prog_row)

        lay.addWidget(h_line())

        self.analysis_text = QTextEdit()
        self.analysis_text.setReadOnly(True)
        self.analysis_text.setObjectName("analysisOutput")
        self.analysis_text.setPlaceholderText("Analysis results will appear here...")
        lay.addWidget(self.analysis_text, stretch=1)

        self.tabs.addTab(tab, "Analyze")

    # ═════════════════════════════════════════════════════════════════════
    #  Play logic
    # ═════════════════════════════════════════════════════════════════════

    def _new_game(self):
        self.board_widget.reset()
        self.move_list.clear()
        self.move_text.clear()
        self.game_over = False
        self.btn_export.setEnabled(False)

        play_black = self.color_cb.currentIndex() == 1
        self.board_widget.player_color = (
            chess.BLACK if play_black else chess.WHITE
        )
        self.board_widget.flipped = play_black
        self.board_widget.interactive = True
        self.board_widget.update()
        self.status_lbl.setText("White to move")

        # If playing as black, let AI go first
        if play_black:
            QTimer.singleShot(200, self._ai_move)

    def _on_player_move(self, move):
        self.move_list.append(move)
        self._refresh_move_list()
        self._refresh_status()
        if self.board_widget.board.is_game_over():
            self._on_game_over()
            return
        QTimer.singleShot(100, self._ai_move)

    def _ai_move(self):
        if self.board_widget.board.is_game_over():
            return
        self.board_widget.interactive = False
        self.status_lbl.setText("AI is thinking...")
        self.ai_worker = AIWorker(
            self.model, self.board_widget.board,
            config.GUI_AI_SIMULATIONS, self.device,
        )
        self.ai_worker.move_ready.connect(self._on_ai_move)
        self.ai_worker.start()

    def _on_ai_move(self, move):
        self.board_widget.interactive = True
        if move and move in self.board_widget.board.legal_moves:
            self.board_widget.board.push(move)
            self.board_widget.last_move = move
            self.board_widget.selected = None
            self.board_widget.legal_targets = []
            self.board_widget.update()
            self.move_list.append(move)
            self._refresh_move_list()
        self._refresh_status()
        if self.board_widget.board.is_game_over():
            self._on_game_over()

    def _on_game_over(self):
        self.game_over = True
        self.board_widget.interactive = False
        self.last_game_moves = list(self.move_list)
        self.btn_export.setEnabled(True)

        b = self.board_widget.board
        result = b.result()
        if b.is_checkmate():
            winner = "Black" if b.turn == chess.WHITE else "White"
            title = f"{winner} wins!"
            msg = f"Checkmate  --  {result}"
        elif b.is_stalemate():
            title = "Draw"
            msg = "Stalemate"
        elif b.is_insufficient_material():
            title = "Draw"
            msg = "Insufficient material"
        else:
            title = "Game Over"
            msg = result

        self.status_lbl.setText(f"{title}  ({result})")

        # Pop-up dialog
        dlg = GameOverDialog(self, title, msg)
        dlg.exec()

    def _refresh_status(self):
        b = self.board_widget.board
        if b.is_game_over():
            return
        t = "White" if b.turn == chess.WHITE else "Black"
        extra = "  (Check)" if b.is_check() else ""
        self.status_lbl.setText(f"{t} to move{extra}")

    def _refresh_move_list(self):
        b = chess.Board()
        text = ""
        for i, move in enumerate(self.move_list):
            if i % 2 == 0:
                text += f"{i // 2 + 1}. "
            text += b.san(move) + "  "
            b.push(move)
            if i % 2 == 1:
                text += "\n"
        self.move_text.setPlainText(text)
        sb = self.move_text.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _flip_board(self):
        self.board_widget.flipped = not self.board_widget.flipped
        self.board_widget.update()

    # ═════════════════════════════════════════════════════════════════════
    #  Export PGN
    # ═════════════════════════════════════════════════════════════════════

    def _export_pgn(self):
        moves = self.last_game_moves if self.last_game_moves else self.move_list
        if not moves:
            QMessageBox.information(self, "Export", "No completed game to export.")
            return

        game = chess.pgn.Game()
        game.headers["Event"] = "ChessWala Game"
        game.headers["Site"] = "Local"
        game.headers["Date"] = datetime.date.today().strftime("%Y.%m.%d")
        is_human_white = self.board_widget.player_color == chess.WHITE
        game.headers["White"] = "Human" if is_human_white else "ChessWala AI"
        game.headers["Black"] = "ChessWala AI" if is_human_white else "Human"

        b = chess.Board()
        node = game
        for m in moves:
            node = node.add_variation(m)
            b.push(m)
        game.headers["Result"] = b.result() if b.is_game_over() else "*"

        exporter = chess.pgn.StringExporter(
            headers=True, variations=False, comments=False)
        pgn_str = game.accept(exporter)

        path, _ = QFileDialog.getSaveFileName(
            self, "Export PGN", "game.pgn", "PGN Files (*.pgn)")
        if not path:
            return
        with open(path, 'w') as f:
            f.write(pgn_str)
        self.status_lbl.setText(f"Exported to {os.path.basename(path)}")

    # ═════════════════════════════════════════════════════════════════════
    #  Analysis logic
    # ═════════════════════════════════════════════════════════════════════

    def _analyze_last_game(self):
        moves = self.last_game_moves if self.last_game_moves else self.move_list
        if not moves:
            QMessageBox.information(
                self, "Analyze",
                "No game to analyze.\nPlay or import a game first.")
            return
        self._run_analysis(list(moves))

    def _import_and_analyze(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Import PGN", "", "PGN Files (*.pgn)")
        if not path:
            return
        try:
            with open(path) as f:
                game = chess.pgn.read_game(f)
            if game is None:
                QMessageBox.warning(self, "Error", "Could not parse PGN file.")
                return
            moves = list(game.mainline_moves())
            if not moves:
                QMessageBox.warning(self, "Error", "PGN has no moves.")
                return

            # Load game onto the board so user can see it
            self.board_widget.board = chess.Board()
            for m in moves:
                self.board_widget.board.push(m)
            self.board_widget.last_move = moves[-1]
            self.board_widget.update()
            self.move_list = list(moves)
            self.last_game_moves = list(moves)
            self._refresh_move_list()

            # Switch to play tab briefly so user sees board, then analyze
            self.tabs.setCurrentIndex(0)
            QTimer.singleShot(400, lambda: self._run_analysis(list(moves)))
        except Exception as e:
            QMessageBox.warning(self, "Error", f"Import failed:\n{e}")

    def _run_analysis(self, moves):
        self.analysis_text.clear()
        self.analysis_progress.setVisible(True)
        self.analysis_progress.setValue(0)
        self.btn_cancel_analysis.setVisible(True)
        self.btn_analyze_last.setEnabled(False)
        self.btn_import.setEnabled(False)
        self.tabs.setCurrentIndex(1)

        self.analysis_worker = AnalysisWorker(
            self.model, moves, self.device,
            simulations=min(config.GUI_AI_SIMULATIONS, 400),
        )
        self.analysis_worker.progress.connect(
            lambda c, t: self.analysis_progress.setValue(int(c / t * 100)))
        self.analysis_worker.move_analyzed.connect(self._on_move_analyzed)
        self.analysis_worker.finished.connect(self._on_analysis_done)
        self.analysis_worker.start()

    def _cancel_analysis(self):
        if self.analysis_worker and self.analysis_worker.isRunning():
            self.analysis_worker.cancel()
            self.analysis_text.append(
                f'\n<span style="color:{TEXT_DIM}; font-style:italic">'
                f'Analysis cancelled.</span>')
            self.btn_cancel_analysis.setVisible(False)
            self.analysis_progress.setVisible(False)
            self.btn_analyze_last.setEnabled(True)
            self.btn_import.setEnabled(True)

    def _on_move_analyzed(self, idx, san, cls, sym, cpl, eval_cp):
        color_hex = CLASSIFICATION_COLORS.get(cls, "#ccc")
        mn = idx // 2 + 1
        prefix = f"{mn}." if idx % 2 == 0 else f"{mn}..."
        self.analysis_text.append(
            f'<span style="color:{color_hex}; font-weight:bold">{sym}</span>  '
            f'{prefix} <b>{san}</b>  '
            f'<span style="color:{TEXT_DIM}">{cls}  (CPL {cpl:.0f})</span>')

    def _on_analysis_done(self, wa, ba):
        self.analysis_progress.setVisible(False)
        self.btn_cancel_analysis.setVisible(False)
        self.btn_analyze_last.setEnabled(True)
        self.btn_import.setEnabled(True)

        self.analysis_text.append("")
        self.analysis_text.append(
            f'<span style="color:{ACCENT_GREEN}; font-size:14px">'
            f'White accuracy: <b>{wa:.1f}%</b></span>')
        self.analysis_text.append(
            f'<span style="color:{TEXT_PRIMARY}; font-size:14px">'
            f'Black accuracy: <b>{ba:.1f}%</b></span>')

    # ═════════════════════════════════════════════════════════════════════
    #  Stylesheet
    # ═════════════════════════════════════════════════════════════════════

    def _global_style(self):
        return f"""
        QMainWindow {{ background: {BG_DARK}; }}
        QWidget {{ color: {TEXT_PRIMARY}; font-family: 'Segoe UI', sans-serif; font-size: 13px; }}
        #boardPanel {{ background: {BG_DARK}; }}
        #rightPanel {{ background: {BG_PANEL}; border-left: 1px solid {BORDER}; }}

        #appTitle {{
            font-size: 20px; font-weight: 700; color: {TEXT_PRIMARY};
            padding: 0 16px; letter-spacing: 1px;
        }}

        /* tabs */
        #mainTabs::pane {{ background: {BG_PANEL}; border: none; }}
        #mainTabs > QTabBar::tab {{
            background: {BG_DARK}; color: {TEXT_DIM};
            padding: 10px 28px; border: none;
            border-bottom: 2px solid transparent;
            font-weight: 600; font-size: 13px;
        }}
        #mainTabs > QTabBar::tab:selected {{
            color: {TEXT_PRIMARY}; border-bottom: 2px solid {TEXT_PRIMARY};
            background: {BG_PANEL};
        }}
        #mainTabs > QTabBar::tab:hover {{ color: {TEXT_ACCENT}; }}

        /* labels */
        #statusLabel {{ color: {TEXT_ACCENT}; font-size: 14px; font-weight: 600; padding: 4px 0; }}
        #sectionLabel {{
            color: {TEXT_DIM}; font-size: 11px; font-weight: 700;
            text-transform: uppercase; letter-spacing: 1.5px; padding-top: 4px;
        }}
        #dimLabel {{ color: {TEXT_DIM}; font-size: 12px; }}

        /* buttons */
        QPushButton {{
            background: {BG_CARD}; border: 1px solid {BORDER}; border-radius: 6px;
            padding: 9px 20px; color: {TEXT_PRIMARY}; font-weight: 600; font-size: 13px;
        }}
        QPushButton:hover {{ background: {BORDER}; border-color: {BORDER_HOVER}; }}
        QPushButton:pressed {{ background: {BG_DARK}; }}
        QPushButton:disabled {{ color: {TEXT_DIM}; border-color: {BG_CARD}; }}

        #accentBtn {{ background: {TEXT_PRIMARY}; color: {BG_DARK}; border: none; }}
        #accentBtn:hover {{ background: {TEXT_ACCENT}; }}
        #accentBtn:pressed {{ background: #888; }}
        #accentBtn:disabled {{ background: {BORDER}; color: {TEXT_DIM}; }}
        #smallBtn {{ padding: 6px 16px; font-size: 12px; border-radius: 4px; }}

        /* combo */
        QComboBox {{
            background: {BG_CARD}; border: 1px solid {BORDER}; border-radius: 6px;
            padding: 7px 14px; color: {TEXT_PRIMARY}; min-width: 80px;
        }}
        QComboBox:hover {{ border-color: {BORDER_HOVER}; }}
        QComboBox::drop-down {{ border: none; width: 20px; }}
        QComboBox QAbstractItemView {{
            background: {BG_CARD}; border: 1px solid {BORDER};
            color: {TEXT_PRIMARY}; selection-background-color: {BORDER};
        }}

        /* text areas */
        QTextEdit, #moveList, #analysisOutput {{
            background: {BG_INPUT}; border: 1px solid {BORDER}; border-radius: 6px;
            padding: 10px; font-size: 13px; color: {TEXT_ACCENT};
            font-family: 'Consolas', 'Cascadia Code', monospace;
        }}

        /* progress */
        QProgressBar {{
            background: {BG_DARK}; border: none; border-radius: 3px;
            height: 6px; text-align: center; color: transparent;
        }}
        QProgressBar::chunk {{ background: {TEXT_PRIMARY}; border-radius: 3px; }}

        /* scrollbar */
        QScrollBar:vertical {{ background: transparent; width: 8px; }}
        QScrollBar::handle:vertical {{
            background: {BORDER}; border-radius: 4px; min-height: 30px;
        }}
        QScrollBar::handle:vertical:hover {{ background: {BORDER_HOVER}; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        QScrollBar:horizontal {{ height: 0; }}
        """


# ═════════════════════════════════════════════════════════════════════════════
#  Entry point
# ═════════════════════════════════════════════════════════════════════════════

def run_gui():
    app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    window = ChessApp()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    run_gui()
