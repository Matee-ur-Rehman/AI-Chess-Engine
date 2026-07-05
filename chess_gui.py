"""
=============================================================================
 ChessWala — Standalone Chess GUI (CustomTkinter + PyTorch)
=============================================================================
 A lightweight standalone GUI for playing against or analyzing the ChessWala
 model. Uses the same PyTorch AlphaZeroNetwork and encoding as the rest of
 the project.

 For the full-featured GUI with eval bar, game analysis, and move
 classification, use 4_play_gui.py (PyQt6) instead.

 Usage:
    python chess_gui.py
=============================================================================
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import customtkinter as ctk
from customtkinter import CTk, CTkFrame, CTkButton, CTkLabel, CTkComboBox, CTkInputDialog
from PIL import Image, ImageTk
import chess
import torch
import tkinter as tk

import config
from model.network import AlphaZeroNetwork, load_model, create_model
from model.encoding import (
    encode_board_for_current_player, get_legal_move_indices
)
from mcts.mcts import MCTS

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class GameOverDialog(ctk.CTkToplevel):
    def __init__(self, parent, message, *args, **kwargs):
        super().__init__(parent, *args, **kwargs)
        self.title("Game Over")
        self.geometry("300x150")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        
        # Center the dialog
        parent_x = parent.winfo_x()
        parent_y = parent.winfo_y()
        parent_width = parent.winfo_width()
        parent_height = parent.winfo_height()
        x = parent_x + (parent_width - 300) // 2
        y = parent_y + (parent_height - 150) // 2
        self.geometry(f"+{x}+{y}")
        
        # Message
        label = CTkLabel(self, text=message, font=("Arial", 14), wraplength=280)
        label.pack(pady=20, padx=20)
        
        # OK button
        button = CTkButton(self, text="OK", command=self.destroy)
        button.pack(pady=10)


class ChessGUI:
    def __init__(self):
        self.root = CTk()
        self.root.title("ChessWala — Standalone")
        self.board = chess.Board()
        self.device = config.DEVICE
        
        # Load PyTorch model
        self._load_model()
        
        # Config
        self.square_size = 64
        self.colors = ['#769656', '#eeeed2']  # Dark mode friendly colors
        self.highlight_color = '#2E8B57'
        self.selected_square = None
        self.dragged_piece = None
        self.active_color = chess.WHITE
        self.game_over = False
        self.ai_simulations = config.GUI_AI_SIMULATIONS

        # GUI Setup
        self.create_widgets()
        self.load_images()
        self.draw_board()

        # Binding Events
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

    def _load_model(self):
        """Load the PyTorch AlphaZero model."""
        try:
            if os.path.exists(config.BEST_MODEL_PATH):
                self.model = load_model(config.BEST_MODEL_PATH, self.device)
                print(f"  Loaded model from {config.BEST_MODEL_PATH}")
            elif os.path.exists(config.SUPERVISED_CHECKPOINT):
                self.model = load_model(config.SUPERVISED_CHECKPOINT, self.device)
                print(f"  Loaded model from supervised checkpoint")
            else:
                self.model = create_model(self.device)
                print("  No checkpoint found — using untrained model")
            self.model.eval()
        except Exception as e:
            print(f"  Model load error: {e}")
            self.model = create_model(self.device)
            self.model.eval()

    def create_widgets(self):
        self.main_frame = CTkFrame(self.root)
        self.main_frame.pack(expand=True, fill='both', padx=10, pady=10)

        self.board_frame = CTkFrame(self.main_frame)
        self.board_frame.pack(side='left', padx=(10, 20), pady=10)

        # Use tkinter Canvas since CustomTkinter doesn't have its own canvas
        self.canvas = tk.Canvas(self.board_frame, bg='#2b2b2b', highlightthickness=0)
        self.canvas.pack(expand=True, fill='both')

        control_frame = CTkFrame(self.main_frame)
        control_frame.pack(side='right', fill='y', padx=10, pady=10)

        self.color_var = ctk.StringVar(value='white')
        color_menu = CTkComboBox(control_frame, variable=self.color_var,
                                 values=['white', 'black'])
        color_menu.pack(pady=5)

        self.analyze_btn = CTkButton(control_frame, text="Analyze Position",
                                     command=self.analyze_position)
        self.analyze_btn.pack(pady=5)

        self.status_var = ctk.StringVar(value="White to move")
        status_label = CTkLabel(control_frame, textvariable=self.status_var,
                                wraplength=200, fg_color="transparent")
        status_label.pack(pady=10)

        self.move_var = ctk.StringVar(value="Best Move: ")
        move_label = CTkLabel(control_frame, textvariable=self.move_var,
                              font=('Helvetica', 14, 'bold'), 
                              fg_color="transparent")
        move_label.pack(pady=5)

        self.eval_var = ctk.StringVar(value="Eval: —")
        eval_label = CTkLabel(control_frame, textvariable=self.eval_var,
                              font=('Helvetica', 12),
                              fg_color="transparent")
        eval_label.pack(pady=5)

        self.reset_btn = CTkButton(control_frame, text="New Game", 
                                  command=self.reset_game)
        self.reset_btn.pack(pady=10)

        self.canvas.config(width=self.square_size*8 + 40, height=self.square_size*8 + 40)

    def load_images(self):
        self.pieces = {}
        piece_types = ['pawn', 'rook', 'knight', 'bishop', 'queen', 'king']
        pieces_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gui", "pieces")
        for color in ['w', 'b']:
            for piece in piece_types:
                try:
                    img = Image.open(os.path.join(pieces_dir, f"{color}_{piece}.png"))
                    img = img.resize((self.square_size, self.square_size), Image.Resampling.LANCZOS)
                    self.pieces[f"{color}_{piece}"] = ImageTk.PhotoImage(img)
                except:
                    # Create placeholder images if files not found
                    img = Image.new('RGBA', (self.square_size, self.square_size), (0, 0, 0, 0))
                    self.pieces[f"{color}_{piece}"] = ImageTk.PhotoImage(img)

    def draw_board(self):
        self.canvas.delete("all")
        offset = 20

        for row in range(8):
            for col in range(8):
                x1 = col * self.square_size + offset
                y1 = row * self.square_size + offset
                color = self.colors[(row + col) % 2]
                self.canvas.create_rectangle(x1, y1, x1+self.square_size, y1+self.square_size, 
                                             fill=color, outline="")

        # Labels
        label_color = "#d0d0d0"  # Light gray for dark mode
        for col in range(8):
            x = col * self.square_size + offset + self.square_size // 2
            self.canvas.create_text(x, offset // 2, text=chr(97 + col), 
                                     font=("Helvetica", 10), fill=label_color)

        for row in range(8):
            y = row * self.square_size + offset + self.square_size // 2
            self.canvas.create_text(offset // 2, y, text=str(8 - row), 
                                     font=("Helvetica", 10), fill=label_color)

        if self.selected_square is not None:
            x = chess.square_file(self.selected_square)
            y = 7 - chess.square_rank(self.selected_square)
            self.highlight_square(x, y)

        for square in chess.SQUARES:
            piece = self.board.piece_at(square)
            if piece:
                self.draw_piece(square, piece)

        if self.dragged_piece:
            self.canvas.create_image(self.drag_x, self.drag_y,
                                     image=self.dragged_piece[1], tag="drag")

    def draw_piece(self, square, piece):
        x = chess.square_file(square)
        y = 7 - chess.square_rank(square)
        img_key = self.get_piece_key(piece)
        x_pos = x * self.square_size + 20 + self.square_size // 2
        y_pos = y * self.square_size + 20 + self.square_size // 2
        self.canvas.create_image(x_pos, y_pos, image=self.pieces[img_key])

    def highlight_square(self, x, y):
        x1 = x * self.square_size + 20
        y1 = y * self.square_size + 20
        self.canvas.create_rectangle(x1, y1, x1+self.square_size, y1+self.square_size,
                                     outline=self.highlight_color, width=3)

    def on_click(self, event):
        if self.game_over:
            return
            
        x, y = event.x - 20, event.y - 20
        if x < 0 or y < 0: return
        col = x // self.square_size
        row = y // self.square_size
        if not (0 <= col < 8 and 0 <= row < 8): return
        square = chess.square(col, 7 - row)
        piece = self.board.piece_at(square)
        if piece and piece.color == self.active_color:
            self.selected_square = square
            self.dragged_piece = (square, self.pieces[self.get_piece_key(piece)])
            self.drag_x = event.x
            self.drag_y = event.y
            self.draw_board()

    def on_drag(self, event):
        if self.dragged_piece:
            self.drag_x = event.x
            self.drag_y = event.y
            self.draw_board()

    def on_release(self, event):
        if not self.dragged_piece or self.game_over: 
            return
            
        x, y = event.x - 20, event.y - 20
        col = x // self.square_size
        row = y // self.square_size
        to_square = chess.square(col, 7 - row)
        move = chess.Move(self.selected_square, to_square)

        # Handle promotion
        piece = self.board.piece_at(self.selected_square)
        if piece and piece.piece_type == chess.PAWN:
            if chess.square_rank(self.selected_square) in [6, 1] and chess.square_rank(to_square) in [0, 7]:
                promotion_piece = self.ask_promotion()
                if promotion_piece:
                    move.promotion = promotion_piece

        if move in self.board.legal_moves:
            self.board.push(move)
            self.active_color = not self.active_color
            self.status_var.set(f"{'White' if self.board.turn == chess.WHITE else 'Black'} to move")
            self.check_game_over()
        
        self.selected_square = None
        self.dragged_piece = None
        self.draw_board()

    def ask_promotion(self):
        dialog = CTkInputDialog(text="Promote to (q, r, b, n):", title="Pawn Promotion")
        choice = dialog.get_input()
        if choice:
            return {'q': chess.QUEEN, 'r': chess.ROOK, 'b': chess.BISHOP, 'n': chess.KNIGHT}.get(choice.lower())

    def check_game_over(self):
        if self.board.is_checkmate():
            winner = "Black" if self.board.turn == chess.WHITE else "White"
            self.show_game_over_dialog(f"Checkmate! {winner} wins.")
            self.game_over = True
        elif self.board.is_stalemate():
            self.show_game_over_dialog("Stalemate! Game drawn.")
            self.game_over = True
        elif self.board.is_insufficient_material():
            self.show_game_over_dialog("Insufficient material! Game drawn.")
            self.game_over = True
        elif self.board.is_seventyfive_moves():
            self.show_game_over_dialog("75 moves rule! Game drawn.")
            self.game_over = True
        elif self.board.is_fivefold_repetition():
            self.show_game_over_dialog("Fivefold repetition! Game drawn.")
            self.game_over = True

    def show_game_over_dialog(self, message):
        GameOverDialog(self.root, message)

    def reset_game(self):
        self.board.reset()
        self.active_color = chess.WHITE
        self.selected_square = None
        self.dragged_piece = None
        self.game_over = False
        self.status_var.set("White to move")
        self.move_var.set("Best Move: ")
        self.eval_var.set("Eval: —")
        self.draw_board()

    def analyze_position(self):
        """Analyze the current position using MCTS with the PyTorch model."""
        if self.game_over:
            return
            
        self.status_var.set("Analyzing...")
        self.root.update_idletasks()

        try:
            # Use MCTS for proper move selection (like the rest of the project)
            mcts = MCTS(
                self.model,
                num_simulations=self.ai_simulations,
                add_noise=False,
                device=self.device
            )
            
            root = mcts.search(self.board)
            
            if root.children:
                # Get best move (most visited)
                best_child = max(root.children.values(), key=lambda c: c.visit_count)
                best_move = best_child.move
                san = self.board.san(best_move)
                self.move_var.set(f"Best Move: {san}")
                
                # Get eval from current player's perspective, display as White's
                value = root.q_value
                if self.board.turn == chess.BLACK:
                    value = -value
                cp = value * 5  # Rough centipawn conversion
                sign = "+" if cp >= 0 else ""
                self.eval_var.set(f"Eval: {sign}{cp:.2f}")
                
                self.status_var.set("Analysis complete")
            else:
                self.move_var.set("Best Move: None")
                self.eval_var.set("Eval: —")
                self.status_var.set("No legal moves found.")
                
        except Exception as e:
            self.move_var.set("Best Move: Error")
            self.eval_var.set("Eval: —")
            self.status_var.set(f"Analysis error: {e}")

    def get_piece_key(self, piece):
        color = 'w' if piece.color == chess.WHITE else 'b'
        piece_map = {
            'P': 'pawn',
            'R': 'rook',
            'N': 'knight',
            'B': 'bishop',
            'Q': 'queen',
            'K': 'king'
        }
        return f"{color}_{piece_map[piece.symbol().upper()]}"

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    print()
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║   ChessWala — Standalone GUI (Lightweight)  ║")
    print("  ║                                              ║")
    print(f"  ║  GPU: {str(config.DEVICE):<40s} ║")
    print("  ║                                              ║")
    print("  ║  For full GUI: python 4_play_gui.py         ║")
    print("  ╚══════════════════════════════════════════════╝")
    print()
    gui = ChessGUI()
    gui.run()
