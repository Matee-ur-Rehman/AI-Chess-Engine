import tensorflow as tf
from chess_gui import ChessGUI

if __name__ == "__main__":
    gui = ChessGUI("models/advanced_model.keras")
    gui.run()   