"""
=============================================================================
 ChessWala — Self-Play Training (Phase 2)
=============================================================================
 Generate training data through self-play using MCTS, then train the network.
 
 Pipeline:
   1. Play games using current best model + MCTS
   2. Store (state, policy_target, value_target) in replay buffer
   3. Train the network on random samples from the buffer
   4. Evaluate new model vs current best
   5. If new model wins >55%, promote it to best
   6. Repeat
 
 Features:
   - Multi-process self-play (14 CPU workers)
   - GPU-accelerated MCTS inference
   - Atomic checkpointing every 100 steps
   - Full resume after power loss
   - TensorBoard monitoring
=============================================================================
"""
import os
import sys
import gc
import time
import chess
import chess.pgn
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import multiprocessing as mp
import copy
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from model.network import AlphaZeroNetwork, create_model, load_model
from model.encoding import encode_board_for_current_player, move_to_policy_index
from mcts.mcts import MCTS, get_mcts_policy_target
from training.replay_buffer import ReplayBuffer


# ─── Self-Play Game Generation ──────────────────────────────────────────────

def play_single_game(model_path: str, game_id: int = 0) -> list:
    """
    Play a single self-play game using MCTS.
    This runs in a separate process.
    
    Returns list of (state, policy_target, value_target) tuples.
    """
    # Prevent thread thrashing: each worker gets exactly 1 thread
    torch.set_num_threads(1)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        model = AlphaZeroNetwork()
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        model.eval()
        model = model.to(device)
    except Exception as e:
        print(f"  Worker {game_id}: Error loading model: {e}")
        return []
    
    mcts = MCTS(
        model,
        num_simulations=config.MCTS_SIMULATIONS,
        add_noise=True,
        device=device
    )
    
    board = chess.Board()
    game_history = []  # (state, policy_target, turn)
    move_count = 0
    
    while not board.is_game_over() and move_count < 512:
        # Temperature: exploration early, greedy later
        if move_count < config.MCTS_TEMPERATURE_MOVES:
            temperature = 1.0
        else:
            temperature = 0.1
        
        # Run MCTS
        root = mcts.search(board)
        
        # Get policy target from visit counts
        policy_target = get_mcts_policy_target(root, board)
        
        # Encode current state
        state = encode_board_for_current_player(board)
        
        # Store
        game_history.append((state, policy_target, board.turn))
        
        # Select and play move
        moves, probs = mcts.get_action_probabilities(board, temperature=temperature)
        if not moves:
            break
        
        move_idx = np.random.choice(len(moves), p=probs)
        board.push(moves[move_idx])
        move_count += 1
    
    # Determine game result
    result = board.result()
    if result == "1-0":
        white_value = 1.0
    elif result == "0-1":
        white_value = -1.0
    else:
        white_value = 0.0
    
    # ── Save game as PGN ──────────────────────────────────────────────
    try:
        pgn_dir = os.path.join(config.DATA_DIR, "selfplay_games")
        os.makedirs(pgn_dir, exist_ok=True)
        
        # Build PGN game object from the board's move stack
        pgn_game = chess.pgn.Game()
        pgn_game.headers["Event"] = "ChessWala Self-Play"
        pgn_game.headers["White"] = "AlphaZero Net"
        pgn_game.headers["Black"] = "AlphaZero Net"
        pgn_game.headers["Result"] = result
        
        # Replay all moves into the PGN node tree
        node = pgn_game
        for move in board.move_stack:
            node = node.add_variation(move)
        
        # Write to file with unique name
        timestamp = int(time.time())
        pgn_filename = f"game_{game_id}_{timestamp}.pgn"
        pgn_path = os.path.join(pgn_dir, pgn_filename)
        with open(pgn_path, "w") as pgn_file:
            print(pgn_game, file=pgn_file, end="\n\n")
    except Exception as e:
        print(f"  [warn] Worker {game_id}: Failed to save PGN: {e}")
    
    # Convert to training examples with correct value assignment
    examples = []
    for state, policy, turn in game_history:
        value = white_value if turn == chess.WHITE else -white_value
        examples.append((state, policy, value))
    
    return examples


class SelfPlayManager:
    """
    Manages the self-play RL training loop.
    """
    
    def __init__(self):
        self.device = config.DEVICE
        self.model = create_model(self.device)
        
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=config.SELFPLAY_LR,
            momentum=0.9,
            weight_decay=config.SELFPLAY_WEIGHT_DECAY
        )
        
        self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
            self.optimizer,
            milestones=config.SELFPLAY_LR_STEPS,
            gamma=config.SELFPLAY_LR_GAMMA
        )
        
        self.scaler = GradScaler("cuda") if config.USE_AMP and self.device.type == "cuda" else None
        self.writer = SummaryWriter(os.path.join(config.TENSORBOARD_LOG, "selfplay"))
        
        self.replay_buffer = ReplayBuffer()
        
        self.iteration = 0
        self.global_step = 0
        self.total_games = 0
        self.best_elo = 0
        
        # Paths
        self.temp_model_path = os.path.join(config.CHECKPOINT_DIR, "selfplay_current.pt")
        self.replay_path = os.path.join(config.CHECKPOINT_DIR, "replay_buffer.npz")
        self.meta_path = os.path.join(config.CHECKPOINT_DIR, "selfplay_meta.json")
    
    def _cleanup_resources(self):
        """Free GPU memory and force garbage collection."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()
    
    def save_checkpoint(self):
        """Save all training state atomically."""
        # Save model + optimizer
        tmp_path = config.SELFPLAY_CHECKPOINT + ".tmp"
        state = {
            'iteration': self.iteration,
            'global_step': self.global_step,
            'total_games': self.total_games,
            'best_elo': self.best_elo,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
        }
        if self.scaler is not None:
            state['scaler_state_dict'] = self.scaler.state_dict()
        
        torch.save(state, tmp_path)
        if os.path.exists(config.SELFPLAY_CHECKPOINT):
            os.remove(config.SELFPLAY_CHECKPOINT)
        os.rename(tmp_path, config.SELFPLAY_CHECKPOINT)
        
        # Save replay buffer
        self.replay_buffer.save(self.replay_path)
        
        # Save metadata
        meta = {
            'iteration': self.iteration,
            'global_step': self.global_step,
            'total_games': self.total_games,
            'buffer_size': len(self.replay_buffer),
            'best_elo': self.best_elo,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }
        meta_tmp = self.meta_path + ".tmp"
        with open(meta_tmp, 'w') as f:
            json.dump(meta, f, indent=2)
        if os.path.exists(self.meta_path):
            os.remove(self.meta_path)
        os.rename(meta_tmp, self.meta_path)
    
    def load_checkpoint(self) -> bool:
        """Load training state. Returns True if loaded."""
        if not os.path.exists(config.SELFPLAY_CHECKPOINT):
            # Try loading supervised pretrained model
            if os.path.exists(config.BEST_MODEL_PATH):
                print("Loading pretrained supervised model...")
                checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=self.device, weights_only=False)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print("  Pretrained model loaded successfully")
                return False
            return False
        
        print("Resuming self-play training from checkpoint...")
        checkpoint = torch.load(config.SELFPLAY_CHECKPOINT, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.iteration = checkpoint['iteration']
        self.global_step = checkpoint['global_step']
        self.total_games = checkpoint['total_games']
        self.best_elo = checkpoint.get('best_elo', 0)
        
        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        # Load replay buffer
        self.replay_buffer.load(self.replay_path)
        
        print(f"  Iteration: {self.iteration}")
        print(f"  Global step: {self.global_step}")
        print(f"  Total games: {self.total_games}")
        print(f"  Buffer size: {len(self.replay_buffer)}")
        return True
    
    def generate_self_play_data(self):
        """
        Generate self-play games in parallel using multiple CPU workers.
        """
        print(f"\n{'─'*60}")
        print(f"  Generating {config.SELFPLAY_GAMES_PER_ITERATION} self-play games...")
        print(f"  Using {config.NUM_SELF_PLAY_WORKERS} parallel workers")
        print(f"  MCTS simulations per move: {config.MCTS_SIMULATIONS}")
        
        # Save current model for workers to load
        torch.save({
            'model_state_dict': self.model.state_dict()
        }, self.temp_model_path)
        
        # Generate games in parallel
        game_ids = list(range(config.SELFPLAY_GAMES_PER_ITERATION))
        
        start_time = time.time()
        
        with mp.Pool(config.NUM_SELF_PLAY_WORKERS) as pool:
            from functools import partial
            worker_fn = partial(play_single_game, self.temp_model_path)
            
            results = list(tqdm(
                pool.imap(worker_fn, game_ids),
                total=len(game_ids),
                desc="  Self-play"
            ))
        
        elapsed = time.time() - start_time
        
        # Add to replay buffer
        total_positions = 0
        total_games_completed = 0
        
        for game_examples in results:
            if game_examples:
                for state, policy, value in game_examples:
                    self.replay_buffer.add(state, policy, value)
                total_positions += len(game_examples)
                total_games_completed += 1
        
        self.total_games += total_games_completed
        
        print(f"  Completed: {total_games_completed} games, {total_positions} positions")
        print(f"  Time: {elapsed:.1f}s ({elapsed/max(1,total_games_completed):.1f}s/game)")
        print(f"  Buffer size: {len(self.replay_buffer)}")
        
        self.writer.add_scalar('selfplay/games_per_iteration', total_games_completed, self.iteration)
        self.writer.add_scalar('selfplay/positions_per_iteration', total_positions, self.iteration)
        self.writer.add_scalar('selfplay/buffer_size', len(self.replay_buffer), self.iteration)
    
    def train_on_buffer(self):
        """
        Train the network on random samples from the replay buffer.
        """
        if len(self.replay_buffer) < config.SELFPLAY_BATCH_SIZE:
            print("  Not enough data in buffer, skipping training")
            return
        
        print(f"\n  Training for {config.SELFPLAY_TRAINING_STEPS} steps...")
        self.model.train()
        
        total_loss = 0
        total_policy_loss = 0
        total_value_loss = 0
        
        for step in tqdm(range(config.SELFPLAY_TRAINING_STEPS), desc="  Training"):
            states, policies, values = self.replay_buffer.sample(config.SELFPLAY_BATCH_SIZE)
            
            if states is None:
                continue
            
            states_t = torch.from_numpy(states).to(self.device, non_blocking=True)
            policies_t = torch.from_numpy(policies).to(self.device, non_blocking=True)
            values_t = torch.from_numpy(values).to(self.device, non_blocking=True)
            
            self.optimizer.zero_grad(set_to_none=True)
            
            if self.scaler is not None:
                with autocast("cuda"):
                    policy_logits, value_pred = self.model(states_t)
                    # Policy loss: KL divergence (soft targets from MCTS)
                    log_probs = F.log_softmax(policy_logits, dim=1)
                    policy_loss = -(policies_t * log_probs).sum(dim=1).mean()
                    value_loss = F.mse_loss(value_pred, values_t)
                    loss = policy_loss + value_loss
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.SUPERVISED_GRADIENT_CLIP)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                policy_logits, value_pred = self.model(states_t)
                log_probs = F.log_softmax(policy_logits, dim=1)
                policy_loss = -(policies_t * log_probs).sum(dim=1).mean()
                value_loss = F.mse_loss(value_pred, values_t)
                loss = policy_loss + value_loss
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.SUPERVISED_GRADIENT_CLIP)
                self.optimizer.step()
            
            total_loss += loss.item()
            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            self.global_step += 1
            
            # Step LR scheduler per training step (so milestones actually fire)
            self.scheduler.step()
            
            if self.global_step % config.LOG_INTERVAL == 0:
                self.writer.add_scalar('train/loss', loss.item(), self.global_step)
                self.writer.add_scalar('train/policy_loss', policy_loss.item(), self.global_step)
                self.writer.add_scalar('train/value_loss', value_loss.item(), self.global_step)
                self.writer.add_scalar('train/lr',
                    self.optimizer.param_groups[0]['lr'], self.global_step)
            
            if self.global_step % config.CHECKPOINT_INTERVAL == 0:
                self.save_checkpoint()
        
        avg_loss = total_loss / config.SELFPLAY_TRAINING_STEPS
        current_lr = self.optimizer.param_groups[0]['lr']
        print(f"  Avg loss: {avg_loss:.4f}, LR: {current_lr:.6f}")
    
    def evaluate_model(self) -> float:
        """
        Evaluate the current model vs the best model.
        Returns win rate of the current model.
        """
        if not os.path.exists(config.BEST_MODEL_PATH):
            return 1.0  # No best model yet, auto-accept
        
        print(f"\n  Evaluating vs best model ({config.SELFPLAY_EVAL_GAMES} games)...")
        
        # Load best model
        best_model = AlphaZeroNetwork()
        checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=self.device, weights_only=False)
        best_model.load_state_dict(checkpoint['model_state_dict'])
        best_model = best_model.to(self.device)
        best_model.eval()
        
        current_model = copy.deepcopy(self.model)
        current_model.eval()
        
        wins = 0
        draws = 0
        losses = 0
        
        for game_idx in tqdm(range(config.SELFPLAY_EVAL_GAMES), desc="  Evaluation"):
            # Alternate colors
            if game_idx % 2 == 0:
                white_model = current_model
                black_model = best_model
                current_is_white = True
            else:
                white_model = best_model
                black_model = current_model
                current_is_white = False
            
            board = chess.Board()
            
            white_mcts = MCTS(white_model, num_simulations=100, add_noise=False, device=self.device)
            black_mcts = MCTS(black_model, num_simulations=100, add_noise=False, device=self.device)
            
            move_count = 0
            while not board.is_game_over() and move_count < 300:
                if board.turn == chess.WHITE:
                    move = white_mcts.get_best_move(board)
                else:
                    move = black_mcts.get_best_move(board)
                
                if move is None:
                    break
                board.push(move)
                move_count += 1
            
            result = board.result()
            if result == "1-0":
                if current_is_white:
                    wins += 1
                else:
                    losses += 1
            elif result == "0-1":
                if current_is_white:
                    losses += 1
                else:
                    wins += 1
            else:
                draws += 1
        
        win_rate = (wins + 0.5 * draws) / config.SELFPLAY_EVAL_GAMES
        print(f"  Results: W{wins}/D{draws}/L{losses} (win rate: {win_rate:.1%})")
        
        self.writer.add_scalar('eval/win_rate', win_rate, self.iteration)
        self.writer.add_scalar('eval/wins', wins, self.iteration)
        self.writer.add_scalar('eval/draws', draws, self.iteration)
        self.writer.add_scalar('eval/losses', losses, self.iteration)
        
        return win_rate
    
    def run(self, max_iterations: int = None):
        """
        Main self-play training loop.
        
        Args:
            max_iterations: Maximum iterations (None = run forever)
        """
        print("=" * 60)
        print("  ChessWala — Self-Play RL Training")
        print("=" * 60)
        print(self.model.summary())
        print(f"\nDevice: {self.device}")
        print(f"Workers: {config.NUM_SELF_PLAY_WORKERS}")
        print(f"MCTS simulations: {config.MCTS_SIMULATIONS}")
        
        self.load_checkpoint()
        
        try:
            while True:
                if max_iterations and self.iteration >= max_iterations:
                    break
                
                self.iteration += 1
                print(f"\n{'═'*60}")
                print(f"  Iteration {self.iteration}")
                print(f"  Total games: {self.total_games} | Buffer: {len(self.replay_buffer)}")
                print(f"{'═'*60}")
                
                # 1. Generate self-play data
                self.generate_self_play_data()
                self._cleanup_resources()
                
                # 2. Train on buffer
                self.train_on_buffer()
                self._cleanup_resources()
                
                # 3. Evaluate and potentially promote
                if self.iteration % 4 == 0:  # Evaluate every 4 iterations
                    win_rate = self.evaluate_model()
                    self._cleanup_resources()
                    
                    if win_rate > config.SELFPLAY_EVAL_WIN_THRESHOLD:
                        print(f"  [*] New best model! Win rate: {win_rate:.1%}")
                        self.save_checkpoint()
                        # Save as best model
                        torch.save({
                            'model_state_dict': self.model.state_dict(),
                            'iteration': self.iteration,
                            'elo': self.best_elo
                        }, config.BEST_MODEL_PATH)
                    else:
                        print(f"  Model not promoted (win rate: {win_rate:.1%} < {config.SELFPLAY_EVAL_WIN_THRESHOLD:.1%})")
                
                # 4. Checkpoint
                self.save_checkpoint()
                
                print(f"\n  Checkpoint saved at iteration {self.iteration}")
        
        except KeyboardInterrupt:
            print("\n\n  Training interrupted by user")
            self.save_checkpoint()
            print("  Checkpoint saved")
        
        self.writer.close()
        print("\n  Self-play training ended")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    manager = SelfPlayManager()
    manager.run()
