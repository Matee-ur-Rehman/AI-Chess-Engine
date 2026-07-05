"""
=============================================================================
 ChessWala — Replay Buffer
=============================================================================
 Thread-safe experience replay buffer for training.
 Stores (board_state, policy_target, value_target) tuples.
 Supports serialization for checkpoint/resume.
=============================================================================
"""
import numpy as np
import os
import threading
from collections import deque

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SELFPLAY_REPLAY_BUFFER_SIZE


class ReplayBuffer:
    """
    Fixed-size replay buffer with FIFO eviction.
    Thread-safe for concurrent self-play and training.
    """
    
    def __init__(self, max_size: int = SELFPLAY_REPLAY_BUFFER_SIZE):
        self.max_size = max_size
        self.states = deque(maxlen=max_size)
        self.policies = deque(maxlen=max_size)
        self.values = deque(maxlen=max_size)
        self._lock = threading.Lock()
    
    def add(self, state: np.ndarray, policy: np.ndarray, value: float):
        """Add a single experience to the buffer."""
        with self._lock:
            self.states.append(state)
            self.policies.append(policy)
            self.values.append(value)
    
    def add_batch(self, states: list, policies: list, values: list):
        """Add a batch of experiences."""
        with self._lock:
            for s, p, v in zip(states, policies, values):
                self.states.append(s)
                self.policies.append(p)
                self.values.append(v)
    
    def sample(self, batch_size: int) -> tuple:
        """
        Sample a random batch from the buffer.
        
        Returns:
            (states, policies, values) as numpy arrays
        """
        with self._lock:
            size = len(self.states)
            if size == 0:
                return None, None, None
            
            indices = np.random.choice(size, min(batch_size, size), replace=False)
            
            states = np.array([self.states[i] for i in indices])
            policies = np.array([self.policies[i] for i in indices])
            values = np.array([self.values[i] for i in indices], dtype=np.float32)
            
            return states, policies, values
    
    def __len__(self) -> int:
        return len(self.states)
    
    def save(self, path: str):
        """Save buffer to disk (atomic write)."""
        with self._lock:
            tmp_path = path + ".tmp"
            with open(tmp_path, "wb") as f:
                np.savez_compressed(
                    f,
                    states=np.array(list(self.states)),
                    policies=np.array(list(self.policies)),
                    values=np.array(list(self.values), dtype=np.float32)
                )
            # Atomic rename
            if os.path.exists(path):
                os.remove(path)
            os.rename(tmp_path, path)
    
    def load(self, path: str):
        """Load buffer from disk."""
        if not os.path.exists(path):
            return
        
        with self._lock:
            data = np.load(path)
            self.states.clear()
            self.policies.clear()
            self.values.clear()
            
            for i in range(len(data['states'])):
                self.states.append(data['states'][i])
                self.policies.append(data['policies'][i])
                self.values.append(data['values'][i].item())
        
        print(f"  Loaded {len(self)} positions from replay buffer")
    
    def clear(self):
        """Clear the buffer."""
        with self._lock:
            self.states.clear()
            self.policies.clear()
            self.values.clear()
