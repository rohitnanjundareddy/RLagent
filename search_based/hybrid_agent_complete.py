"""
COMPARISON: drqn_improved.py vs hybrid_complete.py

This document analyzes both implementations and creates a FINAL version
that incorporates all the best features.

============================================================================
FEATURE COMPARISON
============================================================================

| Feature                      | drqn_improved.py | hybrid_complete.py | Better |
|------------------------------|------------------|--------------------| -------|
| State Encoding               |                  |                    |        |
|   - Size                     | 76 features      | 94 features        | Hybrid |
|   - Visited grid             | ✓                | ✓                  | Equal  |
|   - Safe grid                | ✓                | ✓                  | Equal  |
|   - Breeze history           | ✓                | ✓                  | Equal  |
|   - Stench history           | ✓                | ✓                  | Equal  |
|   - Pit possible             | ✗                | ✓                  | Hybrid |
|   - Wumpus possible          | ✗                | ✓                  | Hybrid |
|   - Pit/Wumpus confirmed     | ✗                | ✓                  | Hybrid |
|   - Wumpus dead flag         | ✗                | ✓                  | Hybrid |
|   - Is looping flag          | ✗                | ✓                  | Hybrid |
|   - Danger inference         | ✗                | ✓                  | Hybrid |
|------------------------------|------------------|--------------------| -------|
| Network Architecture         |                  |                    |        |
|   - Dueling DQN              | ✓                | ✓                  | Equal  |
|   - LayerNorm                | ✓                | ✓                  | Equal  |
|   - LSTM layers              | 2                | 2                  | Equal  |
|   - Hidden size              | 256              | 256                | Equal  |
|   - Dropout                  | 0.1              | 0.1                | Equal  |
|------------------------------|------------------|--------------------| -------|
| Training                     |                  |                    |        |
|   - Huber Loss               | ✓                | ✓                  | Equal  |
|   - Double DQN               | ✓                | ✓                  | Equal  |
|   - Burn-in for LSTM         | ✓ (8 steps)      | ✗                  | Improved|
|   - Sequence training        | ✓ (16 steps)     | ✗ (single trans)   | Improved|
|   - Reward scaling           | ✓ (/100)         | ✓ (/100)           | Equal  |
|   - Gradient clipping        | ✓ (10.0)         | ✓ (10.0)           | Equal  |
|   - Rolling avg save         | ✓                | ✓ (win rate)       | Equal  |
|   - Episode replay memory    | ✓                | ✗ (transition)     | Improved|
|------------------------------|------------------|--------------------| -------|
| Action Space                 |                  |                    |        |
|   - Type                     | Primitive (7)    | Macro (22)         | Hybrid |
|   - Action masking           | ✗                | ✓                  | Hybrid |
|   - Invalid action handling  | ✗                | ✓                  | Hybrid |
|------------------------------|------------------|--------------------| -------|
| Decision Routing             |                  |                    |        |
|   - Rule-based for easy      | ✗ (all DRQN)     | ✓                  | Hybrid |
|   - DRQN for hard only       | ✗                | ✓                  | Hybrid |
|   - Selective training       | ✗                | ✓                  | Hybrid |
|------------------------------|------------------|--------------------| -------|

============================================================================
MISSING IN hybrid_complete.py (from drqn_improved.py)
============================================================================

1. BURN-IN FOR LSTM
   - drqn_improved uses 8 burn-in steps to build hidden state
   - hybrid_complete trains on individual transitions (no sequence context)
   
2. SEQUENCE-BASED TRAINING  
   - drqn_improved trains on 16-step sequences
   - hybrid_complete trains on single transitions
   
3. EPISODE REPLAY MEMORY
   - drqn_improved stores full episodes and samples sequences
   - hybrid_complete stores individual transitions

============================================================================
WHAT hybrid_complete.py DOES BETTER
============================================================================

1. RICHER STATE ENCODING (94 vs 76 features)
   - Includes pit_possible, wumpus_possible grids
   - Includes pit_confirmed, wumpus_confirmed grids  
   - Includes wumpus_dead flag
   - Includes is_looping flag
   - Has danger inference logic

2. MACRO ACTIONS (22 vs 7)
   - High-level decisions (go to cell X, take calculated risk)
   - Better for planning than primitive actions

3. ACTION MASKING
   - Masks invalid actions (confirmed dangers, unreachable cells)
   - Prevents wasting exploration on impossible actions

4. SELECTIVE TRAINING
   - Only trains on HARD decisions
   - Much more sample efficient

5. DECISION ROUTING
   - Rule-based handles easy cases perfectly
   - DRQN focuses on difficult decisions

============================================================================
CONCLUSION
============================================================================

hybrid_complete.py has a BETTER architecture but WORSE training algorithm.

The fix is to add:
1. Burn-in for LSTM (8 steps)
2. Sequence-based training (16 steps)
3. Episode replay memory (not transition memory)

Below is the FINAL implementation with all improvements.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque
import random
from enum import IntEnum

from wumpus_world import WumpusWorld
from agent_function import AgentFunction, Action, Direction, Presence
from wumpus_simulation import TransferPercept


# =============================================================================
# MACRO ACTIONS (from hybrid_complete.py - BETTER)
# =============================================================================

class MacroAction(IntEnum):
    """Macro-level actions for DRQN"""
    # Cell targets 0-15
    TAKE_RISK_LOWEST = 16
    TAKE_RISK_NEAREST = 17
    BACKTRACK_TO_START = 18
    BACKTRACK_ONE_STEP = 19
    SHOOT_FORWARD = 20
    EXPLORE_UNKNOWN = 21
    NUM_ACTIONS = 22


# =============================================================================
# BELIEF STATE MANAGER (from hybrid_complete.py - BETTER, enhanced)
# =============================================================================

class BeliefStateManager:
    """Enhanced belief state with all features"""
    
    def __init__(self, grid_size=4):
        self.grid_size = grid_size
        self.reset()
    
    def reset(self):
        # Binary grids
        self.visited = np.zeros((4, 4), dtype=np.float32)
        self.safe = np.zeros((4, 4), dtype=np.float32)
        self.breeze_sensed = np.zeros((4, 4), dtype=np.float32)
        self.stench_sensed = np.zeros((4, 4), dtype=np.float32)
        
        # Danger grids (BETTER than drqn_improved)
        self.pit_possible = np.zeros((4, 4), dtype=np.float32)
        self.wumpus_possible = np.zeros((4, 4), dtype=np.float32)
        self.pit_confirmed = np.zeros((4, 4), dtype=np.float32)
        self.wumpus_confirmed = np.zeros((4, 4), dtype=np.float32)
        
        # Starting position
        self.visited[3, 0] = 1.0
        self.safe[3, 0] = 1.0
        
        # History for loop detection
        self.position_history = deque(maxlen=30)
        self.position_history.append((3, 0))
        
        # State tracking
        self.wumpus_dead = False
        self.gold_location = None
        self.has_gold = False
        self.has_arrow = True
        self.current_pos = [3, 0]
        self.current_dir = 3
    
    def update(self, position: List[int], direction: int, obs: Dict,
               has_arrow: bool, has_gold: bool):
        """Update beliefs"""
        r, c = position
        self.current_pos = position
        self.current_dir = direction
        self.has_arrow = has_arrow
        self.has_gold = has_gold
        
        # Current cell is safe
        self.visited[r, c] = 1.0
        self.safe[r, c] = 1.0
        self.pit_possible[r, c] = 0.0
        self.wumpus_possible[r, c] = 0.0
        
        self.position_history.append((r, c))
        neighbors = self._get_neighbors(r, c)
        
        # Breeze processing
        if obs.get('breeze', False):
            self.breeze_sensed[r, c] = 1.0
            for nr, nc in neighbors:
                if self.visited[nr, nc] == 0 and self.safe[nr, nc] == 0:
                    self.pit_possible[nr, nc] = 1.0
        else:
            for nr, nc in neighbors:
                self.pit_possible[nr, nc] = 0.0
                if self.wumpus_possible[nr, nc] == 0 and self.wumpus_confirmed[nr, nc] == 0:
                    self.safe[nr, nc] = 1.0
        
        # Stench processing
        if obs.get('stench', False) and not self.wumpus_dead:
            self.stench_sensed[r, c] = 1.0
            for nr, nc in neighbors:
                if self.visited[nr, nc] == 0 and self.safe[nr, nc] == 0:
                    self.wumpus_possible[nr, nc] = 1.0
        elif not self.wumpus_dead:
            for nr, nc in neighbors:
                self.wumpus_possible[nr, nc] = 0.0
                if self.pit_possible[nr, nc] == 0 and self.pit_confirmed[nr, nc] == 0:
                    self.safe[nr, nc] = 1.0
        
        # Scream
        if obs.get('scream', False):
            self.wumpus_dead = True
            self.wumpus_possible.fill(0.0)
            self.wumpus_confirmed.fill(0.0)
        
        # Glitter
        if obs.get('glitter', False):
            self.gold_location = (r, c)
        
        self._infer_dangers()
    
    def _get_neighbors(self, r: int, c: int) -> List[Tuple[int, int]]:
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 4 and 0 <= nc < 4:
                neighbors.append((nr, nc))
        return neighbors
    
    def _infer_dangers(self):
        """Constraint propagation for danger inference"""
        for r in range(4):
            for c in range(4):
                if self.breeze_sensed[r, c] == 1.0:
                    neighbors = self._get_neighbors(r, c)
                    possible = [(nr, nc) for nr, nc in neighbors
                               if self.pit_possible[nr, nc] == 1.0 and
                                  self.visited[nr, nc] == 0]
                    if len(possible) == 1:
                        self.pit_confirmed[possible[0]] = 1.0
        
        if not self.wumpus_dead:
            for r in range(4):
                for c in range(4):
                    if self.stench_sensed[r, c] == 1.0:
                        neighbors = self._get_neighbors(r, c)
                        possible = [(nr, nc) for nr, nc in neighbors
                                   if self.wumpus_possible[nr, nc] == 1.0 and
                                      self.visited[nr, nc] == 0]
                        if len(possible) == 1:
                            self.wumpus_confirmed[possible[0]] = 1.0
    
    def get_frontier(self) -> List[Tuple[Tuple[int, int], str, float]]:
        """Get frontier cells with risk"""
        frontier = []
        for r in range(4):
            for c in range(4):
                if self.visited[r, c] == 1:
                    continue
                neighbors = self._get_neighbors(r, c)
                is_frontier = any(self.visited[nr, nc] == 1 for nr, nc in neighbors)
                if not is_frontier:
                    continue
                
                danger = (self.pit_possible[r, c] + self.wumpus_possible[r, c] +
                         2 * self.pit_confirmed[r, c] + 2 * self.wumpus_confirmed[r, c])
                
                if self.pit_confirmed[r, c] == 1 or self.wumpus_confirmed[r, c] == 1:
                    risk = 'confirmed_danger'
                elif self.pit_possible[r, c] == 1 or self.wumpus_possible[r, c] == 1:
                    risk = 'possible_danger'
                elif self.safe[r, c] == 1:
                    risk = 'safe'
                else:
                    risk = 'unknown'
                
                frontier.append(((r, c), risk, danger))
        return frontier
    
    def is_looping(self) -> bool:
        if len(self.position_history) < 12:
            return False
        recent = list(self.position_history)[-12:]
        return len(set(recent)) <= 3
    
    def get_previous_position(self) -> Tuple[int, int]:
        if len(self.position_history) >= 2:
            return self.position_history[-2]
        return (3, 0)
    
    def encode_state(self, obs: Dict) -> np.ndarray:
        """Encode state (94 features - BETTER than drqn_improved's 76)"""
        state = np.zeros(94, dtype=np.float32)
        
        r, c = self.current_pos
        state[0] = r / 3.0
        state[1] = c / 3.0
        state[2 + self.current_dir] = 1.0
        
        state[6] = float(obs.get('breeze', False))
        state[7] = float(obs.get('stench', False))
        state[8] = float(obs.get('glitter', False))
        state[9] = float(obs.get('scream', False))
        
        state[10] = float(self.has_arrow)
        state[11] = float(self.has_gold)
        state[12] = float(self.wumpus_dead)
        state[13] = float(self.is_looping())
        
        state[14:30] = self.visited.flatten()
        state[30:46] = self.safe.flatten()
        state[46:62] = self.breeze_sensed.flatten()
        state[62:78] = self.stench_sensed.flatten()
        state[78:94] = (self.pit_possible + self.wumpus_possible +
                        2*self.pit_confirmed + 2*self.wumpus_confirmed).clip(0, 4).flatten() / 4.0
        
        return state


# =============================================================================
# DRQN NETWORK (same architecture as both - already good)
# =============================================================================

class CriticalDRQN(nn.Module):
    """Dueling DRQN with LayerNorm"""
    
    def __init__(self, state_size=94, action_size=22, hidden_size=256):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_size = action_size
        
        self.fc1 = nn.Linear(state_size, 128)
        self.ln1 = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 256)
        self.ln2 = nn.LayerNorm(256)
        
        self.lstm = nn.LSTM(256, hidden_size, num_layers=2, batch_first=True, dropout=0.1)
        
        self.value_fc = nn.Linear(hidden_size, 64)
        self.value = nn.Linear(64, 1)
        self.adv_fc = nn.Linear(hidden_size, 64)
        self.advantage = nn.Linear(64, action_size)
    
    def forward(self, x, hidden=None):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        
        batch_size, seq_len, _ = x.shape
        
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        
        if hidden is None:
            hidden = self.init_hidden(batch_size, x.device)
        
        lstm_out, hidden = self.lstm(x, hidden)
        lstm_flat = lstm_out.reshape(-1, self.hidden_size)
        
        value = F.relu(self.value_fc(lstm_flat))
        value = self.value(value)
        adv = F.relu(self.adv_fc(lstm_flat))
        adv = self.advantage(adv)
        
        q = value + (adv - adv.mean(dim=1, keepdim=True))
        return q.reshape(batch_size, seq_len, self.action_size), hidden
    
    def init_hidden(self, batch_size, device='cpu'):
        h = torch.zeros(2, batch_size, self.hidden_size, device=device)
        c = torch.zeros(2, batch_size, self.hidden_size, device=device)
        return (h, c)


# =============================================================================
# EPISODE REPLAY MEMORY (from drqn_improved.py - BETTER)
# =============================================================================

class EpisodeReplayMemory:
    """
    Episode-based replay with burn-in support
    (FROM drqn_improved.py - hybrid_complete was missing this!)
    """
    
    def __init__(self, capacity=5000):
        self.memory = deque(maxlen=capacity)
    
    def push(self, episode: List[Dict]):
        """Store complete episode"""
        if len(episode) > 0:
            self.memory.append(episode)
    
    def sample(self, batch_size: int, sequence_length: int = 16, burn_in: int = 8):
        """
        Sample sequences with burn-in
        
        Returns:
            burn_in_seqs: For building hidden state (no gradient)
            train_seqs: For loss computation (with gradient)
        """
        episodes = random.sample(list(self.memory), min(batch_size, len(self.memory)))
        
        burn_in_seqs = []
        train_seqs = []
        total_len = burn_in + sequence_length
        
        for episode in episodes:
            if len(episode) >= total_len:
                start = random.randint(0, len(episode) - total_len)
                full_seq = episode[start:start + total_len]
            else:
                full_seq = episode + [episode[-1]] * (total_len - len(episode))
            
            burn_in_seqs.append(full_seq[:burn_in])
            train_seqs.append(full_seq[burn_in:])
        
        return burn_in_seqs, train_seqs
    
    def __len__(self):
        return len(self.memory)


# =============================================================================
# MACRO ACTION EXECUTOR (from hybrid_complete.py)
# =============================================================================

class MacroActionExecutor:
    """Convert macro actions to primitives"""
    
    def execute(self, macro_action: int, belief: BeliefStateManager,
                rule_agent: AgentFunction) -> int:
        pos = belief.current_pos
        direction = rule_agent.agent_state.orientation
        
        if macro_action < 16:
            target = (macro_action // 4, macro_action % 4)
            return self._move_toward(pos, target, direction)
        
        elif macro_action == MacroAction.TAKE_RISK_LOWEST:
            frontier = belief.get_frontier()
            risky = [f for f in frontier if f[1] == 'possible_danger']
            if risky:
                risky.sort(key=lambda x: x[2])
                return self._move_toward(pos, risky[0][0], direction)
            return Action.NO_OP
        
        elif macro_action == MacroAction.TAKE_RISK_NEAREST:
            frontier = belief.get_frontier()
            risky = [f for f in frontier if f[1] == 'possible_danger']
            if risky:
                risky.sort(key=lambda x: abs(x[0][0]-pos[0]) + abs(x[0][1]-pos[1]))
                return self._move_toward(pos, risky[0][0], direction)
            return Action.NO_OP
        
        elif macro_action == MacroAction.BACKTRACK_TO_START:
            return self._move_toward(pos, (3, 0), direction)
        
        elif macro_action == MacroAction.BACKTRACK_ONE_STEP:
            return self._move_toward(pos, belief.get_previous_position(), direction)
        
        elif macro_action == MacroAction.SHOOT_FORWARD:
            return Action.SHOOT if belief.has_arrow else Action.NO_OP
        
        elif macro_action == MacroAction.EXPLORE_UNKNOWN:
            best = None
            best_dist = float('inf')
            for r in range(4):
                for c in range(4):
                    if belief.visited[r, c] == 0:
                        dist = abs(r-pos[0]) + abs(c-pos[1])
                        if dist < best_dist:
                            best_dist = dist
                            best = (r, c)
            if best:
                return self._move_toward(pos, best, direction)
            return Action.NO_OP
        
        return Action.NO_OP
    
    def _move_toward(self, current: List[int], target: Tuple[int, int],
                     current_dir: Direction) -> int:
        cr, cc = current
        tr, tc = target
        
        if cr == tr and cc == tc:
            return Action.NO_OP
        
        if tr < cr:
            needed = Direction.UP
        elif tr > cr:
            needed = Direction.DOWN
        elif tc < cc:
            needed = Direction.LEFT
        else:
            needed = Direction.RIGHT
        
        if current_dir == needed:
            return Action.GO_FORWARD
        
        order = [Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT]
        curr_idx = order.index(current_dir)
        targ_idx = order.index(needed)
        diff = (targ_idx - curr_idx) % 4
        
        return Action.TURN_RIGHT if diff == 1 else Action.TURN_LEFT


# =============================================================================
# DECISION CLASSIFIER (from hybrid_complete.py)
# =============================================================================

class DecisionClassifier:
    @staticmethod
    def classify(rule_action: int, belief: BeliefStateManager) -> Tuple[str, Dict]:
        frontier = belief.get_frontier()
        info = {
            'frontier': frontier,
            'safe_count': len([f for f in frontier if f[1] == 'safe']),
            'risky_count': len([f for f in frontier if f[1] == 'possible_danger']),
            'is_looping': belief.is_looping()
        }
        
        if rule_action == Action.GRAB:
            return ('GRAB', info)
        if info['is_looping']:
            return ('LOOP_DETECTED', info)
        if info['safe_count'] > 0:
            return ('SAFE_MOVE', info)
        if rule_action == Action.SHOOT and belief.has_arrow:
            return ('SHOOT_WUMPUS', info)
        if info['risky_count'] > 0:
            return ('NO_SAFE_FRONTIER', info)
        if len(frontier) == 0:
            return ('STUCK', info)
        return ('UNCERTAIN', info)


# =============================================================================
# FINAL HYBRID AGENT (combines best of both)
# =============================================================================

class FinalHybridAgent:
    """
    FINAL implementation combining:
    - Better state encoding (94 features) from hybrid_complete
    - Macro actions (22) from hybrid_complete
    - Action masking from hybrid_complete
    - Decision routing from hybrid_complete
    - Episode replay from drqn_improved
    - Burn-in training from drqn_improved
    - Sequence-based training from drqn_improved
    """
    
    def __init__(self, drqn_model_path: Optional[str] = None, use_drqn: bool = True):
        self.rule_agent = AgentFunction()
        self.belief = BeliefStateManager()
        self.drqn = CriticalDRQN(state_size=94, action_size=MacroAction.NUM_ACTIONS)
        self.drqn_hidden = None
        self.use_drqn = use_drqn
        self.macro_executor = MacroActionExecutor()
        
        if drqn_model_path:
            self.load_drqn(drqn_model_path)
        
        self.stats = {'total': 0, 'easy': 0, 'hard': 0, 'categories': {}}
        self.epsilon = 0.0
        self.training = False
    
    def reset(self):
        self.rule_agent = AgentFunction()
        self.belief.reset()
        self.drqn_hidden = None
    
    def process(self, percept) -> int:
        # Extract obs
        if hasattr(percept, 'get_breeze'):
            obs = {
                'breeze': percept.get_breeze(),
                'stench': percept.get_stench(),
                'glitter': percept.get_glitter(),
                'scream': percept.get_scream(),
                'bump': percept.get_bump()
            }
        else:
            obs = percept
        
        # Rule-based action
        rule_action = self.rule_agent.process(percept)
        
        # Update belief
        pos = self.rule_agent.agent_state.position
        direction = self._dir_to_int(self.rule_agent.agent_state.orientation)
        self.belief.update(pos, direction, obs,
                          self.rule_agent.agent_state.has_arrow, False)
        
        # Classify
        category, info = DecisionClassifier.classify(rule_action, self.belief)
        
        # Stats
        self.stats['total'] += 1
        self.stats['categories'][category] = self.stats['categories'].get(category, 0) + 1
        
        # Route
        if category in ['GRAB', 'SAFE_MOVE', 'SHOOT_WUMPUS']:
            self.stats['easy'] += 1
            return rule_action
        else:
            self.stats['hard'] += 1
            if self.use_drqn:
                return self._drqn_decision(obs, info, rule_action)
            return rule_action
    
    def _drqn_decision(self, obs: Dict, info: Dict, fallback: int) -> int:
        state = self.belief.encode_state(obs)
        
        with torch.no_grad():
            q, self.drqn_hidden = self.drqn(torch.FloatTensor(state).unsqueeze(0), self.drqn_hidden)
            q = self._mask_actions(q.squeeze(), info)
            
            if self.training and random.random() < self.epsilon:
                valid = (q > -float('inf')).nonzero().squeeze(-1)
                if len(valid) > 0:
                    action = valid[random.randint(0, len(valid)-1)].item()
                else:
                    action = MacroAction.BACKTRACK_ONE_STEP
            else:
                action = q.argmax().item()
        
        primitive = self.macro_executor.execute(action, self.belief, self.rule_agent)
        return primitive if primitive != Action.NO_OP else fallback
    
    def _mask_actions(self, q: torch.Tensor, info: Dict) -> torch.Tensor:
        q = q.clone()
        frontier = set(f[0] for f in info['frontier'])
        danger = set(f[0] for f in info['frontier'] if f[1] == 'confirmed_danger')
        
        for i in range(16):
            r, c = i // 4, i % 4
            if (r, c) in danger:
                q[i] = -float('inf')
            if self.belief.visited[r, c] == 0 and (r, c) not in frontier:
                q[i] = -float('inf')
            if self.belief.visited[r, c] == 1:
                q[i] = -float('inf')
        
        if not self.belief.has_arrow:
            q[MacroAction.SHOOT_FORWARD] = -float('inf')
        
        return q
    
    def _dir_to_int(self, d: Direction) -> int:
        return {Direction.UP: 0, Direction.DOWN: 1, Direction.LEFT: 2, Direction.RIGHT: 3}.get(d, 3)
    
    def load_drqn(self, path: str):
        try:
            ckpt = torch.load(path, map_location='cpu', weights_only=False)
            self.drqn.load_state_dict(ckpt.get('drqn', ckpt.get('policy_net', {})))
            print(f"✓ Loaded: {path}")
        except Exception as e:
            print(f"✗ Load error: {e}")
    
    def save_drqn(self, path: str):
        torch.save({'drqn': self.drqn.state_dict()}, path)


# =============================================================================
# FINAL TRAINER (combines best training from both)
# =============================================================================

class FinalTrainer:
    """
    FINAL trainer with:
    - Selective training on hard decisions (from hybrid)
    - Episode replay memory (from drqn_improved)
    - Burn-in for LSTM (from drqn_improved)
    - Sequence-based training (from drqn_improved)
    """
    
    def __init__(self):
        self.agent = FinalHybridAgent(use_drqn=True)
        self.agent.training = True
        
        self.target_net = CriticalDRQN(state_size=94, action_size=MacroAction.NUM_ACTIONS)
        self.target_net.load_state_dict(self.agent.drqn.state_dict())
        
        self.optimizer = optim.Adam(self.agent.drqn.parameters(), lr=0.0005)
        self.criterion = nn.SmoothL1Loss()
        
        # EPISODE replay (from drqn_improved - BETTER)
        self.memory = EpisodeReplayMemory(capacity=5000)
        
        # Hyperparameters
        self.batch_size = 32
        self.gamma = 0.99
        self.sequence_length = 16  # From drqn_improved
        self.burn_in = 8           # From drqn_improved
        
        self.agent.epsilon = 1.0
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.998
        
        self.best_win_rate = 0.0
        self.best_avg_score = -float('inf')
        self.recent_scores = deque(maxlen=100)
    
    def train(self, num_episodes=2000, save_path='final_hybrid_drqn.pth'):
        print("="*70)
        print("FINAL HYBRID TRAINER")
        print("="*70)
        print("Features:")
        print("  ✓ Selective training on hard decisions")
        print("  ✓ Episode replay memory")
        print("  ✓ Burn-in for LSTM (8 steps)")
        print("  ✓ Sequence training (16 steps)")
        print("  ✓ Rich state encoding (94 features)")
        print("  ✓ Macro actions (22)")
        print("  ✓ Action masking")
        print("  ✓ Double DQN + Huber loss")
        print("="*70 + "\n")
        
        scores = []
        wins = 0
        
        for ep in range(num_episodes):
            env = WumpusWorld()
            obs = env.reset()
            self.agent.reset()
            
            episode_memory = []  # Collect full episode
            
            while not env.done and env.steps < env.max_steps:
                percept = TransferPercept(obs)
                
                # Get rule action and classify
                rule_action = self.agent.rule_agent.process(percept)
                temp_obs = {
                    'breeze': percept.get_breeze(),
                    'stench': percept.get_stench(),
                    'glitter': percept.get_glitter(),
                    'scream': percept.get_scream(),
                    'bump': percept.get_bump()
                }
                pos = self.agent.rule_agent.agent_state.position
                direction = self.agent._dir_to_int(self.agent.rule_agent.agent_state.orientation)
                self.agent.belief.update(pos, direction, temp_obs,
                                        self.agent.rule_agent.agent_state.has_arrow, False)
                
                category, info = DecisionClassifier.classify(rule_action, self.agent.belief)
                is_hard = category in ['NO_SAFE_FRONTIER', 'LOOP_DETECTED', 'STUCK', 'UNCERTAIN']
                
                # Encode state BEFORE action
                state = self.agent.belief.encode_state(temp_obs)
                
                if is_hard:
                    # DRQN decision
                    if random.random() < self.agent.epsilon:
                        action = random.randint(0, MacroAction.NUM_ACTIONS - 1)
                    else:
                        with torch.no_grad():
                            q, _ = self.agent.drqn(torch.FloatTensor(state).unsqueeze(0))
                            q = self.agent._mask_actions(q.squeeze(), info)
                            action = q.argmax().item()
                    
                    primitive = self.agent.macro_executor.execute(action, self.agent.belief, self.agent.rule_agent)
                    obs, reward, done = env.step(primitive)
                else:
                    action = -1  # Mark as easy (not trained on)
                    obs, reward, done = env.step(rule_action)
                
                # Store transition (all of them for sequence context)
                next_state = self.agent.belief.encode_state(temp_obs)
                episode_memory.append({
                    'state': state,
                    'action': action,
                    'reward': reward / 100.0,
                    'next_state': next_state,
                    'done': done,
                    'is_hard': is_hard
                })
            
            # Store episode
            self.memory.push(episode_memory)
            
            # Train with burn-in and sequences
            loss = self._train_step()
            
            # Update target
            if ep % 10 == 0:
                self.target_net.load_state_dict(self.agent.drqn.state_dict())
            
            # Decay epsilon
            self.agent.epsilon = max(self.epsilon_min, self.agent.epsilon * self.epsilon_decay)
            
            # Track
            scores.append(env.score)
            self.recent_scores.append(env.score)
            if env.has_gold and env.agent_pos == [3, 0]:
                wins += 1
            
            # Progress
            if (ep + 1) % 100 == 0:
                win_rate = wins / (ep + 1) * 100
                avg_score = np.mean(scores[-100:])
                
                print(f"Episode {ep+1}/{num_episodes} | "
                      f"Win: {win_rate:.1f}% | "
                      f"Avg: {avg_score:.1f} | "
                      f"ε: {self.agent.epsilon:.3f}")
                
                # Save best by win rate
                if win_rate > self.best_win_rate:
                    self.best_win_rate = win_rate
                    self.agent.save_drqn(save_path)
                    print(f"  ✓ New best model saved!")
        
        print(f"\nTraining complete. Best win rate: {self.best_win_rate:.1f}%")
        return scores
    
    def _train_step(self) -> float:
        """Train with burn-in and sequences (from drqn_improved)"""
        if len(self.memory) < self.batch_size:
            return 0.0
        
        # Sample with burn-in
        burn_in_seqs, train_seqs = self.memory.sample(
            self.batch_size, self.sequence_length, self.burn_in
        )
        
        total_loss = 0.0
        count = 0
        
        for burn_seq, train_seq in zip(burn_in_seqs, train_seqs):
            # Build hidden from burn-in (no gradient)
            with torch.no_grad():
                burn_states = torch.FloatTensor(np.array([s['state'] for s in burn_seq])).unsqueeze(0)
                _, hidden = self.agent.drqn(burn_states, None)
            hidden = (hidden[0].detach(), hidden[1].detach())
            
            # Only train on HARD transitions
            hard_indices = [i for i, s in enumerate(train_seq) if s['is_hard'] and s['action'] >= 0]
            
            if len(hard_indices) == 0:
                continue
            
            # Prepare data
            states = torch.FloatTensor(np.array([train_seq[i]['state'] for i in hard_indices])).unsqueeze(0)
            actions = torch.LongTensor([train_seq[i]['action'] for i in hard_indices])
            rewards = torch.FloatTensor([train_seq[i]['reward'] for i in hard_indices])
            next_states = torch.FloatTensor(np.array([train_seq[i]['next_state'] for i in hard_indices])).unsqueeze(0)
            dones = torch.FloatTensor([float(train_seq[i]['done']) for i in hard_indices])
            
            # Forward
            q_values, _ = self.agent.drqn(states, hidden)
            q_values = q_values.squeeze(0)
            state_action_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
            
            # Double DQN target
            with torch.no_grad():
                next_q, _ = self.agent.drqn(next_states, hidden)
                next_q = next_q.squeeze(0)
                best_actions = next_q.argmax(dim=1)
                
                target_q, _ = self.target_net(next_states, hidden)
                target_q = target_q.squeeze(0)
                next_values = target_q.gather(1, best_actions.unsqueeze(1)).squeeze(1)
                
                targets = rewards + (1 - dones) * self.gamma * next_values
            
            loss = self.criterion(state_action_values, targets)
            
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.drqn.parameters(), 10.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            count += 1
        
        return total_loss / max(count, 1)


# =============================================================================
# TESTING
# =============================================================================

def test(num_episodes=500, model_path=None, verbose=False):
    print(f"\n{'='*60}")
    print(f"TESTING FINAL HYBRID AGENT")
    print(f"{'='*60}")
    
    agent = FinalHybridAgent(drqn_model_path=model_path, use_drqn=bool(model_path))
    
    wins, timeouts, deaths = 0, 0, 0
    scores = []
    
    for ep in range(num_episodes):
        env = WumpusWorld()
        obs = env.reset()
        agent.reset()
        
        while not env.done and env.steps < env.max_steps:
            percept = TransferPercept(obs)
            action = agent.process(percept)
            obs, _, _ = env.step(action)
        
        scores.append(env.score)
        if env.has_gold and env.agent_pos == [3, 0]:
            wins += 1
        elif env.steps >= env.max_steps:
            timeouts += 1
        else:
            deaths += 1
        
        if (ep + 1) % 100 == 0:
            print(f"Progress: {ep+1}/{num_episodes} | Win: {wins/(ep+1)*100:.1f}%")
    
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"Win Rate:     {wins/num_episodes*100:.1f}%")
    print(f"Timeout Rate: {timeouts/num_episodes*100:.1f}%")
    print(f"Death Rate:   {deaths/num_episodes*100:.1f}%")
    print(f"Avg Score:    {np.mean(scores):.1f}")


def main():
    import sys
    
    if len(sys.argv) < 2:
        test(500)
        return
    
    cmd = sys.argv[1]
    
    if cmd == 'train':
        episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
        trainer = FinalTrainer()
        trainer.train(num_episodes=episodes)
    
    elif cmd == 'test':
        episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 500
        model = sys.argv[3] if len(sys.argv) > 3 else None
        test(episodes, model)
    
    elif cmd == 'compare':
        print("\n" + "="*60)
        print("COMPARISON")
        print("="*60)
        
        print("\n[1/2] Rule-only...")
        test(500, None)
        
        print("\n[2/2] With DRQN...")
        test(500, 'final_hybrid_drqn.pth')


if __name__ == "__main__":
    main()