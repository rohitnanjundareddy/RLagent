"""
FINAL Hybrid Wumpus Agent with COMPLETE Belief State

This version properly passes ALL belief information to DRQN:
- Visited grid (16)
- Safe grid (16)  
- Breeze sensed history (16)
- Stench sensed history (16)
- Pit POSSIBLE grid (16)      <- SEPARATE
- Pit CONFIRMED grid (16)     <- SEPARATE
- Wumpus POSSIBLE grid (16)   <- SEPARATE
- Wumpus CONFIRMED grid (16)  <- SEPARATE

Total state: 142 features (vs 94 in previous version)

The DRQN now has FULL knowledge of the agent's world model!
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
# MACRO ACTIONS
# =============================================================================

class MacroAction(IntEnum):
    # Cell targets 0-15 (move to specific cell)
    TAKE_RISK_LOWEST = 16      # Move to cell with lowest danger score
    TAKE_RISK_NEAREST = 17     # Move to nearest risky cell
    BACKTRACK_TO_START = 18    # Return to (3,0)
    BACKTRACK_ONE_STEP = 19    # Go to previous position
    SHOOT_FORWARD = 20         # Shoot arrow
    EXPLORE_UNKNOWN = 21       # Move toward unexplored area
    NUM_ACTIONS = 22


# =============================================================================
# COMPLETE BELIEF STATE MANAGER
# =============================================================================

class CompleteBeliefState:
    """
    Complete belief state that tracks EVERYTHING and passes it ALL to DRQN
    
    State encoding (142 features):
    - Position (2): normalized row, col
    - Direction (4): one-hot
    - Current percepts (4): breeze, stench, glitter, scream
    - Agent state (4): has_arrow, has_gold, wumpus_dead, is_looping
    - Visited grid (16): cells we've been to
    - Safe grid (16): cells confirmed safe
    - Breeze history (16): WHERE we sensed breeze
    - Stench history (16): WHERE we sensed stench
    - Pit POSSIBLE (16): cells that MIGHT have pit
    - Pit CONFIRMED (16): cells that DEFINITELY have pit
    - Wumpus POSSIBLE (16): cells that MIGHT have wumpus
    - Wumpus CONFIRMED (16): cells that DEFINITELY have wumpus
    
    Total: 2 + 4 + 4 + 4 + 16*8 = 142 features
    """
    
    def __init__(self, grid_size=4):
        self.grid_size = grid_size
        self.reset()
    
    def reset(self):
        """Reset all beliefs for new episode"""
        # ===== GRIDS (4x4 each) =====
        self.visited = np.zeros((4, 4), dtype=np.float32)
        self.safe = np.zeros((4, 4), dtype=np.float32)
        self.breeze_sensed = np.zeros((4, 4), dtype=np.float32)
        self.stench_sensed = np.zeros((4, 4), dtype=np.float32)
        
        # SEPARATE danger grids (this is the key improvement!)
        self.pit_possible = np.zeros((4, 4), dtype=np.float32)
        self.pit_confirmed = np.zeros((4, 4), dtype=np.float32)
        self.wumpus_possible = np.zeros((4, 4), dtype=np.float32)
        self.wumpus_confirmed = np.zeros((4, 4), dtype=np.float32)
        
        # Starting position (3,0) is safe and visited
        self.visited[3, 0] = 1.0
        self.safe[3, 0] = 1.0
        
        # ===== STATE TRACKING =====
        self.position_history = deque(maxlen=30)
        self.position_history.append((3, 0))
        
        self.wumpus_dead = False
        self.gold_location = None
        self.has_gold = False
        self.has_arrow = True
        
        self.current_pos = [3, 0]
        self.current_dir = 3  # RIGHT
        
        # For debugging/visualization
        self.move_count = 0
    
    def update(self, position: List[int], direction: int, obs: Dict,
               has_arrow: bool, has_gold: bool):
        """
        Update ALL beliefs based on new observation
        
        This is where the "world imaging" happens - we build up a complete
        picture of what we know about the world.
        """
        r, c = position
        self.current_pos = list(position)
        self.current_dir = direction
        self.has_arrow = has_arrow
        self.has_gold = has_gold
        self.move_count += 1
        
        # ===== CURRENT CELL IS SAFE (we're alive!) =====
        self.visited[r, c] = 1.0
        self.safe[r, c] = 1.0
        self.pit_possible[r, c] = 0.0
        self.pit_confirmed[r, c] = 0.0
        self.wumpus_possible[r, c] = 0.0
        self.wumpus_confirmed[r, c] = 0.0
        
        self.position_history.append((r, c))
        neighbors = self._get_neighbors(r, c)
        
        # ===== PROCESS BREEZE =====
        breeze = obs.get('breeze', False)
        if breeze:
            self.breeze_sensed[r, c] = 1.0
            # Adjacent cells MIGHT have pit (if not already known safe)
            for nr, nc in neighbors:
                if self.visited[nr, nc] == 0 and self.safe[nr, nc] == 0:
                    self.pit_possible[nr, nc] = 1.0
        else:
            # NO breeze = adjacent cells are SAFE from pits
            for nr, nc in neighbors:
                self.pit_possible[nr, nc] = 0.0
                self.pit_confirmed[nr, nc] = 0.0
                # If also no wumpus threat, mark as safe
                if self.wumpus_possible[nr, nc] == 0 and self.wumpus_confirmed[nr, nc] == 0:
                    self.safe[nr, nc] = 1.0
        
        # ===== PROCESS STENCH =====
        stench = obs.get('stench', False)
        if stench and not self.wumpus_dead:
            self.stench_sensed[r, c] = 1.0
            # Adjacent cells MIGHT have wumpus
            for nr, nc in neighbors:
                if self.visited[nr, nc] == 0 and self.safe[nr, nc] == 0:
                    self.wumpus_possible[nr, nc] = 1.0
        elif not self.wumpus_dead:
            # NO stench = adjacent cells are SAFE from wumpus
            for nr, nc in neighbors:
                self.wumpus_possible[nr, nc] = 0.0
                self.wumpus_confirmed[nr, nc] = 0.0
                # If also no pit threat, mark as safe
                if self.pit_possible[nr, nc] == 0 and self.pit_confirmed[nr, nc] == 0:
                    self.safe[nr, nc] = 1.0
        
        # ===== PROCESS SCREAM (Wumpus died) =====
        if obs.get('scream', False):
            self.wumpus_dead = True
            # Clear ALL wumpus beliefs
            self.wumpus_possible.fill(0.0)
            self.wumpus_confirmed.fill(0.0)
            # Update safe cells (anywhere without pit is now safe)
            for i in range(4):
                for j in range(4):
                    if self.pit_possible[i, j] == 0 and self.pit_confirmed[i, j] == 0:
                        self.safe[i, j] = 1.0
        
        # ===== PROCESS GLITTER =====
        if obs.get('glitter', False):
            self.gold_location = (r, c)
        
        # ===== INFERENCE: Confirm dangers when only one possibility =====
        self._infer_confirmed_dangers()
    
    def _get_neighbors(self, r: int, c: int) -> List[Tuple[int, int]]:
        """Get valid adjacent cells"""
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 4 and 0 <= nc < 4:
                neighbors.append((nr, nc))
        return neighbors
    
    def _infer_confirmed_dangers(self):
        """
        Use constraint propagation to CONFIRM danger locations
        
        If a cell with breeze has only ONE unvisited neighbor that could have pit,
        that neighbor DEFINITELY has the pit.
        """
        # Infer confirmed pits
        for r in range(4):
            for c in range(4):
                if self.breeze_sensed[r, c] == 1.0:
                    neighbors = self._get_neighbors(r, c)
                    possible_pit_cells = [
                        (nr, nc) for nr, nc in neighbors
                        if self.pit_possible[nr, nc] == 1.0 and self.visited[nr, nc] == 0
                    ]
                    # If exactly ONE cell could have the pit, it's confirmed
                    if len(possible_pit_cells) == 1:
                        pr, pc = possible_pit_cells[0]
                        self.pit_confirmed[pr, pc] = 1.0
        
        # Infer confirmed wumpus
        if not self.wumpus_dead:
            for r in range(4):
                for c in range(4):
                    if self.stench_sensed[r, c] == 1.0:
                        neighbors = self._get_neighbors(r, c)
                        possible_wumpus_cells = [
                            (nr, nc) for nr, nc in neighbors
                            if self.wumpus_possible[nr, nc] == 1.0 and self.visited[nr, nc] == 0
                        ]
                        if len(possible_wumpus_cells) == 1:
                            wr, wc = possible_wumpus_cells[0]
                            self.wumpus_confirmed[wr, wc] = 1.0
    
    def get_frontier(self) -> List[Tuple[Tuple[int, int], str, float]]:
        """
        Get frontier cells (unvisited cells adjacent to visited cells)
        with their risk classification and danger score
        """
        frontier = []
        
        for r in range(4):
            for c in range(4):
                # Skip visited cells
                if self.visited[r, c] == 1:
                    continue
                
                # Check if this is a frontier cell (adjacent to visited)
                neighbors = self._get_neighbors(r, c)
                is_frontier = any(self.visited[nr, nc] == 1 for nr, nc in neighbors)
                
                if not is_frontier:
                    continue
                
                # Calculate danger score
                danger_score = (
                    self.pit_possible[r, c] * 1.0 +
                    self.wumpus_possible[r, c] * 1.0 +
                    self.pit_confirmed[r, c] * 10.0 +  # Confirmed is very bad
                    self.wumpus_confirmed[r, c] * 10.0
                )
                
                # Classify risk level
                if self.pit_confirmed[r, c] == 1 or self.wumpus_confirmed[r, c] == 1:
                    risk = 'confirmed_danger'
                elif self.pit_possible[r, c] == 1 or self.wumpus_possible[r, c] == 1:
                    risk = 'possible_danger'
                elif self.safe[r, c] == 1:
                    risk = 'safe'
                else:
                    risk = 'unknown'
                
                frontier.append(((r, c), risk, danger_score))
        
        return frontier
    
    def is_looping(self) -> bool:
        """Detect if agent is stuck in a loop"""
        if len(self.position_history) < 12:
            return False
        recent = list(self.position_history)[-12:]
        unique_positions = len(set(recent))
        return unique_positions <= 3
    
    def get_previous_position(self) -> Tuple[int, int]:
        """Get the previous position for backtracking"""
        if len(self.position_history) >= 2:
            return self.position_history[-2]
        return (3, 0)
    
    def encode_state(self, obs: Dict) -> np.ndarray:
        """
        Encode COMPLETE belief state for DRQN (142 features)
        
        This passes ALL world knowledge to the neural network!
        """
        state = np.zeros(142, dtype=np.float32)
        
        r, c = self.current_pos
        
        # ===== POSITION (0-1) =====
        state[0] = r / 3.0
        state[1] = c / 3.0
        
        # ===== DIRECTION one-hot (2-5) =====
        state[2 + self.current_dir] = 1.0
        
        # ===== CURRENT PERCEPTS (6-9) =====
        state[6] = float(obs.get('breeze', False))
        state[7] = float(obs.get('stench', False))
        state[8] = float(obs.get('glitter', False))
        state[9] = float(obs.get('scream', False))
        
        # ===== AGENT STATE (10-13) =====
        state[10] = float(self.has_arrow)
        state[11] = float(self.has_gold)
        state[12] = float(self.wumpus_dead)
        state[13] = float(self.is_looping())
        
        # ===== WORLD MODEL GRIDS (14-141) =====
        # Each grid is 16 values (4x4 flattened)
        
        # Visited cells (14-29)
        state[14:30] = self.visited.flatten()
        
        # Safe cells (30-45)
        state[30:46] = self.safe.flatten()
        
        # Breeze history (46-61)
        state[46:62] = self.breeze_sensed.flatten()
        
        # Stench history (62-77)
        state[62:78] = self.stench_sensed.flatten()
        
        # Pit POSSIBLE (78-93) - SEPARATE!
        state[78:94] = self.pit_possible.flatten()
        
        # Pit CONFIRMED (94-109) - SEPARATE!
        state[94:110] = self.pit_confirmed.flatten()
        
        # Wumpus POSSIBLE (110-125) - SEPARATE!
        state[110:126] = self.wumpus_possible.flatten()
        
        # Wumpus CONFIRMED (126-141) - SEPARATE!
        state[126:142] = self.wumpus_confirmed.flatten()
        
        return state
    
    def print_world_model(self):
        """Print current world model for debugging"""
        print("\n" + "="*50)
        print("CURRENT WORLD MODEL")
        print("="*50)
        
        print(f"\nAgent at: {self.current_pos}, facing: {['UP','DOWN','LEFT','RIGHT'][self.current_dir]}")
        print(f"Has arrow: {self.has_arrow}, Has gold: {self.has_gold}, Wumpus dead: {self.wumpus_dead}")
        
        print("\nVisited:")
        print(self.visited)
        
        print("\nSafe:")
        print(self.safe)
        
        print("\nPit Possible:")
        print(self.pit_possible)
        
        print("\nPit Confirmed:")
        print(self.pit_confirmed)
        
        print("\nWumpus Possible:")
        print(self.wumpus_possible)
        
        print("\nWumpus Confirmed:")
        print(self.wumpus_confirmed)
        
        print("\nFrontier:")
        for cell, risk, score in self.get_frontier():
            print(f"  {cell}: {risk} (danger={score:.1f})")
        
        print("="*50)


# =============================================================================
# DRQN NETWORK (updated for 142 features)
# =============================================================================

class CriticalDRQN(nn.Module):
    """
    Dueling DRQN that receives COMPLETE belief state
    """
    
    def __init__(self, state_size=142, action_size=22, hidden_size=256):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.action_size = action_size
        
        # Feature extraction (larger first layer for more features)
        self.fc1 = nn.Linear(state_size, 256)
        self.ln1 = nn.LayerNorm(256)
        self.fc2 = nn.Linear(256, 256)
        self.ln2 = nn.LayerNorm(256)
        
        # LSTM
        self.lstm = nn.LSTM(256, hidden_size, num_layers=2, batch_first=True, dropout=0.1)
        
        # Dueling heads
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
# EPISODE REPLAY MEMORY
# =============================================================================

class EpisodeReplayMemory:
    """Episode-based replay with burn-in support"""
    
    def __init__(self, capacity=5000):
        self.memory = deque(maxlen=capacity)
    
    def push(self, episode: List[Dict]):
        if len(episode) > 0:
            self.memory.append(episode)
    
    def sample(self, batch_size: int, sequence_length: int = 16, burn_in: int = 8):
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
# MACRO ACTION EXECUTOR
# =============================================================================

class MacroActionExecutor:
    """Convert macro actions to primitive actions"""
    
    def execute(self, macro_action: int, belief: CompleteBeliefState,
                rule_agent: AgentFunction) -> int:
        pos = belief.current_pos
        direction = rule_agent.agent_state.orientation
        
        if macro_action < 16:
            # Move to specific cell
            target = (macro_action // 4, macro_action % 4)
            return self._move_toward(pos, target, direction)
        
        elif macro_action == MacroAction.TAKE_RISK_LOWEST:
            frontier = belief.get_frontier()
            risky = [f for f in frontier if f[1] == 'possible_danger']
            if risky:
                risky.sort(key=lambda x: x[2])  # Sort by danger score
                return self._move_toward(pos, risky[0][0], direction)
            # Fallback to any frontier
            if frontier:
                frontier.sort(key=lambda x: x[2])
                return self._move_toward(pos, frontier[0][0], direction)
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
                    if belief.visited[r, c] == 0 and belief.safe[r, c] == 1:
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
        
        # Determine needed direction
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
        
        # Need to turn
        order = [Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT]
        curr_idx = order.index(current_dir)
        targ_idx = order.index(needed)
        diff = (targ_idx - curr_idx) % 4
        
        return Action.TURN_RIGHT if diff == 1 else Action.TURN_LEFT


# =============================================================================
# DECISION CLASSIFIER
# =============================================================================

class DecisionClassifier:
    """Classifies decisions into EASY (rule-based) or HARD (DRQN)"""
    
    @staticmethod
    def classify(rule_action: int, belief: CompleteBeliefState) -> Tuple[str, Dict]:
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
# HYBRID AGENT WITH COMPLETE BELIEF STATE
# =============================================================================

class HybridAgentComplete:
    """
    Hybrid agent that passes COMPLETE world model to DRQN
    
    The DRQN receives 142 features including:
    - All 8 belief grids (visited, safe, breeze, stench, pit_possible, 
      pit_confirmed, wumpus_possible, wumpus_confirmed)
    - Current position, direction, percepts
    - Agent state (arrow, gold, wumpus_dead, looping)
    """
    
    def __init__(self, drqn_model_path: Optional[str] = None, use_drqn: bool = True):
        self.rule_agent = AgentFunction()
        self.belief = CompleteBeliefState()
        self.drqn = CriticalDRQN(state_size=142, action_size=MacroAction.NUM_ACTIONS)
        self.drqn_hidden = None
        self.use_drqn = use_drqn
        self.macro_executor = MacroActionExecutor()
        
        if drqn_model_path:
            self.load_drqn(drqn_model_path)
        
        self.stats = {'total': 0, 'easy': 0, 'hard': 0, 'categories': {}}
        self.epsilon = 0.0
        self.training = False
    
    def reset(self):
        """Reset for new episode"""
        self.rule_agent = AgentFunction()
        self.belief.reset()
        self.drqn_hidden = None
    
    def process(self, percept) -> int:
        """Main decision function"""
        # Extract observation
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
        
        # Get rule-based action
        rule_action = self.rule_agent.process(percept)
        
        # Update belief state with ALL information
        pos = self.rule_agent.agent_state.position
        direction = self._dir_to_int(self.rule_agent.agent_state.orientation)
        self.belief.update(pos, direction, obs,
                          self.rule_agent.agent_state.has_arrow, False)
        
        # Classify decision
        category, info = DecisionClassifier.classify(rule_action, self.belief)
        
        # Stats
        self.stats['total'] += 1
        self.stats['categories'][category] = self.stats['categories'].get(category, 0) + 1
        
        # Route decision
        if category in ['GRAB', 'SAFE_MOVE', 'SHOOT_WUMPUS']:
            self.stats['easy'] += 1
            return rule_action
        else:
            self.stats['hard'] += 1
            if self.use_drqn:
                return self._drqn_decision(obs, info, rule_action)
            return rule_action
    
    def _drqn_decision(self, obs: Dict, info: Dict, fallback: int) -> int:
        """Use DRQN for hard decisions"""
        # Encode COMPLETE belief state
        state = self.belief.encode_state(obs)
        
        with torch.no_grad():
            q, self.drqn_hidden = self.drqn(
                torch.FloatTensor(state).unsqueeze(0), 
                self.drqn_hidden
            )
            q = self._mask_actions(q.squeeze(), info)
            
            if self.training and random.random() < self.epsilon:
                valid = (q > -float('inf')).nonzero().squeeze(-1)
                if len(valid.shape) == 0:
                    valid = valid.unsqueeze(0)
                if len(valid) > 0:
                    action = valid[random.randint(0, len(valid)-1)].item()
                else:
                    action = MacroAction.BACKTRACK_ONE_STEP
            else:
                action = q.argmax().item()
        
        primitive = self.macro_executor.execute(action, self.belief, self.rule_agent)
        return primitive if primitive != Action.NO_OP else fallback
    
    def _mask_actions(self, q: torch.Tensor, info: Dict) -> torch.Tensor:
        """Mask invalid actions"""
        q = q.clone()
        frontier = set(f[0] for f in info['frontier'])
        danger = set(f[0] for f in info['frontier'] if f[1] == 'confirmed_danger')
        
        for i in range(16):
            r, c = i // 4, i % 4
            # Mask confirmed danger
            if (r, c) in danger:
                q[i] = -float('inf')
            # Mask unreachable
            if self.belief.visited[r, c] == 0 and (r, c) not in frontier:
                q[i] = -float('inf')
            # Mask already visited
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
            print(f"✓ Loaded DRQN from {path}")
        except Exception as e:
            print(f"✗ Error loading: {e}")
    
    def save_drqn(self, path: str):
        torch.save({'drqn': self.drqn.state_dict()}, path)
        print(f"✓ Saved DRQN to {path}")
    
    def print_stats(self):
        total = self.stats['total']
        if total == 0:
            return
        print(f"\n{'='*60}")
        print("HYBRID AGENT STATISTICS")
        print(f"{'='*60}")
        print(f"Total: {total}")
        print(f"  Easy (Rule): {self.stats['easy']} ({self.stats['easy']/total*100:.1f}%)")
        print(f"  Hard (DRQN): {self.stats['hard']} ({self.stats['hard']/total*100:.1f}%)")
        print(f"\nCategories:")
        for cat, count in sorted(self.stats['categories'].items()):
            agent = "Rule" if cat in ['GRAB', 'SAFE_MOVE', 'SHOOT_WUMPUS'] else "DRQN"
            print(f"  {cat:20s}: {count:4d} ({count/total*100:5.1f}%) -> {agent}")


# =============================================================================
# TRAINER
# =============================================================================

class CompleteTrainer:
    """Trainer with complete belief state"""
    
    def __init__(self):
        self.agent = HybridAgentComplete(use_drqn=True)
        self.agent.training = True
        
        self.target_net = CriticalDRQN(state_size=142, action_size=MacroAction.NUM_ACTIONS)
        self.target_net.load_state_dict(self.agent.drqn.state_dict())
        
        self.optimizer = optim.Adam(self.agent.drqn.parameters(), lr=0.0005)
        self.criterion = nn.SmoothL1Loss()
        self.memory = EpisodeReplayMemory(capacity=5000)
        
        self.batch_size = 32
        self.gamma = 0.99
        self.sequence_length = 16
        self.burn_in = 8
        
        self.agent.epsilon = 1.0
        self.epsilon_min = 0.1
        self.epsilon_decay = 0.998
        
        self.best_win_rate = 0.0
    
    def train(self, num_episodes=2000, save_path='hybrid_complete_drqn.pth'):
        print("="*70)
        print("TRAINING WITH COMPLETE BELIEF STATE (142 features)")
        print("="*70)
        print("\nState includes SEPARATE grids for:")
        print("  - Pit POSSIBLE (16)")
        print("  - Pit CONFIRMED (16)")
        print("  - Wumpus POSSIBLE (16)")
        print("  - Wumpus CONFIRMED (16)")
        print("="*70 + "\n")
        
        scores = []
        wins = 0
        
        for ep in range(num_episodes):
            env = WumpusWorld()
            obs = env.reset()
            self.agent.reset()
            
            episode_memory = []
            
            while not env.done and env.steps < env.max_steps:
                percept = TransferPercept(obs)
                
                # Get rule action and update belief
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
                
                # Encode state BEFORE action
                state = self.agent.belief.encode_state(temp_obs)
                
                # Classify and act
                category, info = DecisionClassifier.classify(rule_action, self.agent.belief)
                is_hard = category in ['NO_SAFE_FRONTIER', 'LOOP_DETECTED', 'STUCK', 'UNCERTAIN']
                
                if is_hard:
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
                    action = -1
                    obs, reward, done = env.step(rule_action)
                
                # Store transition
                next_obs = {
                    'breeze': obs.get('breeze', False),
                    'stench': obs.get('stench', False),
                    'glitter': obs.get('glitter', False),
                    'scream': obs.get('scream', False)
                }
                self.agent.belief.update(env.agent_pos, env.agent_dir, next_obs,
                                        env.has_arrow, env.has_gold)
                next_state = self.agent.belief.encode_state(next_obs)
                
                episode_memory.append({
                    'state': state,
                    'action': action,
                    'reward': reward / 100.0,
                    'next_state': next_state,
                    'done': done,
                    'is_hard': is_hard
                })
            
            self.memory.push(episode_memory)
            
            # Train
            self._train_step()
            
            if ep % 10 == 0:
                self.target_net.load_state_dict(self.agent.drqn.state_dict())
            
            self.agent.epsilon = max(self.epsilon_min, self.agent.epsilon * self.epsilon_decay)
            
            scores.append(env.score)
            if env.has_gold and env.agent_pos == [3, 0]:
                wins += 1
            
            if (ep + 1) % 100 == 0:
                win_rate = wins / (ep + 1) * 100
                avg = np.mean(scores[-100:])
                print(f"Ep {ep+1}/{num_episodes} | Win: {win_rate:.1f}% | Avg: {avg:.1f} | ε: {self.agent.epsilon:.3f}")
                
                if win_rate > self.best_win_rate:
                    self.best_win_rate = win_rate
                    self.agent.save_drqn(save_path)
        
        print(f"\nDone! Best win rate: {self.best_win_rate:.1f}%")
        self.agent.save_drqn(save_path)
        return scores
    
    def _train_step(self) -> float:
        if len(self.memory) < self.batch_size:
            return 0.0
        
        burn_seqs, train_seqs = self.memory.sample(self.batch_size, self.sequence_length, self.burn_in)
        
        total_loss = 0.0
        count = 0
        
        for burn_seq, train_seq in zip(burn_seqs, train_seqs):
            # Build hidden from burn-in
            with torch.no_grad():
                burn_states = torch.FloatTensor(np.array([s['state'] for s in burn_seq])).unsqueeze(0)
                _, hidden = self.agent.drqn(burn_states, None)
            hidden = (hidden[0].detach(), hidden[1].detach())
            
            # Only train on hard transitions
            hard_idx = [i for i, s in enumerate(train_seq) if s['is_hard'] and s['action'] >= 0]
            if len(hard_idx) == 0:
                continue
            
            states = torch.FloatTensor(np.array([train_seq[i]['state'] for i in hard_idx])).unsqueeze(0)
            actions = torch.LongTensor([train_seq[i]['action'] for i in hard_idx])
            rewards = torch.FloatTensor([train_seq[i]['reward'] for i in hard_idx])
            next_states = torch.FloatTensor(np.array([train_seq[i]['next_state'] for i in hard_idx])).unsqueeze(0)
            dones = torch.FloatTensor([float(train_seq[i]['done']) for i in hard_idx])
            
            q_values, _ = self.agent.drqn(states, hidden)
            q_values = q_values.squeeze(0)
            state_action_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
            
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
    print("TESTING HYBRID AGENT WITH COMPLETE BELIEF STATE")
    print(f"{'='*60}")
    
    agent = HybridAgentComplete(drqn_model_path=model_path, use_drqn=bool(model_path))
    
    wins, timeouts, deaths = 0, 0, 0
    scores = []
    
    for ep in range(num_episodes):
        env = WumpusWorld()
        obs = env.reset()
        agent.reset()
        
        if verbose and ep < 2:
            print(f"\n--- Episode {ep+1} ---")
            print(f"Wumpus: {env.wumpus_pos}, Pits: {env.pit_positions}, Gold: {env.gold_pos}")
        
        while not env.done and env.steps < env.max_steps:
            percept = TransferPercept(obs)
            action = agent.process(percept)
            
            if verbose and ep < 2:
                names = {1: 'FWD', 2: 'RIGHT', 3: 'LEFT', 4: 'GRAB', 5: 'SHOOT', 6: 'NOOP'}
                print(f"  Step {env.steps}: pos={env.agent_pos} -> {names.get(action, action)}")
            
            obs, _, _ = env.step(action)
        
        if verbose and ep < 2:
            agent.belief.print_world_model()
        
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
    
    agent.print_stats()


def main():
    import sys
    
    if len(sys.argv) < 2:
        test(500, verbose=True)
        return
    
    cmd = sys.argv[1]
    
    if cmd == 'train':
        episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
        trainer = CompleteTrainer()
        trainer.train(num_episodes=episodes)
    
    elif cmd == 'test':
        episodes = int(sys.argv[2]) if len(sys.argv) > 2 else 500
        model = sys.argv[3] if len(sys.argv) > 3 else None
        test(episodes, model, verbose=True)
    
    elif cmd == 'debug':
        # Run one episode with full debug output
        agent = HybridAgentComplete(use_drqn=False)
        env = WumpusWorld(seed=42)
        obs = env.reset()
        
        print(f"Wumpus: {env.wumpus_pos}, Pits: {env.pit_positions}, Gold: {env.gold_pos}")
        
        for step in range(20):
            if env.done:
                break
            
            percept = TransferPercept(obs)
            action = agent.process(percept)
            
            print(f"\nStep {step+1}:")
            agent.belief.print_world_model()
            
            names = {1: 'FWD', 2: 'RIGHT', 3: 'LEFT', 4: 'GRAB', 5: 'SHOOT', 6: 'NOOP'}
            print(f"Action: {names.get(action, action)}")
            
            obs, reward, done = env.step(action)
            print(f"Reward: {reward}, Done: {done}")


if __name__ == "__main__":
    main()