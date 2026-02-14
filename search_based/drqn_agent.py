"""
Improved DRQN Agent for Wumpus World

This file contains all the fixes identified in the analysis:
1. Enhanced state encoding with spatial memory (76 features)
2. Huber loss instead of MSE
3. Double DQN for reduced overestimation
4. Burn-in for LSTM hidden state
5. Rolling average for best model selection
6. Reward scaling
7. Dueling architecture

To train:
    python drqn_improved.py train --episodes 3000
    
To evaluate:
    python drqn_improved.py eval --model drqn_improved_best.pth
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from collections import deque
import random
import argparse
from wumpus_world import WumpusWorld


# =============================================================================
# IMPROVED STATE ENCODER (76 features with spatial memory)
# =============================================================================

class ImprovedStateEncoder:
    """
    Enhanced state encoding with spatial memory
    
    Features (76 total):
    - Position (2): normalized x, y
    - Direction (4): one-hot UP, DOWN, LEFT, RIGHT
    - Current percepts (4): breeze, stench, glitter, scream
    - Agent state (2): has_arrow, has_gold
    - Visited cells (16): binary grid
    - Breeze history (16): WHERE we sensed breeze
    - Stench history (16): WHERE we sensed stench  
    - Safe cells (16): cells confirmed safe
    """
    
    def __init__(self):
        self.grid_size = 4
        self.state_size = 76
        self.reset()
        
    def reset(self):
        """Reset spatial memory for new episode"""
        self.breeze_history = np.zeros((4, 4), dtype=np.float32)
        self.stench_history = np.zeros((4, 4), dtype=np.float32)
        self.safe_cells = np.zeros((4, 4), dtype=np.float32)
        self.visited = np.zeros((4, 4), dtype=np.float32)
        # Starting position is safe
        self.safe_cells[3, 0] = 1.0
        self.visited[3, 0] = 1.0
        
    def update(self, obs, agent_pos):
        """Update spatial memory based on current observation"""
        r, c = agent_pos
        self.visited[r, c] = 1.0
        self.safe_cells[r, c] = 1.0  # We're alive, so it's safe
        
        if obs['breeze']:
            self.breeze_history[r, c] = 1.0
        if obs['stench']:
            self.stench_history[r, c] = 1.0
        if obs['scream']:
            # Wumpus is dead - we could clear stench concerns here
            pass
    
    def encode(self, obs, agent_pos, agent_dir, has_arrow, has_gold):
        """Encode full state with spatial memory"""
        state = np.zeros(self.state_size, dtype=np.float32)
        
        # Position (0-1): normalized
        state[0] = agent_pos[0] / 3.0
        state[1] = agent_pos[1] / 3.0
        
        # Direction (2-5): one-hot
        state[2 + agent_dir] = 1.0
        
        # Current percepts (6-9)
        state[6] = float(obs['breeze'])
        state[7] = float(obs['stench'])
        state[8] = float(obs['glitter'])
        state[9] = float(obs['scream'])
        
        # Agent state (10-11)
        state[10] = float(has_arrow)
        state[11] = float(has_gold)
        
        # Visited cells (12-27)
        state[12:28] = self.visited.flatten()
        
        # Breeze history (28-43)
        state[28:44] = self.breeze_history.flatten()
        
        # Stench history (44-59)
        state[44:60] = self.stench_history.flatten()
        
        # Safe cells (60-75)
        state[60:76] = self.safe_cells.flatten()
        
        return state


# =============================================================================
# IMPROVED DRQN NETWORK (Dueling Architecture + LayerNorm)
# =============================================================================

class ImprovedDRQN(nn.Module):
    """
    Improved DRQN with:
    - Larger hidden size (256)
    - Layer normalization for stability
    - Dueling architecture (separate value and advantage streams)
    """
    
    def __init__(self, state_size=76, action_size=7, hidden_size=256, lstm_layers=2):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.lstm_layers = lstm_layers
        self.action_size = action_size
        
        # Feature extraction with LayerNorm
        self.fc1 = nn.Linear(state_size, 128)
        self.ln1 = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 256)
        self.ln2 = nn.LayerNorm(256)
        
        # LSTM with dropout
        self.lstm = nn.LSTM(
            256, hidden_size, lstm_layers, 
            batch_first=True, dropout=0.1
        )
        
        # Dueling streams
        # Value stream: estimates V(s)
        self.value_fc = nn.Linear(hidden_size, 64)
        self.value = nn.Linear(64, 1)
        
        # Advantage stream: estimates A(s, a)
        self.adv_fc = nn.Linear(hidden_size, 64)
        self.advantage = nn.Linear(64, action_size)
        
    def forward(self, x, hidden=None):
        """
        Forward pass
        Args:
            x: (batch, seq_len, state_size) or (batch, state_size)
            hidden: LSTM hidden state tuple
        Returns:
            q_values: (batch, seq_len, action_size)
            hidden: updated LSTM hidden state
        """
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
            
        batch_size, seq_len, _ = x.shape
        
        # Feature extraction
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        
        # LSTM
        if hidden is None:
            hidden = self.init_hidden(batch_size, x.device)
        lstm_out, hidden = self.lstm(x, hidden)
        
        # Dueling output
        lstm_flat = lstm_out.reshape(-1, self.hidden_size)
        
        value = F.relu(self.value_fc(lstm_flat))
        value = self.value(value)  # (batch*seq, 1)
        
        adv = F.relu(self.adv_fc(lstm_flat))
        adv = self.advantage(adv)  # (batch*seq, action_size)
        
        # Combine: Q(s,a) = V(s) + (A(s,a) - mean(A))
        q_values = value + (adv - adv.mean(dim=1, keepdim=True))
        q_values = q_values.reshape(batch_size, seq_len, self.action_size)
        
        return q_values, hidden
    
    def init_hidden(self, batch_size, device='cpu'):
        """Initialize LSTM hidden state"""
        h0 = torch.zeros(self.lstm_layers, batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(self.lstm_layers, batch_size, self.hidden_size, device=device)
        return (h0, c0)


# =============================================================================
# IMPROVED REPLAY MEMORY (with burn-in support)
# =============================================================================

class ImprovedReplayMemory:
    """Episode replay buffer with burn-in support"""
    
    def __init__(self, capacity=5000):
        self.memory = deque(maxlen=capacity)
        
    def push(self, episode):
        """Store complete episode"""
        if len(episode) > 0:
            self.memory.append(episode)
    
    def sample(self, batch_size, sequence_length=16, burn_in=8):
        """
        Sample sequences with burn-in
        
        Returns:
            burn_in_seqs: sequences for building hidden state (no gradient)
            train_seqs: sequences for computing loss (with gradient)
        """
        episodes = random.sample(list(self.memory), min(batch_size, len(self.memory)))
        
        burn_in_seqs = []
        train_seqs = []
        
        total_len = burn_in + sequence_length
        
        for episode in episodes:
            if len(episode) >= total_len:
                # Random starting point
                start = random.randint(0, len(episode) - total_len)
                full_seq = episode[start:start + total_len]
            else:
                # Pad with final state
                full_seq = episode + [episode[-1]] * (total_len - len(episode))
            
            burn_in_seqs.append(full_seq[:burn_in])
            train_seqs.append(full_seq[burn_in:])
            
        return burn_in_seqs, train_seqs
    
    def __len__(self):
        return len(self.memory)


# =============================================================================
# IMPROVED DRQN AGENT
# =============================================================================

class ImprovedDRQNAgent:
    """
    Improved DRQN Agent with all fixes:
    - Enhanced state encoding
    - Huber loss
    - Double DQN
    - Burn-in
    - Rolling average model selection
    """
    
    def __init__(self, state_size=76, action_size=7):
        self.state_size = state_size
        self.action_size = action_size
        
        # Hyperparameters
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.05  # Higher min for more exploration
        self.epsilon_decay = 0.997  # Slower decay
        self.learning_rate = 0.0005  # Lower LR for stability
        self.batch_size = 32
        self.sequence_length = 16  # Longer sequences
        self.burn_in = 8  # Burn-in steps
        
        # Networks
        self.policy_net = ImprovedDRQN(state_size, action_size)
        self.target_net = ImprovedDRQN(state_size, action_size)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer with Huber loss (SmoothL1)
        self.optimizer = optim.Adam(
            self.policy_net.parameters(), 
            lr=self.learning_rate
        )
        self.criterion = nn.SmoothL1Loss()  # Huber loss!
        
        # Memory
        self.memory = ImprovedReplayMemory(capacity=5000)
        
        # State encoder
        self.encoder = ImprovedStateEncoder()
        
        # LSTM hidden state
        self.hidden = None
        
        # For rolling average model selection
        self.recent_scores = deque(maxlen=100)
        self.best_avg_score = -float('inf')
        self.best_win_rate = 0.0
        
    def reset_episode(self):
        """Reset for new episode"""
        self.encoder.reset()
        self.hidden = None
        
    def select_action(self, state, training=True):
        """Epsilon-greedy action selection"""
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values, self.hidden = self.policy_net(state_tensor, self.hidden)
            return q_values.argmax().item()
    
    def train_step(self):
        """
        Train with:
        - Burn-in for LSTM
        - Double DQN targets
        - Reward scaling
        """
        if len(self.memory) < self.batch_size:
            return 0.0
        
        # Sample with burn-in
        burn_in_seqs, train_seqs = self.memory.sample(
            self.batch_size, 
            self.sequence_length, 
            self.burn_in
        )
        
        total_loss = 0.0
        
        for burn_in_seq, train_seq in zip(burn_in_seqs, train_seqs):
            # Build hidden state from burn-in (no gradient)
            with torch.no_grad():
                burn_states = torch.FloatTensor(
                    np.array([s['state'] for s in burn_in_seq])
                ).unsqueeze(0)
                _, hidden = self.policy_net(burn_states, None)
            
            # Detach hidden state
            hidden = (hidden[0].detach(), hidden[1].detach())
            
            # Prepare training data
            states = torch.FloatTensor(
                np.array([s['state'] for s in train_seq])
            ).unsqueeze(0)
            actions = torch.LongTensor([s['action'] for s in train_seq])
            rewards = torch.FloatTensor([s['reward'] for s in train_seq])
            next_states = torch.FloatTensor(
                np.array([s['next_state'] for s in train_seq])
            ).unsqueeze(0)
            dones = torch.FloatTensor([float(s['done']) for s in train_seq])
            
            # Scale rewards to reduce gradient magnitude
            rewards = rewards / 100.0
            
            # Forward pass
            q_values, _ = self.policy_net(states, hidden)
            q_values = q_values.squeeze(0)
            state_action_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
            
            # Double DQN: policy net selects action, target net evaluates
            with torch.no_grad():
                # Policy net selects best action
                next_q_policy, _ = self.policy_net(next_states, hidden)
                next_q_policy = next_q_policy.squeeze(0)
                best_actions = next_q_policy.argmax(dim=1)
                
                # Target net evaluates selected action
                next_q_target, _ = self.target_net(next_states, hidden)
                next_q_target = next_q_target.squeeze(0)
                next_q_values = next_q_target.gather(
                    1, best_actions.unsqueeze(1)
                ).squeeze(1)
                
                # Target Q-values
                target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
            
            # Compute loss (Huber)
            loss = self.criterion(state_action_values, target_q_values)
            
            # Optimize
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            
        return total_loss / len(train_seqs)
    
    def update_target_network(self):
        """Soft update or hard update of target network"""
        self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def should_save_best(self, score):
        """Check if we should save based on rolling average"""
        self.recent_scores.append(score)
        
        if len(self.recent_scores) >= 50:
            avg = np.mean(self.recent_scores)
            if avg > self.best_avg_score:
                self.best_avg_score = avg
                return True
        return False
    
    def save(self, filepath):
        """Save model checkpoint"""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'best_avg_score': self.best_avg_score,
            'best_win_rate': self.best_win_rate
        }, filepath)
        
    def load(self, filepath):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location='cpu')
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint.get('epsilon', 0.0)
        self.best_avg_score = checkpoint.get('best_avg_score', -float('inf'))
        self.best_win_rate = checkpoint.get('best_win_rate', 0.0)


# =============================================================================
# TRAINER
# =============================================================================

class ImprovedTrainer:
    """Trainer with all improvements"""
    
    def __init__(self):
        self.agent = ImprovedDRQNAgent()
        
    def train(self, num_episodes=3000, eval_every=200, save_dir='.'):
        """Train improved DRQN"""
        print("=" * 70)
        print("IMPROVED DRQN TRAINING")
        print("=" * 70)
        print("\nImprovements applied:")
        print("  ✓ Enhanced state encoding (76 features with spatial memory)")
        print("  ✓ Huber loss instead of MSE")
        print("  ✓ Double DQN")
        print("  ✓ Burn-in for LSTM (8 steps)")
        print("  ✓ Longer sequences (16 steps)")
        print("  ✓ Rolling average for best model selection")
        print("  ✓ Reward scaling")
        print("  ✓ Dueling architecture")
        print("=" * 70 + "\n")
        
        scores = []
        losses = []
        
        for episode in range(num_episodes):
            env = WumpusWorld()
            obs = env.reset()
            
            self.agent.reset_episode()
            episode_memory = []
            
            # Update spatial memory and encode initial state
            self.agent.encoder.update(obs, env.agent_pos)
            state = self.agent.encoder.encode(
                obs, env.agent_pos, env.agent_dir,
                env.has_arrow, env.has_gold
            )
            
            total_reward = 0
            
            while not env.done and env.steps < env.max_steps:
                # Select action
                action = self.agent.select_action(state, training=True)
                
                # Execute action
                obs, reward, done = env.step(action)
                
                # Update spatial memory and encode next state
                self.agent.encoder.update(obs, env.agent_pos)
                next_state = self.agent.encoder.encode(
                    obs, env.agent_pos, env.agent_dir,
                    env.has_arrow, env.has_gold
                )
                
                # Store transition
                episode_memory.append({
                    'state': state,
                    'action': action,
                    'reward': reward,
                    'next_state': next_state,
                    'done': done
                })
                
                state = next_state
                total_reward += reward
            
            # Store episode in replay memory
            self.agent.memory.push(episode_memory)
            
            # Train
            loss = self.agent.train_step()
            
            # Update target network
            if episode % 10 == 0:
                self.agent.update_target_network()
            
            # Track statistics
            scores.append(env.score)
            losses.append(loss)
            
            # Save best model based on rolling average
            if self.agent.should_save_best(env.score):
                self.agent.save(f'{save_dir}/drqn_improved_best.pth')
            
            # Progress report
            if (episode + 1) % 100 == 0:
                avg_score = np.mean(scores[-100:])
                avg_loss = np.mean([l for l in losses[-100:] if l > 0]) if any(l > 0 for l in losses[-100:]) else 0
                print(f"Episode {episode+1:4d}/{num_episodes} | "
                      f"Avg Score: {avg_score:7.1f} | "
                      f"Avg Loss: {avg_loss:8.2f} | "
                      f"Epsilon: {self.agent.epsilon:.3f} | "
                      f"Best Avg: {self.agent.best_avg_score:7.1f}")
            
            # Periodic evaluation
            if (episode + 1) % eval_every == 0 and episode > 200:
                win_rate = self.evaluate(50)
                print(f"  → Evaluation Win Rate: {win_rate:.1f}%")
                
                # Save best by win rate
                if win_rate > self.agent.best_win_rate:
                    self.agent.best_win_rate = win_rate
                    self.agent.save(f'{save_dir}/drqn_improved_best_winrate.pth')
                    print(f"  → New best win rate model saved!")
            
            # Periodic checkpoint
            if (episode + 1) % 500 == 0:
                self.agent.save(f'{save_dir}/drqn_improved_ep{episode+1}.pth')
        
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE")
        print("=" * 70)
        print(f"Best average score: {self.agent.best_avg_score:.1f}")
        print(f"Best win rate: {self.agent.best_win_rate:.1f}%")
        
        return scores, losses
    
    def evaluate(self, num_episodes=100, verbose=False):
        """Evaluate current policy"""
        old_epsilon = self.agent.epsilon
        self.agent.epsilon = 0.0
        
        wins = 0
        total_score = 0
        gold_found = 0
        
        for ep in range(num_episodes):
            env = WumpusWorld()
            obs = env.reset()
            
            self.agent.reset_episode()
            self.agent.encoder.update(obs, env.agent_pos)
            state = self.agent.encoder.encode(
                obs, env.agent_pos, env.agent_dir,
                env.has_arrow, env.has_gold
            )
            
            while not env.done and env.steps < env.max_steps:
                action = self.agent.select_action(state, training=False)
                obs, _, _ = env.step(action)
                
                self.agent.encoder.update(obs, env.agent_pos)
                state = self.agent.encoder.encode(
                    obs, env.agent_pos, env.agent_dir,
                    env.has_arrow, env.has_gold
                )
            
            total_score += env.score
            if env.has_gold and env.agent_pos == [3, 0]:
                wins += 1
            if env.has_gold:
                gold_found += 1
        
        self.agent.epsilon = old_epsilon
        
        win_rate = wins / num_episodes * 100
        
        if verbose:
            print(f"\nEvaluation Results ({num_episodes} episodes):")
            print(f"  Win Rate:       {win_rate:.1f}%")
            print(f"  Average Score:  {total_score / num_episodes:.1f}")
            print(f"  Gold Found:     {gold_found / num_episodes * 100:.1f}%")
        
        return win_rate


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Improved DRQN for Wumpus World')
    parser.add_argument('mode', choices=['train', 'eval'], help='Mode: train or eval')
    parser.add_argument('--episodes', type=int, default=3000, help='Training episodes')
    parser.add_argument('--model', type=str, default='drqn_improved_best.pth', help='Model path for eval')
    parser.add_argument('--eval-episodes', type=int, default=100, help='Evaluation episodes')
    
    args = parser.parse_args()
    
    trainer = ImprovedTrainer()
    
    if args.mode == 'train':
        trainer.train(num_episodes=args.episodes)
        
        # Final evaluation
        print("\n" + "=" * 70)
        print("FINAL EVALUATION")
        print("=" * 70)
        trainer.agent.load('drqn_improved_best_winrate.pth')
        trainer.evaluate(args.eval_episodes, verbose=True)
        
    elif args.mode == 'eval':
        print(f"Loading model from {args.model}...")
        trainer.agent.load(args.model)
        trainer.evaluate(args.eval_episodes, verbose=True)


if __name__ == "__main__":
    main()