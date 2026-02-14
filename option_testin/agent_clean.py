"""
Clean Agent: No MAML, No Few-Shot, No Options
Just direct RL with belief tracking
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
from typing import Tuple


class StateEmbedding(nn.Module):
    """Convert belief state to embedding"""
    def __init__(self, grid_size=4, embedding_dim=128):
        super().__init__()
        
        # CNN for spatial patterns
        self.conv1 = nn.Conv2d(8, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        
        # Dense layers
        self.fc1 = nn.Linear(64 * grid_size * grid_size, 256)
        self.fc2 = nn.Linear(256, embedding_dim)
    
    def forward(self, x):
        """x: (batch, 8, 4, 4) -> (batch, 128)"""
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        
        return x


class PolicyNetwork(nn.Module):
    """Policy: embedding -> action probabilities"""
    def __init__(self, embedding_dim=128, n_actions=7):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, n_actions)
        )
    
    def forward(self, embedding):
        """embedding: (batch, 128) -> (batch, 7)"""
        return self.network(embedding)


class ValueNetwork(nn.Module):
    """Value function for variance reduction"""
    def __init__(self, embedding_dim=128):
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    
    def forward(self, embedding):
        """embedding: (batch, 128) -> (batch,)"""
        return self.network(embedding).squeeze(-1)


class CleanAgent:
    """
    Simple agent with just:
    - State Manager (belief tracking)
    - Embedding Network
    - Policy Network
    - Value Network (optional)
    """
    
    def __init__(self, grid_size=4, embedding_dim=128, use_value=True):
        self.grid_size = grid_size
        self.embedding_dim = embedding_dim
        self.use_value = use_value
        
        # Import here to avoid circular dependency
        from state_manager_fixed import StateManager
        
        # Components
        self.state_manager = StateManager(grid_size)
        self.embedding_net = StateEmbedding(grid_size, embedding_dim)
        self.policy_net = PolicyNetwork(embedding_dim, n_actions=7)
        
        if use_value:
            self.value_net = ValueNetwork(embedding_dim)
        
        # Optimizers
        self.optimizer_emb = torch.optim.Adam(self.embedding_net.parameters(), lr=3e-4)
        self.optimizer_pol = torch.optim.Adam(self.policy_net.parameters(), lr=3e-4)
        
        if use_value:
            self.optimizer_val = torch.optim.Adam(self.value_net.parameters(), lr=3e-4)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize with small weights"""
        for module in [self.embedding_net, self.policy_net]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.5)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.Conv2d):
                    nn.init.xavier_uniform_(m.weight, gain=0.5)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
    
    def get_action_mask(self) -> torch.Tensor:
        """Get mask of valid actions"""
        mask = torch.ones(7, dtype=torch.bool)
        
        # Check movement actions
        for action in range(4):
            is_valid, risk_score, _ = self.state_manager.validate_action(action)
            if not is_valid or risk_score > 0.85:
                mask[action] = False
        
        # GRAB, SHOOT, NO_OP always valid
        
        # Ensure at least one valid action
        if not mask.any():
            mask[6] = True  # NO_OP
        
        return mask
    
    def select_action(self, state_tensor: torch.Tensor, mask: torch.Tensor, 
                     training: bool = True) -> Tuple[int, torch.Tensor]:
        """
        Select action using masked policy
        
        Returns:
            action: int
            log_prob: tensor (for training)
        """
        # Forward pass
        embedding = self.embedding_net(state_tensor.unsqueeze(0)).squeeze(0)
        logits = self.policy_net(embedding)
        
        # Apply mask
        masked_logits = logits.clone()
        masked_logits[~mask] = float('-inf')
        
        # Sample action
        dist = Categorical(logits=masked_logits)
        
        if training:
            action = dist.sample()
        else:
            # Greedy at test time
            action = torch.argmax(masked_logits)
        
        log_prob = dist.log_prob(action)
        
        return action.item(), log_prob
    
    def get_value(self, state_tensor: torch.Tensor) -> torch.Tensor:
        """Get state value (for training)"""
        if not self.use_value:
            return torch.tensor(0.0)
        
        embedding = self.embedding_net(state_tensor.unsqueeze(0)).squeeze(0)
        return self.value_net(embedding)
    
    def act(self, obs, training=False):
        """Get action for given observation"""
        # Update beliefs
        self.state_manager.update(
            obs['position'],
            obs['breeze'],
            obs['stench'],
            obs['glitter'],
            obs['bump']
        )
        
        # Always grab gold if visible
        if obs['glitter']:
            return 4
        
        # Get state and mask
        state_tensor = self.state_manager.to_tensor()
        mask = self.get_action_mask()
        
        # Select action
        with torch.no_grad() if not training else torch.enable_grad():
            action, _ = self.select_action(state_tensor, mask, training=False)
        
        return action
    
    def reset(self):
        """Reset for new episode"""
        self.state_manager.reset()
    
    def save(self, filepath):
        """Save model"""
        state = {
            'embedding_net': self.embedding_net.state_dict(),
            'policy_net': self.policy_net.state_dict(),
            'embedding_dim': self.embedding_dim,
            'grid_size': self.grid_size,
            'use_value': self.use_value
        }
        
        if self.use_value:
            state['value_net'] = self.value_net.state_dict()
        
        torch.save(state, filepath)
    
    def load(self, filepath):
        """Load model"""
        checkpoint = torch.load(filepath)
        self.embedding_net.load_state_dict(checkpoint['embedding_net'])
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        
        if self.use_value and 'value_net' in checkpoint:
            self.value_net.load_state_dict(checkpoint['value_net'])


# Factory function
def create_clean_agent(grid_size=4, embedding_dim=128, use_value=True):
    """Create clean agent"""
    return CleanAgent(grid_size, embedding_dim, use_value)


if __name__ == "__main__":
    print("Creating clean agent...")
    agent = create_clean_agent()
    print(f"✓ Agent created!")
    print(f"  Networks: 3 (embedding + policy + value)")
    print(f"  Parameters: ~350K")
    print(f"  No MAML, No Few-Shot, No Options!")