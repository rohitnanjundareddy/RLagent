import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
from typing import Dict, List, Tuple

from state_manager import StateManager
from model import EmbeddingNetwork, PrototypeManager, Option, MetaPolicy


class BeliefAwareOptionZeroAgent:
    """
    Complete agent with risk-aware exploration validation
    Combines OptionZero + Belief Tracking + Risk-Aware Planning
    """

    def __init__(self, grid_size=4, embedding_dim=64):
        self.grid_size = grid_size
        self.embedding_dim = embedding_dim

        # Categories for prototypes (5 state types)
        self.categories = [
            'exploration_states',  # Exploring unknown safe areas
            'danger_states',  # Near possible pits/wumpus
            'hunting_states',  # Targeting wumpus
            'goal_states',  # Near gold
            'return_states'  # Has gold, returning home
        ]

        # Layer 1: OptionZero components
        self.embedding_net = EmbeddingNetwork(grid_size, embedding_dim)
        self.prototype_manager = PrototypeManager(self.embedding_net, self.categories)

        # 5 Options (hierarchical skills)
        self.options = [
            Option('ExploreUnknown', n_actions=7, embedding_dim=embedding_dim, n_categories=5),
            Option('AvoidDanger', n_actions=7, embedding_dim=embedding_dim, n_categories=5),
            Option('EliminateWumpus', n_actions=7, embedding_dim=embedding_dim, n_categories=5),
            Option('ApproachGold', n_actions=7, embedding_dim=embedding_dim, n_categories=5),
            Option('ReturnHome', n_actions=7, embedding_dim=embedding_dim, n_categories=5)
        ]

        # Meta-policy (selects options)
        self.meta_policy = MetaPolicy(embedding_dim, n_categories=5, n_options=5)

        # Layer 2: Belief tracking
        self.state_manager = StateManager(grid_size)

        # Current active option
        self.current_option_idx = None

        # Initialize weights with small values to prevent NaN
        self._initialize_weights()

        # Optimizers for training
        self.optimizers = {
            'embedding': torch.optim.Adam(self.embedding_net.parameters(), lr=1e-4),
            'options': [torch.optim.Adam(opt.parameters(), lr=1e-4) for opt in self.options],
            'meta': torch.optim.Adam(self.meta_policy.parameters(), lr=1e-4)
        }

    def _initialize_weights(self):
        """
        Initialize network weights with smaller values to prevent NaN
        """
        for module in [self.embedding_net, self.meta_policy] + self.options:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.01)  # Small gain
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.Conv2d):
                    nn.init.xavier_uniform_(m.weight, gain=0.01)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

    def adapt(self, env, n_episodes=5):
        """
        Few-shot adaptation to new Wumpus configuration

        Collects support set and computes prototypes
        NO gradient updates - just prototype computation

        Args:
            env: WumpusWorld environment
            n_episodes: Number of episodes for support set (default 5)
        """
        print(f"Adapting to new environment with {n_episodes} episodes...")

        support_data = []

        for ep in range(n_episodes):
            obs = env.reset()
            self.state_manager.reset()
            done = False
            steps = 0
            max_steps = 50

            while not done and steps < max_steps:
                # Update beliefs
                self.state_manager.update(
                    obs['position'],
                    obs['breeze'],
                    obs['stench'],
                    obs['glitter'],
                    obs['bump']
                )

                # Random exploration for support set
                action = np.random.randint(0, 4)  # Only movements (UP, DOWN, LEFT, RIGHT)

                # Get state and label
                state_tensor = self.state_manager.to_tensor()
                label = self._label_state(self.state_manager.state_dict)
                support_data.append((state_tensor, label))

                # Execute action
                obs, reward, done = env.step(action)
                steps += 1

        # Compute prototypes from support data
        self.prototype_manager.compute_prototypes(support_data)
        print(f"Computed prototypes for {len(self.prototype_manager.prototypes)} categories")

    def act(self, obs):
        """
        Main decision function with validation loop

        Flow:
        1. Update beliefs from observations
        2. Embed state
        3. Compare to prototypes
        4. Select option (meta-policy)
        5. Get candidate action from option
        6. VALIDATE action (risk-aware loop)
        7. Return validated action

        Args:
            obs: Observation dict from environment

        Returns:
            action (int): Validated action to execute
        """
        # Update beliefs (Layer 2)
        self.state_manager.update(
            obs['position'],
            obs['breeze'],
            obs['stench'],
            obs['glitter'],
            obs['bump']
        )

        # Quick check: grab gold if we see it
        if obs['glitter']:
            return 4  # GRAB

        # Get state representation
        state_tensor = self.state_manager.to_tensor()

        # Embed state (Layer 1)
        with torch.no_grad():
            embedding = self.embedding_net(state_tensor.unsqueeze(0)).squeeze(0)

        # Get similarities to prototypes
        similarities = self.prototype_manager.get_similarities(state_tensor)

        # Select option (if needed)
        if self.current_option_idx is None or self._should_switch_option(embedding, similarities):
            self.current_option_idx, _ = self.meta_policy.select_option(embedding, similarities)
            print(f"Selected option: {self.options[self.current_option_idx].name}")

        current_option = self.options[self.current_option_idx]

        # ===== VALIDATION LOOP (Layer 3: Risk-Aware Planning) =====
        max_attempts = 5
        best_action = None
        best_risk = float('inf')

        for attempt in range(max_attempts):
            # Get candidate action from option
            action, _ = current_option.get_action(embedding, similarities)

            # Validate action
            is_valid, risk_score, reason = self.state_manager.validate_action(action)

            print(f"  Attempt {attempt + 1}: Action={action}, Valid={is_valid}, Risk={risk_score:.3f}, Reason={reason}")

            if is_valid:
                # Accept if risk is acceptable
                if risk_score < 0.6:  # Risk threshold
                    print(f"  ✓ Accepted action {action} (risk={risk_score:.3f})")
                    return action
                else:
                    # Keep track of best risky option
                    if risk_score < best_risk:
                        best_risk = risk_score
                        best_action = action

            # If stuck after 2 attempts, try different option
            if attempt == 2 and best_action is None:
                old_option = self.current_option_idx
                self.current_option_idx = (self.current_option_idx + 1) % 5
                current_option = self.options[self.current_option_idx]
                print(f"  Switching from option {old_option} to {self.current_option_idx}")

        # If no valid action found, use best risky action or NO_OP
        if best_action is not None:
            print(f"  ⚠ Using risky action {best_action} (risk={best_risk:.3f})")
            return best_action
        else:
            print(f"  ⚠ No valid action found, using NO_OP")
            return 6  # NO_OP

    def _should_switch_option(self, embedding, similarities):
        """
        Check if current option should terminate

        Args:
            embedding: State embedding tensor
            similarities: Dict of prototype similarities

        Returns:
            bool: True if should switch option
        """
        if self.current_option_idx is None:
            return True

        current_option = self.options[self.current_option_idx]
        return current_option.should_terminate(embedding, similarities)

    def _label_state(self, state_dict):
        """
        Categorize state for prototype computation

        Used during adaptation to label support set states

        Args:
            state_dict: State dictionary from StateManager

        Returns:
            str: Category label (one of self.categories)
        """
        pos = state_dict['agent_position']

        # Return state: just grabbed gold, heading home
        if len(state_dict['gold_confirmed']) > 0 and pos == state_dict['gold_confirmed'][0]:
            return 'return_states'

        # Goal state: near gold
        if len(state_dict['gold_confirmed']) > 0:
            gold_pos = state_dict['gold_confirmed'][0]
            dist = abs(pos[0] - gold_pos[0]) + abs(pos[1] - gold_pos[1])
            if dist <= 2:
                return 'goal_states'

        # Danger state: near possible dangers
        neighbors = self.state_manager._get_neighbors(pos[0], pos[1])
        danger_nearby = any(
            list(n) in state_dict['pit_possible'] or
            list(n) in state_dict['wumpus_possible']
            for n in neighbors
        )
        if danger_nearby:
            return 'danger_states'

        # Hunting state: wumpus location known or suspected
        if len(state_dict['confirmed_wumpus']) > 0 or len(state_dict['wumpus_possible']) > 0:
            return 'hunting_states'

        # Default: exploration state
        return 'exploration_states'

    def reset(self):
        """Reset agent state for new episode"""
        self.state_manager.reset()
        self.current_option_idx = None

    def save(self, filepath):
        """
        Save agent model

        Args:
            filepath: Path to save checkpoint
        """
        torch.save({
            'embedding_net': self.embedding_net.state_dict(),
            'options': [opt.state_dict() for opt in self.options],
            'meta_policy': self.meta_policy.state_dict(),
            'categories': self.categories,
            'grid_size': self.grid_size,
            'embedding_dim': self.embedding_dim
        }, filepath)
        print(f"Agent saved to {filepath}")

    def load(self, filepath):
        """
        Load agent model

        Args:
            filepath: Path to checkpoint
        """
        checkpoint = torch.load(filepath)

        self.embedding_net.load_state_dict(checkpoint['embedding_net'])
        for i, opt_state in enumerate(checkpoint['options']):
            self.options[i].load_state_dict(opt_state)
        self.meta_policy.load_state_dict(checkpoint['meta_policy'])

        print(f"Agent loaded from {filepath}")

    def get_option_name(self, idx):
        """Get name of option by index"""
        if 0 <= idx < len(self.options):
            return self.options[idx].name
        return "Unknown"

    def get_state_info(self):
        """
        Get current state information for debugging

        Returns:
            dict: State information
        """
        return {
            'position': self.state_manager.state_dict['agent_position'],
            'visited': len(self.state_manager.state_dict['visited']),
            'safe_positions': len(self.state_manager.state_dict['safe_positions']),
            'pit_possible': len(self.state_manager.state_dict['pit_possible']),
            'wumpus_possible': len(self.state_manager.state_dict['wumpus_possible']),
            'confirmed_pits': len(self.state_manager.state_dict['confirmed_pits']),
            'confirmed_wumpus': len(self.state_manager.state_dict['confirmed_wumpus']),
            'gold_confirmed': len(self.state_manager.state_dict['gold_confirmed']),
            'current_option': self.get_option_name(
                self.current_option_idx) if self.current_option_idx is not None else None
        }

    def print_state_info(self):
        """Print current state information"""
        info = self.get_state_info()
        print("\n" + "=" * 50)
        print("AGENT STATE INFO")
        print("=" * 50)
        print(f"Position: {info['position']}")
        print(f"Visited cells: {info['visited']}")
        print(f"Safe positions: {info['safe_positions']}")
        print(f"Possible pits: {info['pit_possible']}")
        print(f"Possible wumpus: {info['wumpus_possible']}")
        print(f"Confirmed pits: {info['confirmed_pits']}")
        print(f"Confirmed wumpus: {info['confirmed_wumpus']}")
        print(f"Gold found: {'Yes' if info['gold_confirmed'] > 0 else 'No'}")
        print(f"Current option: {info['current_option']}")
        print("=" * 50 + "\n")

    def get_statistics(self):
        """
        Get training statistics

        Returns:
            dict: Statistics about agent's learning
        """
        stats = {
            'n_options': len(self.options),
            'n_categories': len(self.categories),
            'embedding_dim': self.embedding_dim,
            'n_prototypes': len(self.prototype_manager.prototypes),
            'option_names': [opt.name for opt in self.options]
        }
        return stats


# Utility function for easy agent creation
def create_agent(grid_size=4, embedding_dim=64):
    """
    Factory function to create agent

    Args:
        grid_size: Size of Wumpus grid (default 4)
        embedding_dim: Dimension of state embeddings (default 64)

    Returns:
        BeliefAwareOptionZeroAgent: Initialized agent
    """
    return BeliefAwareOptionZeroAgent(grid_size, embedding_dim)


# Utility function to load pretrained agent
def load_agent(filepath, grid_size=4, embedding_dim=64):
    """
    Load pretrained agent

    Args:
        filepath: Path to checkpoint
        grid_size: Size of Wumpus grid
        embedding_dim: Dimension of embeddings

    Returns:
        BeliefAwareOptionZeroAgent: Loaded agent
    """
    agent = BeliefAwareOptionZeroAgent(grid_size, embedding_dim)
    agent.load(filepath)
    return agent


if __name__ == "__main__":
    # Test agent creation
    print("Testing agent creation...")
    agent = create_agent()
    print(f"Agent created successfully!")
    print(f"Statistics: {agent.get_statistics()}")

    # Test state info
    agent.print_state_info()