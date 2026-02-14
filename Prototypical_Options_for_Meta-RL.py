import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import random
from collections import deque


# Wumpus World Environment
class WumpusWorld:
    def __init__(self, size=4, n_pits=3):
        self.size = size
        self.n_pits = n_pits
        self.reset()

    def reset(self):
        """Generate new random configuration"""
        self.grid = np.zeros((self.size, self.size))

        # Place agent at (0,0)
        self.agent_pos = [0, 0]
        self.agent_dir = 0  # 0=North, 1=East, 2=South, 3=West

        # Place gold randomly (not at start)
        positions = [(i, j) for i in range(self.size)
                     for j in range(self.size) if (i, j) != (0, 0)]
        gold_pos = random.choice(positions)
        self.gold_pos = list(gold_pos)
        positions.remove(gold_pos)

        # Place wumpus
        wumpus_pos = random.choice(positions)
        self.wumpus_pos = list(wumpus_pos)
        self.grid[wumpus_pos[0], wumpus_pos[1]] = 2  # 2 = wumpus
        positions.remove(wumpus_pos)

        # Place pits
        self.pit_positions = []
        for _ in range(self.n_pits):
            if positions:
                pit_pos = random.choice(positions)
                self.pit_positions.append(list(pit_pos))
                self.grid[pit_pos[0], pit_pos[1]] = 1  # 1 = pit
                positions.remove(pit_pos)

        self.visited = np.zeros((self.size, self.size))
        self.visited[0, 0] = 1
        self.has_gold = False
        self.wumpus_alive = True
        self.has_arrow = True
        self.done = False
        self.steps = 0

        return self._get_state()

    def _get_percepts(self):
        """Get current percepts"""
        breeze = False
        stench = False
        glitter = False

        x, y = self.agent_pos

        # Check for breeze (adjacent to pit)
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < self.size and 0 <= ny < self.size:
                if [nx, ny] in self.pit_positions:
                    breeze = True

        # Check for stench (adjacent to wumpus)
        if self.wumpus_alive:
            for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.size and 0 <= ny < self.size:
                    if [nx, ny] == self.wumpus_pos:
                        stench = True

        # Check for glitter (on gold)
        if self.agent_pos == self.gold_pos and not self.has_gold:
            glitter = True

        return breeze, stench, glitter

    def _get_state(self):
        """Get current state representation"""
        # Create multi-channel grid representation
        state = np.zeros((7, self.size, self.size))

        # Channel 0: Agent position
        state[0, self.agent_pos[0], self.agent_pos[1]] = 1

        # Channel 1: Visited cells
        state[1] = self.visited

        # Channel 2: Current percepts (breeze, stench, glitter)
        breeze, stench, glitter = self._get_percepts()
        if breeze:
            state[2, self.agent_pos[0], self.agent_pos[1]] = 1
        if stench:
            state[3, self.agent_pos[0], self.agent_pos[1]] = 1
        if glitter:
            state[4, self.agent_pos[0], self.agent_pos[1]] = 1

        # Channel 5: Agent direction (one-hot in 4 quadrants)
        dir_channel = np.zeros((self.size, self.size))
        dir_channel[self.agent_pos[0], self.agent_pos[1]] = (self.agent_dir + 1) / 4.0
        state[5] = dir_channel

        # Channel 6: Has gold
        if self.has_gold:
            state[6] = np.ones((self.size, self.size))

        return state

    def step(self, action):
        """
        Actions: 0=Forward, 1=TurnLeft, 2=TurnRight, 3=Shoot, 4=Grab
        """
        reward = -1  # Step cost
        self.steps += 1

        if action == 0:  # Forward
            dx, dy = [(0, 1), (1, 0), (0, -1), (-1, 0)][self.agent_dir]
            new_x = self.agent_pos[0] + dx
            new_y = self.agent_pos[1] + dy

            # Check bounds
            if 0 <= new_x < self.size and 0 <= new_y < self.size:
                self.agent_pos = [new_x, new_y]
                self.visited[new_x, new_y] = 1

                # Check death conditions
                if [new_x, new_y] in self.pit_positions:
                    reward = -100
                    self.done = True
                elif [new_x, new_y] == self.wumpus_pos and self.wumpus_alive:
                    reward = -100
                    self.done = True

        elif action == 1:  # Turn left
            self.agent_dir = (self.agent_dir - 1) % 4

        elif action == 2:  # Turn right
            self.agent_dir = (self.agent_dir + 1) % 4

        elif action == 3:  # Shoot
            if self.has_arrow:
                self.has_arrow = False
                # Check if wumpus is in front
                dx, dy = [(0, 1), (1, 0), (0, -1), (-1, 0)][self.agent_dir]
                target_pos = [self.agent_pos[0] + dx, self.agent_pos[1] + dy]
                if target_pos == self.wumpus_pos:
                    self.wumpus_alive = False
                    reward = 50

        elif action == 4:  # Grab
            if self.agent_pos == self.gold_pos and not self.has_gold:
                self.has_gold = True
                reward = 100

        # Win condition: has gold and back at start
        if self.has_gold and self.agent_pos == [0, 0]:
            reward = 1000
            self.done = True

        # Timeout
        if self.steps >= 100:
            self.done = True

        return self._get_state(), reward, self.done, {}

    def get_state_label(self, state_history=None):
        """Label state for prototype computation"""
        breeze, stench, glitter = self._get_percepts()

        # Danger-adjacent
        if breeze or stench:
            return 'danger_adjacent'

        # Near gold
        dist_to_gold = abs(self.agent_pos[0] - self.gold_pos[0]) + \
                       abs(self.agent_pos[1] - self.gold_pos[1])
        if dist_to_gold <= 2:
            return 'near_gold'

        # Dead end (all neighbors visited or out of bounds)
        neighbors_open = 0
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx, ny = self.agent_pos[0] + dx, self.agent_pos[1] + dy
            if 0 <= nx < self.size and 0 <= ny < self.size:
                if self.visited[nx, ny] == 0:
                    neighbors_open += 1
        if neighbors_open == 0:
            return 'dead_end'

        # Safe (default)
        return 'safe'





class EmbeddingNetwork(nn.Module):


    """Meta-learned state embedding network"""

    def __init__(self, grid_size=4, embedding_dim=64):
        super().__init__()

        # Convolutional layers for grid processing
        self.conv1 = nn.Conv2d(7, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        # Calculate flattened size
        self.flat_size = 64 * grid_size * grid_size

        # Fully connected layers
        self.fc1 = nn.Linear(self.flat_size, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, embedding_dim)

    def forward(self, x):
        """
        x: (batch, 7, grid_size, grid_size)
        Returns: (batch, embedding_dim) - L2 normalized
        """
        # Conv layers
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # Flatten
        x = x.view(x.size(0), -1)

        # FC layers
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        # L2 normalize
        x = F.normalize(x, p=2, dim=1)

        return x


class PrototypeManager:
    """Manages prototype computation and similarity calculation"""

    def __init__(self, embedding_net, categories):
        self.embedding_net = embedding_net
        self.categories = categories
        self.prototypes = {}

    def compute_prototypes(self, support_set):
        """
        support_set: list of (state, label) tuples
        Computes prototypes for each category
        """
        # Group states by category
        category_states = {cat: [] for cat in self.categories}

        for state, label in support_set:
            if label in category_states:
                category_states[label].append(state)

        # Compute prototype for each category
        self.prototypes = {}
        with torch.no_grad():
            for category, states in category_states.items():
                if len(states) > 0:
                    states_tensor = torch.FloatTensor(np.array(states))
                    embeddings = self.embedding_net(states_tensor)
                    # Average embeddings
                    prototype = embeddings.mean(dim=0)
                    self.prototypes[category] = prototype
                else:
                    # No examples, use zero vector
                    self.prototypes[category] = torch.zeros(
                        self.embedding_net.fc3.out_features
                    )

    def get_similarities(self, state):
        """
        Compute cosine similarities to all prototypes
        state: (7, grid_size, grid_size) numpy array
        Returns: dict of {category: similarity}
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0)

        with torch.no_grad():
            embedding = self.embedding_net(state_tensor).squeeze(0)

        similarities = {}
        for category, prototype in self.prototypes.items():
            # Cosine similarity (already normalized, so just dot product)
            sim = torch.dot(embedding, prototype).item()
            similarities[category] = sim

        return similarities


class Option(nn.Module):
    """Base option class with policy and termination"""

    def __init__(self, n_actions, embedding_dim, n_categories):
        super().__init__()

        # Input: state embedding + similarity vector
        input_dim = embedding_dim + n_categories

        # Policy network
        self.policy_net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions)
        )

        # Termination network
        self.termination_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def get_action(self, embedding, similarities):
        """
        embedding: (embedding_dim,) tensor
        similarities: dict of category -> similarity
        Returns: action (int), log_prob
        """
        # Concatenate embedding and similarities
        sim_vector = torch.FloatTensor([similarities[cat]
                                        for cat in sorted(similarities.keys())])
        input_vec = torch.cat([embedding, sim_vector])

        # Get action distribution
        logits = self.policy_net(input_vec)
        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        return action.item(), log_prob

    def should_terminate(self, embedding, similarities):
        """Check if option should terminate"""
        sim_vector = torch.FloatTensor([similarities[cat]
                                        for cat in sorted(similarities.keys())])
        input_vec = torch.cat([embedding, sim_vector])

        terminate_prob = self.termination_net(input_vec)
        return terminate_prob.item() > 0.5


class SafeExploreOption(Option):
    """Option for safe exploration"""

    def __init__(self, n_actions, embedding_dim, n_categories):
        super().__init__(n_actions, embedding_dim, n_categories)

    def should_terminate(self, embedding, similarities):
        """Terminate if danger detected or near goal"""
        # Rule-based termination
        if similarities.get('danger_adjacent', 0) > 0.7:
            return True
        if similarities.get('near_gold', 0) > 0.6:
            return True

        # Or use learned termination
        return super().should_terminate(embedding, similarities)


class RetreatOption(Option):
    """Option for retreating from danger"""

    def __init__(self, n_actions, embedding_dim, n_categories):
        super().__init__(n_actions, embedding_dim, n_categories)

    def should_terminate(self, embedding, similarities):
        """Terminate when safe"""
        if similarities.get('safe', 0) > 0.7:
            return True
        return False


class NavigateToGoldOption(Option):
    """Option for navigating to gold"""

    def __init__(self, n_actions, embedding_dim, n_categories):
        super().__init__(n_actions, embedding_dim, n_categories)

    def should_terminate(self, embedding, similarities):
        """Terminate when at gold or danger"""
        if similarities.get('danger_adjacent', 0) > 0.7:
            return True
        # Will terminate naturally when grab action taken
        return False


class MetaPolicy(nn.Module):
    """High-level policy that selects options"""

    def __init__(self, embedding_dim, n_categories, n_options):
        super().__init__()

        input_dim = embedding_dim + n_categories

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_options)
        )

    def select_option(self, embedding, similarities):
        """
        Select which option to execute
        Returns: option_idx, log_prob
        """
        sim_vector = torch.FloatTensor([similarities[cat]
                                        for cat in sorted(similarities.keys())])
        input_vec = torch.cat([embedding, sim_vector])

        logits = self.network(input_vec)
        dist = Categorical(logits=logits)
        option_idx = dist.sample()
        log_prob = dist.log_prob(option_idx)

        return option_idx.item(), log_prob


class MetaPolicy(nn.Module):
    """High-level policy that selects options"""

    def __init__(self, embedding_dim, n_categories, n_options):
        super().__init__()

        input_dim = embedding_dim + n_categories

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_options)
        )

    def select_option(self, embedding, similarities):
        """
        Select which option to execute
        Returns: option_idx, log_prob
        """
        sim_vector = torch.FloatTensor([similarities[cat]
                                        for cat in sorted(similarities.keys())])
        input_vec = torch.cat([embedding, sim_vector])

        logits = self.network(input_vec)
        dist = Categorical(logits=logits)
        option_idx = dist.sample()
        log_prob = dist.log_prob(option_idx)

        return option_idx.item(), log_prob


class PrototypicalOptionsAgent:
    """Complete agent with prototypical options"""

    def __init__(self, grid_size=4, embedding_dim=64):
        self.categories = ['safe', 'danger_adjacent', 'near_gold', 'dead_end']
        n_categories = len(self.categories)
        n_actions = 5  # forward, left, right, shoot, grab

        # Core components
        self.embedding_net = EmbeddingNetwork(grid_size, embedding_dim)
        self.prototype_manager = PrototypeManager(self.embedding_net, self.categories)

        # Options
        self.options = [
            SafeExploreOption(n_actions, embedding_dim, n_categories),
            RetreatOption(n_actions, embedding_dim, n_categories),
            NavigateToGoldOption(n_actions, embedding_dim, n_categories)
        ]

        # Meta-policy
        self.meta_policy = MetaPolicy(embedding_dim, n_categories, len(self.options))

        # Optimizers
        self.embedding_optimizer = torch.optim.Adam(self.embedding_net.parameters(), lr=1e-3)
        self.option_optimizers = [torch.optim.Adam(opt.parameters(), lr=3e-4)
                                  for opt in self.options]
        self.meta_optimizer = torch.optim.Adam(self.meta_policy.parameters(), lr=3e-4)

    def collect_support_set(self, env, n_episodes=5):
        """Collect support set from environment"""
        support_set = []

        for _ in range(n_episodes):
            state = env.reset()
            done = False

            while not done:
                # Random policy for support set collection
                action = random.randint(0, 4)
                label = env.get_state_label()
                support_set.append((state.copy(), label))

                state, reward, done, _ = env.step(action)

        return support_set

    def adapt(self, env, n_episodes=5):
        """Fast adaptation to new environment using prototypes"""
        # Collect support set
        support_set = self.collect_support_set(env, n_episodes)

        # Compute prototypes (no gradient descent!)
        self.prototype_manager.compute_prototypes(support_set)

        print(f"Computed prototypes for {len(self.prototype_manager.prototypes)} categories")

    def act(self, state, current_option_idx=None):
        """
        Take action using prototypical options
        Returns: action, new_option_idx, terminate
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0)

        with torch.no_grad():
            embedding = self.embedding_net(state_tensor).squeeze(0)

        # Get similarities to prototypes
        similarities = self.prototype_manager.get_similarities(state)

        # If no current option, select one
        if current_option_idx is None:
            option_idx, _ = self.meta_policy.select_option(embedding, similarities)
            current_option_idx = option_idx

        # Execute current option
        current_option = self.options[current_option_idx]
        action, _ = current_option.get_action(embedding, similarities)
        terminate = current_option.should_terminate(embedding, similarities)

        return action, current_option_idx, terminate

    def run_episode(self, env, max_steps=100):
        """Run one episode"""
        state = env.reset()
        done = False
        total_reward = 0
        steps = 0
        current_option_idx = None

        trajectory = []

        while not done and steps < max_steps:
            # Get action from option
            action, current_option_idx, terminate = self.act(state, current_option_idx)

            # Take action
            next_state, reward, done, _ = env.step(action)
            total_reward += reward
            steps += 1

            # Store transition
            trajectory.append({
                'state': state,
                'action': action,
                'reward': reward,
                'next_state': next_state,
                'done': done,
                'option': current_option_idx
            })

            state = next_state

            # If option terminated, select new one
            if terminate:
                current_option_idx = None

        return total_reward, steps, trajectory


def meta_train(agent, n_meta_iterations=1000, tasks_per_batch=4):
    """
    Meta-train the agent across multiple Wumpus configurations
    """
    print("Starting meta-training...")

    for meta_iter in range(n_meta_iterations):
        # Sample batch of tasks (Wumpus configurations)
        tasks = [WumpusWorld(size=4, n_pits=2)
                 for _ in range(tasks_per_batch)]

        meta_losses = []

        for task_idx, env in enumerate(tasks):
            # Inner loop: adapt to this task
            support_set = agent.collect_support_set(env, n_episodes=5)
            agent.prototype_manager.compute_prototypes(support_set)

            # Collect query episodes
            query_rewards = []
            query_trajectories = []

            for _ in range(5):  # 5 query episodes
                reward, steps, trajectory = agent.run_episode(env)
                query_rewards.append(reward)
                query_trajectories.append(trajectory)

            # Compute loss for this task
            task_loss = -np.mean(query_rewards)  # Negative reward as loss
            meta_losses.append(task_loss)

            # Update option policies (simple policy gradient)
            for traj in query_trajectories:
                returns = compute_returns(traj)

                for i, transition in enumerate(traj):
                    state = transition['state']
                    action = transition['action']
                    option_idx = transition['option']
                    ret = returns[i]

                    # Get embedding and similarities
                    state_tensor = torch.FloatTensor(state).unsqueeze(0)
                    embedding = agent.embedding_net(state_tensor).squeeze(0)
                    similarities = agent.prototype_manager.get_similarities(state)

                    # Compute policy gradient loss
                    _, log_prob = agent.options[option_idx].get_action(embedding, similarities)
                    loss = -log_prob * ret

                    # Update
                    agent.option_optimizers[option_idx].zero_grad()
                    loss.backward()
                    agent.option_optimizers[option_idx].step()

        # Outer loop: meta-update
        avg_loss = np.mean(meta_losses)
        avg_reward = -avg_loss

        if meta_iter % 10 == 0:
            print(f"Meta-iteration {meta_iter}, Avg Reward: {avg_reward:.2f}")

        # Meta-update embedding network (optional, more advanced)
        # This requires computing gradients of gradients (MAML-style)
        # For simplicity, we skip this in basic implementation

    print("Meta-training complete!")


def compute_returns(trajectory, gamma=0.99):
    """Compute discounted returns for trajectory"""
    returns = []
    G = 0

    for transition in reversed(trajectory):
        G = transition['reward'] + gamma * G
        returns.insert(0, G)

    return returns


def main():
    # Create agent
    agent = PrototypicalOptionsAgent(grid_size=4, embedding_dim=64)

    # Meta-training phase
    print("=" * 50)
    print("PHASE 1: META-TRAINING")
    print("=" * 50)
    meta_train(agent, n_meta_iterations=5000, tasks_per_batch=4)

    # Save model
    torch.save({
        'embedding_net': agent.embedding_net.state_dict(),
        'options': [opt.state_dict() for opt in agent.options],
        'meta_policy': agent.meta_policy.state_dict()
    }, 'prototypical_options.pth')

    # Test adaptation
    print("\n" + "=" * 50)
    print("PHASE 2: TESTING ADAPTATION")
    print("=" * 50)

    test_env = WumpusWorld(size=4, n_pits=2)

    # Before adaptation
    print("\nBefore adaptation (random prototypes):")
    rewards_before = []
    for i in range(10):
        reward, steps, _ = agent.run_episode(test_env)
        rewards_before.append(reward)
        print(f"Episode {i + 1}: Reward={reward}, Steps={steps}")

    print(f"Average reward before adaptation: {np.mean(rewards_before):.2f}")

    # Adaptation (only 3 episodes!)
    print("\nAdapting with 3 episodes...")
    agent.adapt(test_env, n_episodes=3)

    # After adaptation
    print("\nAfter adaptation:")
    rewards_after = []
    for i in range(10):
        reward, steps, _ = agent.run_episode(test_env)
        rewards_after.append(reward)
        print(f"Episode {i + 1}: Reward={reward}, Steps={steps}")

    print(f"Average reward after adaptation: {np.mean(rewards_after):.2f}")
    print(f"Improvement: {np.mean(rewards_after) - np.mean(rewards_before):.2f}")


if __name__ == "__main__":
    main()