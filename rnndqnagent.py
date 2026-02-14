import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from collections import deque, namedtuple
import matplotlib.pyplot as plt

# Experience tuple for replay buffer
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class WumpusWorld:
    """Wumpus World Environment"""

    def __init__(self, size=4):
        self.size = size
        self.reset()

    def reset(self):
        """Reset the environment to initial state"""
        self.grid = np.zeros((self.size, self.size, 6))  # [pit, wumpus, gold, breeze, stench, visited]
        self.agent_pos = [0, 0]
        self.agent_dir = 0  # 0=right, 1=up, 2=left, 3=down
        self.has_arrow = True
        self.has_gold = False
        self.game_over = False
        self.score = 0

        # Place wumpus (not at start)
        while True:
            wx, wy = random.randint(0, self.size - 1), random.randint(0, self.size - 1)
            if (wx, wy) != (0, 0):
                self.grid[wx, wy, 1] = 1  # wumpus
                break

        # Place gold (not at start or wumpus)
        while True:
            gx, gy = random.randint(0, self.size - 1), random.randint(0, self.size - 1)
            if (gx, gy) != (0, 0) and self.grid[gx, gy, 1] == 0:
                self.grid[gx, gy, 2] = 1  # gold
                break

        # Place pits (20% chance per cell, not at start)
        for i in range(self.size):
            for j in range(self.size):
                if (i, j) != (0, 0) and random.random() < 0.2:
                    self.grid[i, j, 0] = 1  # pit

        # Generate breezes and stenches
        self._generate_percepts()

        # Mark starting position as visited
        self.grid[0, 0, 5] = 1

        return self._get_state()

    def _generate_percepts(self):
        """Generate breezes around pits and stenches around wumpus"""
        for i in range(self.size):
            for j in range(self.size):
                # Breeze if adjacent to pit
                for di, dj in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < self.size and 0 <= nj < self.size:
                        if self.grid[ni, nj, 0] == 1:  # pit
                            self.grid[i, j, 3] = 1  # breeze
                        if self.grid[ni, nj, 1] == 1:  # wumpus
                            self.grid[i, j, 4] = 1  # stench

    def _get_state(self):
        """Get current state representation"""
        # Create node features for each cell
        node_features = []
        edges = []
        edge_index = []

        # Node features: [x, y, is_agent, breeze, stench, visited, has_gold_here]
        for i in range(self.size):
            for j in range(self.size):
                node_id = i * self.size + j
                is_agent = 1 if [i, j] == self.agent_pos else 0
                has_gold_here = 1 if self.grid[i, j, 2] == 1 and not self.has_gold else 0

                features = [
                    i / (self.size - 1),  # normalized x
                    j / (self.size - 1),  # normalized y
                    is_agent,
                    self.grid[i, j, 3],  # breeze
                    self.grid[i, j, 4],  # stench
                    self.grid[i, j, 5],  # visited
                    has_gold_here,
                    self.has_arrow,
                    self.has_gold
                ]
                node_features.append(features)

                # Add edges to adjacent cells
                for di, dj in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < self.size and 0 <= nj < self.size:
                        neighbor_id = ni * self.size + nj
                        edge_index.append([node_id, neighbor_id])

        return {
            'node_features': torch.FloatTensor(node_features),
            'edge_index': torch.LongTensor(edge_index).T,
            'agent_pos': self.agent_pos.copy(),
            'agent_dir': self.agent_dir,
            'has_arrow': self.has_arrow,
            'has_gold': self.has_gold
        }

    def step(self, action):
        """Execute action and return (next_state, reward, done, info)"""
        if self.game_over:
            return self._get_state(), 0, True, {}

        reward = -1  # Small penalty for each step

        if action == 0:  # Move forward
            dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][self.agent_dir]
            new_x, new_y = self.agent_pos[0] + dx, self.agent_pos[1] + dy

            if 0 <= new_x < self.size and 0 <= new_y < self.size:
                self.agent_pos = [new_x, new_y]
                self.grid[new_x, new_y, 5] = 1  # mark as visited

                # Check for hazards
                if self.grid[new_x, new_y, 0] == 1:  # pit
                    reward = -1000
                    self.game_over = True
                elif self.grid[new_x, new_y, 1] == 1:  # wumpus
                    reward = -1000
                    self.game_over = True
                elif self.grid[new_x, new_y, 2] == 1 and not self.has_gold:  # gold
                    reward = 1000
                    self.has_gold = True
                    self.grid[new_x, new_y, 2] = 0  # remove gold from grid
            else:
                reward = -10  # penalty for hitting wall

        elif action == 1:  # Turn left
            self.agent_dir = (self.agent_dir + 1) % 4
        elif action == 2:  # Turn right
            self.agent_dir = (self.agent_dir - 1) % 4
        elif action == 3:  # Shoot arrow
            if self.has_arrow:
                self.has_arrow = False
                # Check if wumpus is in line of fire
                dx, dy = [(1, 0), (0, 1), (-1, 0), (0, -1)][self.agent_dir]
                x, y = self.agent_pos
                while 0 <= x < self.size and 0 <= y < self.size:
                    x, y = x + dx, y + dy
                    if 0 <= x < self.size and 0 <= y < self.size and self.grid[x, y, 1] == 1:
                        self.grid[x, y, 1] = 0  # kill wumpus
                        reward = 100
                        # Remove stenches
                        self.grid[:, :, 4] = 0
                        self._generate_percepts()
                        break
            else:
                reward = -10  # penalty for shooting without arrow
        elif action == 4:  # Climb (only at start position)
            if self.agent_pos == [0, 0]:
                if self.has_gold:
                    reward = 1000
                    self.game_over = True
                else:
                    reward = -10
            else:
                reward = -10

        self.score += reward
        return self._get_state(), reward, self.game_over, {'score': self.score}


class GraphConvLayer(nn.Module):
    """Graph Convolution Layer"""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.activation = nn.ReLU()

    def forward(self, x, edge_index):
        """
        x: node features [num_nodes, in_features]
        edge_index: [2, num_edges]
        """
        # Message passing: aggregate neighbor features
        row, col = edge_index

        # Simple mean aggregation
        x_transformed = self.linear(x)

        # Aggregate messages from neighbors
        num_nodes = x.size(0)
        aggregated = torch.zeros_like(x_transformed)

        for i in range(num_nodes):
            neighbors = col[row == i]
            if len(neighbors) > 0:
                neighbor_features = x_transformed[neighbors]
                aggregated[i] = neighbor_features.mean(dim=0)
            else:
                aggregated[i] = x_transformed[i]

        return self.activation(aggregated + x_transformed)


class GNNDQN(nn.Module):
    """Graph Neural Network + DQN"""

    def __init__(self, node_features=9, hidden_dim=64, num_actions=5):
        super().__init__()

        # Graph convolution layers
        self.conv1 = GraphConvLayer(node_features, hidden_dim)
        self.conv2 = GraphConvLayer(hidden_dim, hidden_dim)
        self.conv3 = GraphConvLayer(hidden_dim, hidden_dim)

        # Global pooling and final layers
        self.global_pool = nn.AdaptiveMaxPool1d(1)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, num_actions)

        self.dropout = nn.Dropout(0.1)

    def forward(self, node_features, edge_index):
        # Graph convolutions
        x = self.conv1(node_features, edge_index)
        x = self.conv2(x, edge_index)
        x = self.conv3(x, edge_index)

        # Global pooling (take max over all nodes)
        x = x.max(dim=0, keepdim=True)[0]  # [1, hidden_dim]

        # Final MLP
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        return x


class GNNDQNAgent:
    """GNN-DQN Agent for Wumpus World"""

    def __init__(self, lr=1e-3, gamma=0.99, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Networks
        self.q_network = GNNDQN().to(self.device)
        self.target_network = GNNDQN().to(self.device)
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)

        # Hyperparameters
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min

        # Experience replay
        self.memory = deque(maxlen=10000)
        self.batch_size = 32

        # Update target network initially
        self.update_target_network()

    def update_target_network(self):
        """Copy weights from main network to target network"""
        self.target_network.load_state_dict(self.q_network.state_dict())

    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay buffer"""
        self.memory.append(Experience(state, action, reward, next_state, done))

    def act(self, state, training=True):
        """Choose action using epsilon-greedy policy"""
        if training and random.random() <= self.epsilon:
            return random.choice(range(5))  # 5 actions

        with torch.no_grad():
            node_features = state['node_features'].to(self.device)
            edge_index = state['edge_index'].to(self.device)
            q_values = self.q_network(node_features, edge_index)
            return q_values.argmax().item()

    def replay(self):
        """Train the network on a batch of experiences"""
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)

        states = [e.state for e in batch]
        actions = torch.LongTensor([e.action for e in batch]).to(self.device)
        rewards = torch.FloatTensor([e.reward for e in batch]).to(self.device)
        next_states = [e.next_state for e in batch]
        dones = torch.BoolTensor([e.done for e in batch]).to(self.device)

        # Current Q values
        current_q_values = []
        for state in states:
            node_features = state['node_features'].to(self.device)
            edge_index = state['edge_index'].to(self.device)
            q_vals = self.q_network(node_features, edge_index)
            current_q_values.append(q_vals)

        current_q_values = torch.cat(current_q_values, dim=0)
        current_q_values = current_q_values.gather(1, actions.unsqueeze(1))

        # Next Q values from target network
        next_q_values = []
        for next_state in next_states:
            if next_state is not None:
                node_features = next_state['node_features'].to(self.device)
                edge_index = next_state['edge_index'].to(self.device)
                with torch.no_grad():
                    q_vals = self.target_network(node_features, edge_index)
                    next_q_values.append(q_vals.max(1)[0])
            else:
                next_q_values.append(torch.tensor(0.0).to(self.device))

        next_q_values = torch.stack(next_q_values)
        target_q_values = rewards + (self.gamma * next_q_values * ~dones)

        # Compute loss
        loss = F.mse_loss(current_q_values.squeeze(), target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Decay epsilon
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


def train_agent(episodes=2000, max_steps=100):
    """Train the GNN-DQN agent"""
    env = WumpusWorld(size=4)
    agent = GNNDQNAgent()

    scores = []
    wins = 0

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0

        for step in range(max_steps):
            action = agent.act(state)
            next_state, reward, done, info = env.step(action)

            agent.remember(state, action, reward, next_state if not done else None, done)
            state = next_state
            total_reward += reward

            if done:
                if env.has_gold and env.agent_pos == [0, 0]:
                    wins += 1
                break

        # Train the agent
        if len(agent.memory) > agent.batch_size:
            agent.replay()

        # Update target network every 100 episodes
        if episode % 100 == 0:
            agent.update_target_network()

        scores.append(total_reward)

        if episode % 100 == 0:
            avg_score = np.mean(scores[-100:])
            win_rate = wins / (episode + 1) * 100
            print(
                f"Episode {episode}, Avg Score: {avg_score:.2f}, Win Rate: {win_rate:.1f}%, Epsilon: {agent.epsilon:.3f}")

    return agent, scores


def test_agent(agent, episodes=100):
    """Test the trained agent"""
    env = WumpusWorld(size=4)
    wins = 0
    total_steps = 0

    for episode in range(episodes):
        state = env.reset()
        steps = 0

        for step in range(100):
            action = agent.act(state, training=False)
            state, reward, done, info = env.step(action)
            steps += 1

            if done:
                if env.has_gold and env.agent_pos == [0, 0]:
                    wins += 1
                break

        total_steps += steps

    win_rate = wins / episodes * 100
    avg_steps = total_steps / episodes
    print(f"\nTest Results: Win Rate: {win_rate:.1f}%, Avg Steps: {avg_steps:.1f}")

    return win_rate


if __name__ == "__main__":
    print("Training GNN-DQN Agent for Wumpus World...")
    agent, scores = train_agent(episodes=2000)

    print("Testing trained agent...")
    test_agent(agent, episodes=100)

    # Plot training progress
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(scores)
    plt.title('Training Scores')
    plt.xlabel('Episode')
    plt.ylabel('Score')

    plt.subplot(1, 2, 2)
    # Moving average
    window = 100
    moving_avg = [np.mean(scores[max(0, i - window):i + 1]) for i in range(len(scores))]
    plt.plot(moving_avg)
    plt.title('Moving Average Score')
    plt.xlabel('Episode')
    plt.ylabel('Average Score')

    plt.tight_layout()
    plt.show()