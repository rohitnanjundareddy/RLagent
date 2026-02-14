import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class EmbeddingNetwork(nn.Module):
    """State embedding network"""

    def __init__(self, grid_size=4, embedding_dim=64):
        super().__init__()

        self.conv1 = nn.Conv2d(8, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        self.fc1 = nn.Linear(64 * grid_size * grid_size, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, embedding_dim)

    def forward(self, x):
        """
        x: (batch, 8, 4, 4)
        Returns: (batch, embedding_dim) normalized
        """
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        # L2 normalize
        x = F.normalize(x, p=2, dim=1)
        return x


class PrototypeManager:
    """Manages prototypes for few-shot adaptation"""

    def __init__(self, embedding_net, categories):
        self.embedding_net = embedding_net
        self.categories = categories
        self.prototypes = {}

    def compute_prototypes(self, support_episodes):
        """
        Compute prototypes from support episodes

        support_episodes: List of (state_tensor, label) tuples
        """
        category_embeddings = {cat: [] for cat in self.categories}

        for state_tensor, label in support_episodes:
            if label in category_embeddings:
                with torch.no_grad():
                    embedding = self.embedding_net(state_tensor.unsqueeze(0))
                    category_embeddings[label].append(embedding.squeeze(0))

        # Compute prototypes
        self.prototypes = {}
        for category, embeddings in category_embeddings.items():
            if embeddings:
                prototype = torch.stack(embeddings).mean(dim=0)
                self.prototypes[category] = prototype
            else:
                # No examples, use zero vector
                self.prototypes[category] = torch.zeros(
                    self.embedding_net.fc3.out_features
                )

    def get_similarities(self, state_tensor):
        """Get cosine similarities to all prototypes"""
        with torch.no_grad():
            embedding = self.embedding_net(state_tensor.unsqueeze(0)).squeeze(0)

        similarities = {}
        for category, prototype in self.prototypes.items():
            sim = torch.dot(embedding, prototype).item()
            similarities[category] = sim

        return similarities

final_model_maml
class Option(nn.Module):
    """Option with policy and termination"""

    def __init__(self, name, n_actions=7, embedding_dim=64, n_categories=5):
        super().__init__()
        self.name = name
        self.embedding_dim = embedding_dim
        self.n_categories = n_categories

        input_dim = embedding_dim + n_categories

        self.policy_net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions)
        )

        self.termination_net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, embedding, similarities):
        # FIXED: Create tensor on same device as embedding
        sim_vector = torch.tensor(
            [similarities[cat] for cat in sorted(similarities.keys())],
            device=embedding.device,
            dtype=embedding.dtype
        )
        policy_input = torch.cat([embedding, sim_vector])

        action_logits = self.policy_net(policy_input)
        termination_prob = self.termination_net(policy_input)

        return action_logits, termination_prob

    def get_action(self, embedding, similarities):
        action_logits, _ = self.forward(embedding, similarities)
        dist = Categorical(logits=action_logits)
        action = dist.sample()
        return action.item(), dist.log_prob(action)

    def should_terminate(self, embedding, similarities):
        _, termination_prob = self.forward(embedding, similarities)
        return termination_prob.item() > 0.5


class MetaPolicy(nn.Module):
    """Selects which option to execute"""

    def __init__(self, embedding_dim=64, n_categories=5, n_options=5):
        super().__init__()

        input_dim = embedding_dim + n_categories

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_options)
        )

    def forward(self, embedding, similarities):
        # FIXED: Create tensor on same device as embedding
        sim_vector = torch.tensor(
            [similarities[cat] for cat in sorted(similarities.keys())],
            device=embedding.device,
            dtype=embedding.dtype
        )
        policy_input = torch.cat([embedding, sim_vector])

        option_logits = self.network(policy_input)
        return option_logits

    def select_option(self, embedding, similarities):
        option_logits = self.forward(embedding, similarities)
        dist = Categorical(logits=option_logits)
        option_idx = dist.sample()
        return option_idx.item(), dist.log_prob(option_idx)