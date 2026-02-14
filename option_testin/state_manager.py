import numpy as np
from typing import Dict, List, Tuple


class StateManager:
    """
    Manages belief state and validates actions
    Encourages exploration with calculated risk
    """

    def __init__(self, grid_size=4):
        self.grid_size = grid_size
        self.reset()

    def reset(self):
        """Initialize state"""
        self.state_dict = {
            'visited': [[3, 0]],
            'agent_position': [3, 0],
            'pit_possible': [],
            'wumpus_possible': [],
            'safe_positions': [[3, 0]],
            'confirmed_pits': [],
            'gold_confirmed': [],
            'confirmed_wumpus': []
        }

        self.move_history = [[3, 0]]
        self.exploration_score = np.ones((4, 4)) * 1.0  # Encourage unvisited cells
        self.exploration_score[3, 0] = 0.0

    def update(self, position: List[int], breeze: bool, stench: bool,
               glitter: bool, bump: bool):
        """Update beliefs from observations"""
        i, j = position

        # Update agent position
        self.state_dict['agent_position'] = position

        # Add to visited
        if position not in self.state_dict['visited']:
            self.state_dict['visited'].append(position)
            self.exploration_score[i, j] = 0.0

        # Add to move history
        self.move_history.append(position)

        # Current cell is safe
        if position not in self.state_dict['safe_positions']:
            self.state_dict['safe_positions'].append(position)

        # Remove from possible dangers
        if position in self.state_dict['pit_possible']:
            self.state_dict['pit_possible'].remove(position)
        if position in self.state_dict['wumpus_possible']:
            self.state_dict['wumpus_possible'].remove(position)

        # Get neighbors
        neighbors = self._get_neighbors(i, j)

        # Update pit beliefs
        if breeze:
            # At least one neighbor has pit
            for ni, nj in neighbors:
                if [ni, nj] not in self.state_dict['visited']:
                    if [ni, nj] not in self.state_dict['pit_possible']:
                        self.state_dict['pit_possible'].append([ni, nj])
        else:
            # No pits in neighbors
            for ni, nj in neighbors:
                if [ni, nj] in self.state_dict['pit_possible']:
                    self.state_dict['pit_possible'].remove([ni, nj])
                if [ni, nj] not in self.state_dict['safe_positions']:
                    self.state_dict['safe_positions'].append([ni, nj])

        # Update wumpus beliefs
        if stench:
            for ni, nj in neighbors:
                if [ni, nj] not in self.state_dict['visited']:
                    if [ni, nj] not in self.state_dict['wumpus_possible']:
                        self.state_dict['wumpus_possible'].append([ni, nj])
        else:
            for ni, nj in neighbors:
                if [ni, nj] in self.state_dict['wumpus_possible']:
                    self.state_dict['wumpus_possible'].remove([ni, nj])
                if [ni, nj] not in self.state_dict['safe_positions']:
                    self.state_dict['safe_positions'].append([ni, nj])

        # Update gold
        if glitter:
            self.state_dict['gold_confirmed'] = [position]

    def _get_neighbors(self, i: int, j: int) -> List[Tuple[int, int]]:
        """Get valid neighbors"""
        neighbors = []
        for di, dj in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            ni, nj = i + di, j + dj
            if 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
                neighbors.append((ni, nj))
        return neighbors

    def validate_action(self, action: int) -> Tuple[bool, float, str]:
        """Validate action with risk-reward analysis"""
        next_pos = self._simulate_action(self.state_dict['agent_position'], action)

        if next_pos is None:
            return False, 1.0, "out_of_bounds"

        ni, nj = next_pos

        if next_pos in self.state_dict['confirmed_pits']:
            return False, 1.0, "confirmed_pit"
        if next_pos in self.state_dict['confirmed_wumpus']:
            return False, 1.0, "confirmed_wumpus"

        if next_pos in self.state_dict['safe_positions']:
            exploration_bonus = self.exploration_score[ni, nj]
            return True, 0.0 - exploration_bonus, "safe"

        is_pit_possible = next_pos in self.state_dict['pit_possible']
        is_wumpus_possible = next_pos in self.state_dict['wumpus_possible']

        if is_pit_possible or is_wumpus_possible:
            neighbors = self._get_neighbors(ni, nj)
            danger_count = 0

            # FIXED: Convert tuples to lists for comparison
            for neighbor in neighbors:
                neighbor_list = list(neighbor)
                if (neighbor_list in self.state_dict['pit_possible'] or
                        neighbor_list in self.state_dict['wumpus_possible']):
                    danger_count += 1

            total_neighbors = len(neighbors)
            danger_prob = danger_count / max(total_neighbors, 1)
            exploration_bonus = self.exploration_score[ni, nj] * 0.5
            risk_score = danger_prob - exploration_bonus

            has_safe_alternatives = self._has_safe_alternatives(
                self.state_dict['agent_position']
            )

            if risk_score < 0.4 and exploration_bonus > 0.3:
                return True, risk_score, "calculated_risk"
            elif has_safe_alternatives:
                return True, risk_score, "risky_but_escapable"
            else:
                return False, risk_score, "too_risky"

        exploration_bonus = self.exploration_score[ni, nj] * 0.7
        return True, 0.3 - exploration_bonus, "unknown_exploration"

    def reset(self):
        """Initialize state"""
        self.state_dict = {
            'visited': [[3, 0]],
            'agent_position': [3, 0],
            'pit_possible': [],
            'wumpus_possible': [],
            'safe_positions': [[3, 0]],
            'confirmed_pits': [],
            'gold_confirmed': [],
            'confirmed_wumpus': []
        }

        self.move_history = [[3, 0]]
        # FIXED: Use grid_size parameter
        self.exploration_score = np.ones((self.grid_size, self.grid_size)) * 1.0
        self.exploration_score[3, 0] = 0.0

    def _simulate_action(self, position: List[int], action: int) -> List[int]:
        """Simulate next position"""
        i, j = position

        if action == 0:  # UP
            ni, nj = i - 1, j
        elif action == 1:  # DOWN
            ni, nj = i + 1, j
        elif action == 2:  # LEFT
            ni, nj = i, j - 1
        elif action == 3:  # RIGHT
            ni, nj = i, j + 1
        else:
            return position  # No movement

        # Check bounds
        if 0 <= ni < self.grid_size and 0 <= nj < self.grid_size:
            return [ni, nj]
        return None

    def _has_safe_alternatives(self, position: List[int]) -> bool:
        """Check if safe moves exist from position"""
        for action in range(4):  # UP, DOWN, LEFT, RIGHT
            next_pos = self._simulate_action(position, action)
            if (next_pos and
                    next_pos in self.state_dict['safe_positions'] and
                    next_pos not in self.state_dict['pit_possible'] and
                    next_pos not in self.state_dict['wumpus_possible']):
                return True
        return False

    def is_stuck_loop(self) -> bool:
        """Detect if agent stuck in loop"""
        if len(self.move_history) < 6:
            return False

        recent = self.move_history[-6:]
        unique = set(tuple(p) for p in recent)

        # Stuck if only 2-3 positions in last 6 moves
        return len(unique) <= 3

    def get_exploration_target(self) -> List[int]:
        """Get best unvisited cell to explore"""
        max_score = -1
        best_target = None

        for i in range(self.grid_size):
            for j in range(self.grid_size):
                if [i, j] not in self.state_dict['visited']:
                    score = self.exploration_score[i, j]

                    # Bonus if adjacent to safe cells
                    neighbors = self._get_neighbors(i, j)
                    safe_neighbors = sum(
                        1 for n in neighbors
                        if list(n) in self.state_dict['safe_positions']
                    )
                    score += safe_neighbors * 0.2

                    if score > max_score:
                        max_score = score
                        best_target = [i, j]

        return best_target

    def to_tensor(self):
        """Convert state_dict to tensor (8, 4, 4)"""
        import torch
        tensor = torch.zeros(8, self.grid_size, self.grid_size)

        # Channel 0: Visited
        for pos in self.state_dict['visited']:
            tensor[0, pos[0], pos[1]] = 1

        # Channel 1: Agent position
        i, j = self.state_dict['agent_position']
        tensor[1, i, j] = 1

        # Channel 2: Pit possible
        for pos in self.state_dict['pit_possible']:
            tensor[2, pos[0], pos[1]] = 1

        # Channel 3: Wumpus possible
        for pos in self.state_dict['wumpus_possible']:
            tensor[3, pos[0], pos[1]] = 1

        # Channel 4: Safe positions
        for pos in self.state_dict['safe_positions']:
            tensor[4, pos[0], pos[1]] = 1

        # Channel 5: Confirmed pits
        for pos in self.state_dict['confirmed_pits']:
            tensor[5, pos[0], pos[1]] = 1

        # Channel 6: Gold confirmed
        for pos in self.state_dict['gold_confirmed']:
            tensor[6, pos[0], pos[1]] = 1

        # Channel 7: Confirmed wumpus
        for pos in self.state_dict['confirmed_wumpus']:
            tensor[7, pos[0], pos[1]] = 1

        return tensor