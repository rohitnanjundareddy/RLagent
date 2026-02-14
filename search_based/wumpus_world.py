import random
import numpy as np
from typing import Tuple, Dict, List


class WumpusWorld:
    """4x4 Wumpus World Environment"""

    def __init__(self, seed=None):
        self.score = None
        self.steps = None
        self.has_gold = None
        self.has_arrow = None
        self.agent_dir = None
        self.agent_pos = None
        self.grid = None
        self.wumpus_pos = None
        self.wumpus_alive = None
        self.gold_pos = None
        self.pit_positions = None
        self.done = None
        if seed:
            random.seed(seed)
            np.random.seed(seed)

        self.grid_size = 4
        self.max_steps = 50

        # Action constants
        self.UP = 0
        self.DOWN = 1
        self.LEFT = 2
        self.RIGHT = 3
        self.GRAB = 4
        self.SHOOT = 5
        self.NO_OP = 6

        self.action_names = {
            0: "UP", 1: "DOWN", 2: "LEFT",
            3: "RIGHT", 4: "GRAB", 5: "SHOOT", 6: "NO_OP"
        }

        self.reset()

    def reset(self) -> Dict:
        """Generate new random Wumpus world"""
        self.grid = [[[] for _ in range(4)] for _ in range(4)]

        # Place wumpus (not at start)
        positions = [(i, j) for i in range(4) for j in range(4) if (i, j) != (3, 0)]
        wumpus_pos = random.choice(positions)
        self.grid[wumpus_pos[0]][wumpus_pos[1]].append('W')
        self.wumpus_pos = wumpus_pos
        self.wumpus_alive = True
        positions.remove(wumpus_pos)

        # Place 2 pits
        self.pit_positions = []
        for _ in range(2):
            pit_pos = random.choice(positions)
            self.grid[pit_pos[0]][pit_pos[1]].append('P')
            self.pit_positions.append(pit_pos)
            positions.remove(pit_pos)

        # Place gold (not in pit)
        gold_candidates = [p for p in positions if 'P' not in self.grid[p[0]][p[1]]]
        gold_pos = random.choice(gold_candidates)
        self.grid[gold_pos[0]][gold_pos[1]].append('G')
        self.gold_pos = gold_pos

        # Agent state
        self.agent_pos = [3, 0]
        self.agent_dir = self.RIGHT
        self.has_arrow = True
        self.has_gold = False
        self.steps = 0
        self.score = 0
        self.done = False

        return self._get_observation()

    def _get_observation(self) -> Dict:
        """Get current observations"""
        i, j = self.agent_pos

        breeze = False
        stench = False
        glitter = False
        bump = False
        scream = False

        # Check for breeze (adjacent pit)
        for di, dj in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            ni, nj = i + di, j + dj
            if 0 <= ni < 4 and 0 <= nj < 4:
                if 'P' in self.grid[ni][nj]:
                    breeze = True

        # Check for stench (adjacent wumpus)
        if self.wumpus_alive:
            for di, dj in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                ni, nj = i + di, j + dj
                if 0 <= ni < 4 and 0 <= nj < 4:
                    if (ni, nj) == self.wumpus_pos:
                        stench = True

        # Check for glitter (on gold)
        if tuple(self.agent_pos) == self.gold_pos and not self.has_gold:
            glitter = True

        return {
            'breeze': breeze,
            'stench': stench,
            'glitter': glitter,
            'bump': bump,
            'scream': scream,
            'position': self.agent_pos.copy(),
            'score': self.score,
            'done': self.done
        }

    def step(self, action: int) -> Tuple[Dict, float, bool]:
        """Execute action and return (observation, reward, done)"""
        reward = -1  # Step cost
        self.steps += 1
        scream = False  # Track scream for this step

        if action in [self.UP, self.DOWN, self.LEFT, self.RIGHT]:
            old_pos = self.agent_pos.copy()

            # Move
            if action == self.UP:
                self.agent_pos[0] = max(0, self.agent_pos[0] - 1)
                self.agent_dir = self.UP
            elif action == self.DOWN:
                self.agent_pos[0] = min(3, self.agent_pos[0] + 1)
                self.agent_dir = self.DOWN
            elif action == self.LEFT:
                self.agent_pos[1] = max(0, self.agent_pos[1] - 1)
                self.agent_dir = self.LEFT
            elif action == self.RIGHT:
                self.agent_pos[1] = min(3, self.agent_pos[1] + 1)
                self.agent_dir = self.RIGHT

            # Check death
            pos_tuple = tuple(self.agent_pos)
            if pos_tuple in self.pit_positions:
                reward = -1000
                self.done = True
            elif pos_tuple == self.wumpus_pos and self.wumpus_alive:
                reward = -1000
                self.done = True

        elif action == self.GRAB:
            if tuple(self.agent_pos) == self.gold_pos and not self.has_gold:
                self.has_gold = True
                reward = 1000

                # Win if back at start with gold
                if self.agent_pos == [3, 0]:
                    self.done = True

        elif action == self.SHOOT:
            if self.has_arrow:
                self.has_arrow = False
                reward = -10

                # FIXED: Use agent_dir to determine shooting direction
                i, j = self.agent_pos

                if self.agent_dir == self.UP:
                    targets = [(x, j) for x in range(i - 1, -1, -1)]  # Above agent
                elif self.agent_dir == self.DOWN:
                    targets = [(x, j) for x in range(i + 1, 4)]  # Below agent
                elif self.agent_dir == self.LEFT:
                    targets = [(i, y) for y in range(j - 1, -1, -1)]  # Left of agent
                elif self.agent_dir == self.RIGHT:
                    targets = [(i, y) for y in range(j + 1, 4)]  # Right of agent
                else:
                    targets = []  # Fallback

                # Check if wumpus is hit
                if self.wumpus_pos in targets:
                    self.wumpus_alive = False
                    scream = True
                    reward += 50  # Bonus for killing wumpus

        # Timeout
        if self.steps >= self.max_steps:
            self.done = True

        # Win condition
        if self.has_gold and self.agent_pos == [3, 0]:
            self.done = True

        self.score += reward
        obs = self._get_observation()
        obs['scream'] = scream  # Add scream to observation

        return obs, reward, self.done

    def render(self):
        """Print grid"""
        print("\n" + "=" * 40)
        for i in range(4):
            row = []
            for j in range(4):
                cell = ""
                if [i, j] == self.agent_pos:
                    cell += "A"
                if 'W' in self.grid[i][j] and self.wumpus_alive:
                    cell += "W"
                if 'P' in self.grid[i][j]:
                    cell += "P"
                if 'G' in self.grid[i][j] and not self.has_gold:
                    cell += "G"
                if not cell:
                    cell = "."
                row.append(cell.ljust(3))
            print(" | ".join(row))
        print(f"Score: {self.score}, Steps: {self.steps}")
        print("=" * 40)

    def print_world(self, show_hidden=False):
        print("\n" + "=" * 60)
        print("WUMPUS WORLD STATE")
        print("=" * 60)

        # Print grid
        print("\nGrid Layout:")
        print("  ", end="")
        for j in range(4):
            print(f"  {j}  ", end="")
        print()

        for i in range(4):
            print(f"{i} ", end="")
            for j in range(4):
                cell_content = []

                # Agent
                if [i, j] == self.agent_pos:
                    if self.agent_dir == self.UP:
                        cell_content.append("A↑")
                    elif self.agent_dir == self.DOWN:
                        cell_content.append("A↓")
                    elif self.agent_dir == self.LEFT:
                        cell_content.append("A←")
                    elif self.agent_dir == self.RIGHT:
                        cell_content.append("A→")
                    else:
                        cell_content.append("A")

                # Show hidden items if requested
                if show_hidden:
                    if 'W' in self.grid[i][j] and self.wumpus_alive:
                        cell_content.append("W")
                    if 'P' in self.grid[i][j]:
                        cell_content.append("P")
                    if 'G' in self.grid[i][j] and not self.has_gold:
                        cell_content.append("G")
                else:
                    # Only show gold if visible
                    if 'G' in self.grid[i][j] and not self.has_gold and tuple([i, j]) == self.agent_pos:
                        cell_content.append("G")

                # Format cell
                if cell_content:
                    cell_str = "".join(cell_content)
                else:
                    cell_str = "."

                print(f"[{cell_str:^4}]", end="")
            print(f" {i}")

        print("  ", end="")
        for j in range(4):
            print(f"  {j}  ", end="")
        print()

        print("=" * 60 + "\n")
