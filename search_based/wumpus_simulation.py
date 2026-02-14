import numpy as np
from typing import Dict, List
import time
from wumpus_world import WumpusWorld
from agent_function import AgentFunction, Action


class TransferPercept:
    """Wrapper class to convert WumpusWorld observations to agent percepts"""
    
    def __init__(self, obs: Dict, last_obs: Dict = None):
        self.obs = obs
        self.last_obs = last_obs if last_obs else obs
    
    def get_bump(self) -> bool:
        """Detect if agent bumped into wall (position didn't change)"""
        return self.obs.get('bump', False)
    
    def get_glitter(self) -> bool:
        return self.obs.get('glitter', False)
    
    def get_breeze(self) -> bool:
        return self.obs.get('breeze', False)
    
    def get_stench(self) -> bool:
        return self.obs.get('stench', False)
    
    def get_scream(self) -> bool:
        return self.obs.get('scream', False)


class WumpusSimulation:
    """Simulator for running multiple Wumpus World episodes"""
    
    def __init__(self):
        self.stats = {
            'total_episodes': 0,
            'wins': 0,
            'deaths_by_pit': 0,
            'deaths_by_wumpus': 0,
            'timeouts': 0,
            'total_score': 0,
            'total_steps': 0,
            'gold_found': 0,
            'wumpus_killed': 0,
            'scores': [],
            'steps_per_episode': []
        }
        # Track agent's internal orientation for action mapping
        self.agent_orientation = None
    
    def run_episode(self, env: WumpusWorld, agent: AgentFunction, 
                   verbose: bool = False, render: bool = False) -> Dict:
        """Run a single episode"""
        obs = env.reset()
        last_obs = obs.copy()
        agent.__init__()  # Reset agent state
        
        # Initialize agent orientation tracking
        # Agent starts at (3,0) facing RIGHT
        from agent_function import Direction
        self.agent_orientation = Direction.RIGHT
        
        episode_stats = {
            'win': False,
            'death_by_pit': False,
            'death_by_wumpus': False,
            'timeout': False,
            'gold_found': False,
            'wumpus_killed': False,
            'steps': 0,
            'score': 0
        }
        
        if render:
            env.print_world(show_hidden=True)
            print(f"Initial observation: {obs}")
        
        while not env.done:
            # Create percept object for agent
            percept = TransferPercept(obs, last_obs)
            
            # Get agent's action
            agent_action = agent.process(percept)
            
            # Map agent action to environment action
            env_action = self._map_action_to_env(agent_action, agent)
            
            if verbose:
                print(f"\nStep {env.steps + 1}:")
                print(f"  Position: {env.agent_pos}, Direction: {env.action_names.get(env.agent_dir, 'Unknown')}")
                print(f"  Percepts: Breeze={obs['breeze']}, Stench={obs['stench']}, "
                      f"Glitter={obs['glitter']}, Scream={obs['scream']}")
                print(f"  Agent chose: {self._get_action_name(agent_action)} "
                      f"(orientation: {agent.agent_state.orientation.name})")
                if env_action is not None:
                    print(f"  Env action: {env.action_names.get(env_action, 'Unknown')}")
            
            # Execute action in environment
            if env_action is not None:
                last_obs = obs.copy()
                obs, reward, done = env.step(env_action)
                
                if render:
                    env.print_world(show_hidden=True)
                    print(f"Reward: {reward}, Score: {env.score}, Done: {done}")
                
                # Track episode events
                if env.has_gold:
                    episode_stats['gold_found'] = True
                
                if obs['scream']:
                    episode_stats['wumpus_killed'] = True
                
                # Check for terminal states
                if done:
                    if env.has_gold and env.agent_pos == [3, 0]:
                        episode_stats['win'] = True
                        if verbose:
                            print("\n🎉 AGENT WON! Got gold and returned to start!")
                    elif tuple(env.agent_pos) in env.pit_positions:
                        episode_stats['death_by_pit'] = True
                        if verbose:
                            print("\n💀 Agent fell into a pit!")
                    elif tuple(env.agent_pos) == env.wumpus_pos and env.wumpus_alive:
                        episode_stats['death_by_wumpus'] = True
                        if verbose:
                            print("\n💀 Agent was eaten by Wumpus!")
                    elif env.steps >= env.max_steps:
                        episode_stats['timeout'] = True
                        if verbose:
                            print("\n⏱️ Episode timeout!")
        
        episode_stats['steps'] = env.steps
        episode_stats['score'] = env.score
        
        return episode_stats
    
    def _map_action_to_env(self, agent_action: int, agent: AgentFunction) -> int:
        """Map agent's relative actions to environment's absolute actions"""
        from agent_function import Direction
        
        # Get agent's current orientation
        agent_dir = agent.agent_state.orientation
        
        # Agent Action: GO_FORWARD (1) - move in direction agent is facing
        if agent_action == Action.GO_FORWARD:
            # Convert agent's direction to environment action
            if agent_dir == Direction.UP:
                return 0  # UP
            elif agent_dir == Direction.DOWN:
                return 1  # DOWN
            elif agent_dir == Direction.LEFT:
                return 2  # LEFT
            elif agent_dir == Direction.RIGHT:
                return 3  # RIGHT
        
        # Agent Action: TURN_RIGHT (2) or TURN_LEFT (3) - agent handles internally, no env action
        elif agent_action == Action.TURN_RIGHT or agent_action == Action.TURN_LEFT:
            # Agent updates its orientation internally, no action needed in environment
            return None
        
        # Agent Action: GRAB (4)
        elif agent_action == Action.GRAB:
            return 4  # GRAB
        
        # Agent Action: SHOOT (5)
        elif agent_action == Action.SHOOT:
            return 5  # SHOOT
        
        # Agent Action: NO_OP (6)
        elif agent_action == Action.NO_OP:
            return 6  # NO_OP
        
        return None
    
    def _get_action_name(self, action: int) -> str:
        """Get human-readable action name"""
        action_names = {
            1: "GO_FORWARD",
            2: "TURN_RIGHT", 
            3: "TURN_LEFT",
            4: "GRAB",
            5: "SHOOT",
            6: "NO_OP"
        }
        return action_names.get(action, f"UNKNOWN({action})")
    
    def run_simulation(self, num_episodes: int = 10000, 
                      verbose_every: int = 1000,
                      render_first: bool = False) -> Dict:
        """Run multiple episodes and collect statistics"""
        print(f"Starting simulation with {num_episodes} episodes...")
        print("=" * 70)
        
        start_time = time.time()
        
        for episode in range(num_episodes):
            env = WumpusWorld(seed=None)  # Random seed for each episode
            agent = AgentFunction()
            
            # Render first episode if requested
            should_render = render_first and episode == 0
            should_verbose = (episode % verbose_every == 0) or should_render
            
            if should_verbose:
                print(f"\n{'='*70}")
                print(f"Episode {episode + 1}/{num_episodes}")
                print(f"{'='*70}")
            
            # Run episode
            episode_stats = self.run_episode(env, agent, 
                                            verbose=should_verbose,
                                            render=should_render)
            
            # Update statistics
            self.stats['total_episodes'] += 1
            self.stats['total_score'] += episode_stats['score']
            self.stats['total_steps'] += episode_stats['steps']
            self.stats['scores'].append(episode_stats['score'])
            self.stats['steps_per_episode'].append(episode_stats['steps'])
            
            if episode_stats['win']:
                self.stats['wins'] += 1
            if episode_stats['death_by_pit']:
                self.stats['deaths_by_pit'] += 1
            if episode_stats['death_by_wumpus']:
                self.stats['deaths_by_wumpus'] += 1
            if episode_stats['timeout']:
                self.stats['timeouts'] += 1
            if episode_stats['gold_found']:
                self.stats['gold_found'] += 1
            if episode_stats['wumpus_killed']:
                self.stats['wumpus_killed'] += 1
            
            # Print progress
            if (episode + 1) % verbose_every == 0:
                elapsed = time.time() - start_time
                eps_per_sec = (episode + 1) / elapsed
                print(f"\nProgress: {episode + 1}/{num_episodes} "
                      f"({(episode + 1) / num_episodes * 100:.1f}%) "
                      f"- {eps_per_sec:.1f} eps/sec")
                self._print_interim_stats()
        
        elapsed_time = time.time() - start_time
        print(f"\n{'='*70}")
        print(f"Simulation completed in {elapsed_time:.2f} seconds")
        print(f"Average speed: {num_episodes / elapsed_time:.1f} episodes/second")
        print(f"{'='*70}")
        
        return self.stats
    
    def _print_interim_stats(self):
        """Print current statistics"""
        total = self.stats['total_episodes']
        if total == 0:
            return
        
        print(f"\nCurrent Statistics:")
        print(f"  Win Rate: {self.stats['wins'] / total * 100:.2f}% ({self.stats['wins']}/{total})")
        print(f"  Deaths by Pit: {self.stats['deaths_by_pit'] / total * 100:.2f}%")
        print(f"  Deaths by Wumpus: {self.stats['deaths_by_wumpus'] / total * 100:.2f}%")
        print(f"  Timeouts: {self.stats['timeouts'] / total * 100:.2f}%")
        print(f"  Gold Found: {self.stats['gold_found'] / total * 100:.2f}%")
        print(f"  Wumpus Killed: {self.stats['wumpus_killed'] / total * 100:.2f}%")
        print(f"  Avg Score: {self.stats['total_score'] / total:.2f}")
        print(f"  Avg Steps: {self.stats['total_steps'] / total:.2f}")
    
    def print_final_statistics(self):
        """Print comprehensive final statistics"""
        total = self.stats['total_episodes']
        if total == 0:
            print("No episodes run!")
            return
        
        print("\n" + "=" * 70)
        print("FINAL SIMULATION STATISTICS")
        print("=" * 70)
        
        print(f"\nTotal Episodes: {total}")
        print(f"\nOutcome Distribution:")
        print(f"  ✓ Wins (Got gold & returned): {self.stats['wins']:5d} ({self.stats['wins'] / total * 100:6.2f}%)")
        print(f"  ✗ Deaths by Pit:              {self.stats['deaths_by_pit']:5d} ({self.stats['deaths_by_pit'] / total * 100:6.2f}%)")
        print(f"  ✗ Deaths by Wumpus:           {self.stats['deaths_by_wumpus']:5d} ({self.stats['deaths_by_wumpus'] / total * 100:6.2f}%)")
        print(f"  ⏱ Timeouts:                   {self.stats['timeouts']:5d} ({self.stats['timeouts'] / total * 100:6.2f}%)")
        
        print(f"\nPerformance Metrics:")
        print(f"  Gold Found Rate:   {self.stats['gold_found'] / total * 100:6.2f}%")
        print(f"  Wumpus Kill Rate:  {self.stats['wumpus_killed'] / total * 100:6.2f}%")
        
        print(f"\nScore Statistics:")
        print(f"  Total Score:       {self.stats['total_score']:8.0f}")
        print(f"  Average Score:     {self.stats['total_score'] / total:8.2f}")
        print(f"  Max Score:         {max(self.stats['scores']):8.0f}")
        print(f"  Min Score:         {min(self.stats['scores']):8.0f}")
        print(f"  Std Dev:           {np.std(self.stats['scores']):8.2f}")
        
        print(f"\nStep Statistics:")
        print(f"  Total Steps:       {self.stats['total_steps']:8d}")
        print(f"  Average Steps:     {self.stats['total_steps'] / total:8.2f}")
        print(f"  Max Steps:         {max(self.stats['steps_per_episode']):8d}")
        print(f"  Min Steps:         {min(self.stats['steps_per_episode']):8d}")
        print(f"  Std Dev:           {np.std(self.stats['steps_per_episode']):8.2f}")
        
        # Score percentiles
        scores = sorted(self.stats['scores'])
        print(f"\nScore Percentiles:")
        print(f"  25th percentile:   {np.percentile(scores, 25):8.2f}")
        print(f"  50th percentile:   {np.percentile(scores, 50):8.2f}")
        print(f"  75th percentile:   {np.percentile(scores, 75):8.2f}")
        print(f"  90th percentile:   {np.percentile(scores, 90):8.2f}")
        print(f"  95th percentile:   {np.percentile(scores, 95):8.2f}")
        
        print("\n" + "=" * 70)


def main():
    """Main function to run the simulation"""
    # Create simulator
    simulator = WumpusSimulation()
    
    # Run simulation
    # Set render_first=True to see the first episode in detail
    stats = simulator.run_simulation(
        num_episodes=10000,
        verbose_every=1000,
        render_first=False  # Set to True to see first episode visualization
    )
    
    # Print final statistics
    simulator.print_final_statistics()
    
    # Save results to file
    with open('simulation_results.txt', 'w') as f:
        f.write("WUMPUS WORLD SIMULATION RESULTS\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Total Episodes: {stats['total_episodes']}\n")
        f.write(f"Win Rate: {stats['wins'] / stats['total_episodes'] * 100:.2f}%\n")
        f.write(f"Average Score: {stats['total_score'] / stats['total_episodes']:.2f}\n")
        f.write(f"Average Steps: {stats['total_steps'] / stats['total_episodes']:.2f}\n")
        f.write(f"\nDetailed Statistics:\n")
        f.write(f"  Wins: {stats['wins']}\n")
        f.write(f"  Deaths by Pit: {stats['deaths_by_pit']}\n")
        f.write(f"  Deaths by Wumpus: {stats['deaths_by_wumpus']}\n")
        f.write(f"  Timeouts: {stats['timeouts']}\n")
        f.write(f"  Gold Found: {stats['gold_found']}\n")
        f.write(f"  Wumpus Killed: {stats['wumpus_killed']}\n")
    
    print("\nResults saved to simulation_results.txt")


if __name__ == "__main__":
    main()
