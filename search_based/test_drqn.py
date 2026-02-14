"""
DRQN Test Suite for Wumpus World

Run this after training to get comprehensive evaluation metrics.

Usage:
    python test_drqn.py --model drqn_improved_best.pth --episodes 500
    python test_drqn.py --model drqn_improved_best.pth --episodes 500 --verbose
    python test_drqn.py --compare  # Compare original vs improved
"""

import torch
import numpy as np
from collections import defaultdict
import argparse
import time
from wumpus_world import WumpusWorld

# Import both original and improved agents
try:
    from drqn_agent import DRQNAgent, StateEncoder
    HAS_ORIGINAL = True
except ImportError:
    HAS_ORIGINAL = False
    print("Note: Original DRQN not found, skipping comparison")

try:
    from drqn_improved import ImprovedDRQNAgent, ImprovedStateEncoder
    HAS_IMPROVED = True
except ImportError:
    HAS_IMPROVED = False
    print("Note: Improved DRQN not found")


class DRQNTester:
    """Comprehensive tester for DRQN agents"""
    
    def __init__(self, agent, encoder, name="DRQN"):
        self.agent = agent
        self.encoder = encoder
        self.name = name
        
    def run_episode(self, env, verbose=False):
        """Run single episode and collect detailed stats"""
        obs = env.reset()
        
        # Reset encoder if it has reset method
        if hasattr(self.encoder, 'reset'):
            self.encoder.reset()
        
        # Reset agent hidden state
        if hasattr(self.agent, 'reset_episode'):
            self.agent.reset_episode()
        elif hasattr(self.agent, 'reset_hidden'):
            self.agent.reset_hidden()
        
        # Track episode data
        episode_data = {
            'positions': [tuple(env.agent_pos)],
            'actions': [],
            'rewards': [],
            'percepts': []
        }
        
        # Encode initial state
        if hasattr(self.encoder, 'update'):
            self.encoder.update(obs, env.agent_pos)
            state = self.encoder.encode(
                obs, env.agent_pos, env.agent_dir,
                env.has_arrow, env.has_gold
            )
        else:
            visited = {tuple(env.agent_pos)}
            state = self.encoder.encode(
                obs, env.agent_pos, env.agent_dir,
                env.has_arrow, env.has_gold, visited
            )
        
        visited_cells = {tuple(env.agent_pos)}
        
        while not env.done and env.steps < env.max_steps:
            # Select action
            action = self.agent.select_action(state, training=False)
            
            # Execute
            obs, reward, done = env.step(action)
            visited_cells.add(tuple(env.agent_pos))
            
            # Track data
            episode_data['positions'].append(tuple(env.agent_pos))
            episode_data['actions'].append(action)
            episode_data['rewards'].append(reward)
            episode_data['percepts'].append({
                'breeze': obs['breeze'],
                'stench': obs['stench'],
                'glitter': obs['glitter']
            })
            
            # Encode next state
            if hasattr(self.encoder, 'update'):
                self.encoder.update(obs, env.agent_pos)
                state = self.encoder.encode(
                    obs, env.agent_pos, env.agent_dir,
                    env.has_arrow, env.has_gold
                )
            else:
                state = self.encoder.encode(
                    obs, env.agent_pos, env.agent_dir,
                    env.has_arrow, env.has_gold, visited_cells
                )
            
            if verbose:
                action_names = {0: 'UP', 1: 'DOWN', 2: 'LEFT', 3: 'RIGHT', 
                               4: 'GRAB', 5: 'SHOOT', 6: 'NO_OP'}
                print(f"  Step {env.steps}: {action_names.get(action, action)} -> "
                      f"pos={env.agent_pos}, reward={reward}")
        
        # Determine outcome
        outcome = 'timeout'
        if env.has_gold and env.agent_pos == [3, 0]:
            outcome = 'win'
        elif tuple(env.agent_pos) in env.pit_positions:
            outcome = 'pit_death'
        elif tuple(env.agent_pos) == env.wumpus_pos and env.wumpus_alive:
            outcome = 'wumpus_death'
        
        return {
            'outcome': outcome,
            'score': env.score,
            'steps': env.steps,
            'gold_found': env.has_gold,
            'wumpus_killed': not env.wumpus_alive,
            'cells_visited': len(visited_cells),
            'episode_data': episode_data
        }
    
    def evaluate(self, num_episodes=500, verbose=False, show_progress=True):
        """Run comprehensive evaluation"""
        print(f"\n{'='*70}")
        print(f"EVALUATING: {self.name}")
        print(f"{'='*70}")
        print(f"Running {num_episodes} episodes...")
        
        # Set to evaluation mode
        self.agent.epsilon = 0.0
        
        # Statistics
        stats = {
            'wins': 0,
            'pit_deaths': 0,
            'wumpus_deaths': 0,
            'timeouts': 0,
            'gold_found': 0,
            'wumpus_killed': 0,
            'scores': [],
            'steps': [],
            'cells_visited': [],
            'win_scores': [],
            'win_steps': []
        }
        
        start_time = time.time()
        
        for ep in range(num_episodes):
            env = WumpusWorld()
            result = self.run_episode(env, verbose=verbose and ep < 3)
            
            # Update stats
            stats['scores'].append(result['score'])
            stats['steps'].append(result['steps'])
            stats['cells_visited'].append(result['cells_visited'])
            
            if result['outcome'] == 'win':
                stats['wins'] += 1
                stats['win_scores'].append(result['score'])
                stats['win_steps'].append(result['steps'])
            elif result['outcome'] == 'pit_death':
                stats['pit_deaths'] += 1
            elif result['outcome'] == 'wumpus_death':
                stats['wumpus_deaths'] += 1
            else:
                stats['timeouts'] += 1
            
            if result['gold_found']:
                stats['gold_found'] += 1
            if result['wumpus_killed']:
                stats['wumpus_killed'] += 1
            
            # Progress
            if show_progress and (ep + 1) % 100 == 0:
                elapsed = time.time() - start_time
                print(f"  Progress: {ep+1}/{num_episodes} "
                      f"({stats['wins']/(ep+1)*100:.1f}% win rate so far) "
                      f"[{elapsed:.1f}s]")
        
        elapsed = time.time() - start_time
        
        # Print results
        self._print_results(stats, num_episodes, elapsed)
        
        return stats
    
    def _print_results(self, stats, num_episodes, elapsed):
        """Print comprehensive results"""
        print(f"\n{'='*70}")
        print(f"RESULTS: {self.name}")
        print(f"{'='*70}")
        
        print(f"\n📊 OUTCOME DISTRIBUTION:")
        print(f"  {'Win Rate:':<25} {stats['wins']/num_episodes*100:>6.2f}% ({stats['wins']}/{num_episodes})")
        print(f"  {'Pit Deaths:':<25} {stats['pit_deaths']/num_episodes*100:>6.2f}% ({stats['pit_deaths']})")
        print(f"  {'Wumpus Deaths:':<25} {stats['wumpus_deaths']/num_episodes*100:>6.2f}% ({stats['wumpus_deaths']})")
        print(f"  {'Timeouts:':<25} {stats['timeouts']/num_episodes*100:>6.2f}% ({stats['timeouts']})")
        
        print(f"\n🎯 PERFORMANCE METRICS:")
        print(f"  {'Gold Found Rate:':<25} {stats['gold_found']/num_episodes*100:>6.2f}%")
        print(f"  {'Wumpus Kill Rate:':<25} {stats['wumpus_killed']/num_episodes*100:>6.2f}%")
        print(f"  {'Avg Cells Visited:':<25} {np.mean(stats['cells_visited']):>6.2f}")
        
        print(f"\n📈 SCORE STATISTICS:")
        print(f"  {'Average Score:':<25} {np.mean(stats['scores']):>8.2f}")
        print(f"  {'Std Dev:':<25} {np.std(stats['scores']):>8.2f}")
        print(f"  {'Min Score:':<25} {min(stats['scores']):>8.0f}")
        print(f"  {'Max Score:':<25} {max(stats['scores']):>8.0f}")
        print(f"  {'Median Score:':<25} {np.median(stats['scores']):>8.2f}")
        
        print(f"\n⏱️ STEP STATISTICS:")
        print(f"  {'Average Steps:':<25} {np.mean(stats['steps']):>8.2f}")
        print(f"  {'Std Dev:':<25} {np.std(stats['steps']):>8.2f}")
        
        if stats['wins'] > 0:
            print(f"\n🏆 WINNING EPISODES:")
            print(f"  {'Avg Winning Score:':<25} {np.mean(stats['win_scores']):>8.2f}")
            print(f"  {'Avg Winning Steps:':<25} {np.mean(stats['win_steps']):>8.2f}")
            print(f"  {'Best Winning Score:':<25} {max(stats['win_scores']):>8.0f}")
            print(f"  {'Fastest Win:':<25} {min(stats['win_steps']):>8.0f} steps")
        
        # Score percentiles
        scores = sorted(stats['scores'])
        print(f"\n📊 SCORE PERCENTILES:")
        for p in [10, 25, 50, 75, 90, 95]:
            print(f"  {f'{p}th percentile:':<25} {np.percentile(scores, p):>8.2f}")
        
        print(f"\n⏰ Evaluation completed in {elapsed:.2f} seconds")
        print(f"   ({num_episodes/elapsed:.1f} episodes/second)")
        print(f"{'='*70}\n")


def test_improved_drqn(model_path, num_episodes=500, verbose=False):
    """Test improved DRQN agent"""
    if not HAS_IMPROVED:
        print("ERROR: Improved DRQN not available")
        return None
    
    agent = ImprovedDRQNAgent()
    encoder = agent.encoder
    
    print(f"Loading model from {model_path}...")
    try:
        agent.load(model_path)
        print(f"  Loaded successfully!")
        print(f"  Best avg score: {agent.best_avg_score:.1f}")
        print(f"  Best win rate: {agent.best_win_rate:.1f}%")
    except Exception as e:
        print(f"  ERROR loading model: {e}")
        return None
    
    tester = DRQNTester(agent, encoder, "Improved DRQN")
    return tester.evaluate(num_episodes, verbose)


def test_original_drqn(model_path, num_episodes=500, verbose=False):
    """Test original DRQN agent"""
    if not HAS_ORIGINAL:
        print("ERROR: Original DRQN not available")
        return None
    
    agent = DRQNAgent()
    encoder = StateEncoder()
    
    print(f"Loading model from {model_path}...")
    try:
        agent.load(model_path)
        print(f"  Loaded successfully!")
    except Exception as e:
        print(f"  ERROR loading model: {e}")
        return None
    
    tester = DRQNTester(agent, encoder, "Original DRQN")
    return tester.evaluate(num_episodes, verbose)


def compare_agents(num_episodes=500):
    """Compare original vs improved DRQN"""
    print("\n" + "="*70)
    print("AGENT COMPARISON")
    print("="*70)
    
    results = {}
    
    # Test original
    if HAS_ORIGINAL:
        print("\n[1] Testing Original DRQN...")
        try:
            results['original'] = test_original_drqn(
                'drqn_best.pth', num_episodes, verbose=False
            )
        except Exception as e:
            print(f"  Skipping original: {e}")
            results['original'] = None
    
    # Test improved
    if HAS_IMPROVED:
        print("\n[2] Testing Improved DRQN...")
        try:
            results['improved'] = test_improved_drqn(
                'drqn_improved_best.pth', num_episodes, verbose=False
            )
        except Exception as e:
            print(f"  Skipping improved: {e}")
            results['improved'] = None
    
    # Comparison table
    print("\n" + "="*70)
    print("COMPARISON SUMMARY")
    print("="*70)
    
    print(f"\n{'Metric':<25} {'Original':>15} {'Improved':>15} {'Change':>15}")
    print("-"*70)
    
    metrics = [
        ('Win Rate (%)', lambda s: s['wins']/num_episodes*100 if s else 0),
        ('Avg Score', lambda s: np.mean(s['scores']) if s else 0),
        ('Gold Found (%)', lambda s: s['gold_found']/num_episodes*100 if s else 0),
        ('Pit Deaths (%)', lambda s: s['pit_deaths']/num_episodes*100 if s else 0),
        ('Timeouts (%)', lambda s: s['timeouts']/num_episodes*100 if s else 0),
    ]
    
    for name, fn in metrics:
        orig_val = fn(results.get('original'))
        imp_val = fn(results.get('improved'))
        
        if orig_val != 0:
            change = ((imp_val - orig_val) / abs(orig_val)) * 100
            change_str = f"{change:+.1f}%"
        else:
            change_str = "N/A"
        
        print(f"{name:<25} {orig_val:>14.2f} {imp_val:>14.2f} {change_str:>15}")
    
    print("="*70)
    
    return results


def run_detailed_analysis(agent, encoder, name, num_episodes=100):
    """Run detailed analysis with action distribution"""
    print(f"\n{'='*70}")
    print(f"DETAILED ANALYSIS: {name}")
    print(f"{'='*70}")
    
    agent.epsilon = 0.0
    
    action_counts = defaultdict(int)
    action_names = {0: 'UP', 1: 'DOWN', 2: 'LEFT', 3: 'RIGHT', 
                   4: 'GRAB', 5: 'SHOOT', 6: 'NO_OP'}
    
    outcomes_by_first_death_cell = defaultdict(int)
    
    for ep in range(num_episodes):
        env = WumpusWorld()
        obs = env.reset()
        
        if hasattr(encoder, 'reset'):
            encoder.reset()
        if hasattr(agent, 'reset_episode'):
            agent.reset_episode()
        elif hasattr(agent, 'reset_hidden'):
            agent.reset_hidden()
        
        if hasattr(encoder, 'update'):
            encoder.update(obs, env.agent_pos)
            state = encoder.encode(
                obs, env.agent_pos, env.agent_dir,
                env.has_arrow, env.has_gold
            )
        else:
            visited = {tuple(env.agent_pos)}
            state = encoder.encode(
                obs, env.agent_pos, env.agent_dir,
                env.has_arrow, env.has_gold, visited
            )
        
        visited_cells = {tuple(env.agent_pos)}
        
        while not env.done and env.steps < env.max_steps:
            action = agent.select_action(state, training=False)
            action_counts[action] += 1
            
            obs, reward, done = env.step(action)
            visited_cells.add(tuple(env.agent_pos))
            
            if hasattr(encoder, 'update'):
                encoder.update(obs, env.agent_pos)
                state = encoder.encode(
                    obs, env.agent_pos, env.agent_dir,
                    env.has_arrow, env.has_gold
                )
            else:
                state = encoder.encode(
                    obs, env.agent_pos, env.agent_dir,
                    env.has_arrow, env.has_gold, visited_cells
                )
    
    # Print action distribution
    total_actions = sum(action_counts.values())
    print(f"\n📊 ACTION DISTRIBUTION ({total_actions} total actions):")
    for action in sorted(action_counts.keys()):
        count = action_counts[action]
        pct = count / total_actions * 100
        bar = '█' * int(pct / 2)
        print(f"  {action_names.get(action, f'Action {action}'):<10}: {count:>6} ({pct:>5.1f}%) {bar}")
    
    return action_counts


def main():
    parser = argparse.ArgumentParser(description='Test DRQN agents for Wumpus World')
    parser.add_argument('--model', type=str, default='drqn_improved_best.pth',
                       help='Model path to test')
    parser.add_argument('--episodes', type=int, default=500,
                       help='Number of evaluation episodes')
    parser.add_argument('--verbose', action='store_true',
                       help='Show detailed episode output')
    parser.add_argument('--compare', action='store_true',
                       help='Compare original vs improved DRQN')
    parser.add_argument('--original', action='store_true',
                       help='Test original DRQN instead of improved')
    parser.add_argument('--analyze', action='store_true',
                       help='Run detailed action analysis')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_agents(args.episodes)
    elif args.original:
        test_original_drqn(args.model, args.episodes, args.verbose)
    else:
        stats = test_improved_drqn(args.model, args.episodes, args.verbose)
        
        if args.analyze and stats is not None and HAS_IMPROVED:
            agent = ImprovedDRQNAgent()
            agent.load(args.model)
            run_detailed_analysis(agent, agent.encoder, "Improved DRQN", 100)


if __name__ == "__main__":
    main()