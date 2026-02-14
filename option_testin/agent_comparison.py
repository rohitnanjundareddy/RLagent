import numpy as np
import matplotlib.pyplot as plt
from wumpus_world import WumpusWorld
from agent_function import AgentFunction
from wumpus_simulation import WumpusSimulation, TransferPercept
from search_based.drqn_agent import DRQNAgent, StateEncoder
import json


class AgentComparison:
    """Compare rule-based agent vs DRQN agent"""
    
    def __init__(self):
        self.results = {
            'rule_based': {},
            'drqn': {}
        }
    
    def evaluate_rule_based(self, num_episodes=1000):
        """Evaluate rule-based agent"""
        print("Evaluating Rule-Based Agent...")
        print("=" * 70)
        
        simulator = WumpusSimulation()
        stats = simulator.run_simulation(num_episodes=num_episodes, verbose_every=200)
        
        self.results['rule_based'] = {
            'win_rate': stats['wins'] / stats['total_episodes'] * 100,
            'avg_score': stats['total_score'] / stats['total_episodes'],
            'gold_found_rate': stats['gold_found'] / stats['total_episodes'] * 100,
            'death_by_wumpus': stats['deaths_by_wumpus'] / stats['total_episodes'] * 100,
            'death_by_pit': stats['deaths_by_pit'] / stats['total_episodes'] * 100,
            'timeout_rate': stats['timeouts'] / stats['total_episodes'] * 100,
            'wumpus_kill_rate': stats['wumpus_killed'] / stats['total_episodes'] * 100,
            'avg_steps': stats['total_steps'] / stats['total_episodes'],
            'scores': stats['scores']
        }
        
        return self.results['rule_based']
    
    def evaluate_drqn(self, num_episodes=1000, model_path='/home/claude/drqn_best.pth'):
        """Evaluate DRQN agent"""
        print("\nEvaluating DRQN Agent...")
        print("=" * 70)
        
        agent = DRQNAgent()
        try:
            agent.load(model_path)
            print(f"Loaded model from {model_path}")
        except:
            print("Warning: Could not load model, using untrained agent")
        
        agent.epsilon = 0.0  # No exploration
        encoder = StateEncoder()
        
        wins = 0
        total_score = 0
        gold_found = 0
        deaths_wumpus = 0
        deaths_pit = 0
        timeouts = 0
        wumpus_killed = 0
        total_steps = 0
        scores = []
        
        for episode in range(num_episodes):
            env = WumpusWorld()
            obs = env.reset()
            
            visited_cells = set()
            visited_cells.add(tuple(env.agent_pos))
            
            agent.reset_hidden()
            
            state = encoder.encode(
                obs, env.agent_pos, env.agent_dir,
                env.has_arrow, env.has_gold, visited_cells
            )
            
            done = False
            wumpus_killed_this_ep = False
            
            while not done and env.steps < env.max_steps:
                action = agent.select_action(state, training=False)
                obs, reward, done = env.step(action)
                visited_cells.add(tuple(env.agent_pos))
                
                if obs['scream']:
                    wumpus_killed_this_ep = True
                
                state = encoder.encode(
                    obs, env.agent_pos, env.agent_dir,
                    env.has_arrow, env.has_gold, visited_cells
                )
            
            # Collect stats
            total_score += env.score
            total_steps += env.steps
            scores.append(env.score)
            
            if env.has_gold and env.agent_pos == [3, 0]:
                wins += 1
            if env.has_gold:
                gold_found += 1
            if wumpus_killed_this_ep:
                wumpus_killed += 1
            
            # Determine cause of episode end
            if tuple(env.agent_pos) in env.pit_positions:
                deaths_pit += 1
            elif tuple(env.agent_pos) == env.wumpus_pos and env.wumpus_alive:
                deaths_wumpus += 1
            elif env.steps >= env.max_steps:
                timeouts += 1
            
            if (episode + 1) % 200 == 0:
                print(f"Progress: {episode + 1}/{num_episodes} episodes")
        
        self.results['drqn'] = {
            'win_rate': wins / num_episodes * 100,
            'avg_score': total_score / num_episodes,
            'gold_found_rate': gold_found / num_episodes * 100,
            'death_by_wumpus': deaths_wumpus / num_episodes * 100,
            'death_by_pit': deaths_pit / num_episodes * 100,
            'timeout_rate': timeouts / num_episodes * 100,
            'wumpus_kill_rate': wumpus_killed / num_episodes * 100,
            'avg_steps': total_steps / num_episodes,
            'scores': scores
        }
        
        return self.results['drqn']
    
    def print_comparison(self):
        """Print detailed comparison"""
        print("\n" + "=" * 70)
        print("AGENT COMPARISON RESULTS")
        print("=" * 70)
        
        metrics = [
            ('Win Rate (%)', 'win_rate'),
            ('Average Score', 'avg_score'),
            ('Gold Found Rate (%)', 'gold_found_rate'),
            ('Wumpus Kill Rate (%)', 'wumpus_kill_rate'),
            ('Death by Wumpus (%)', 'death_by_wumpus'),
            ('Death by Pit (%)', 'death_by_pit'),
            ('Timeout Rate (%)', 'timeout_rate'),
            ('Average Steps', 'avg_steps')
        ]
        
        print(f"\n{'Metric':<25} {'Rule-Based':>15} {'DRQN':>15} {'Improvement':>15}")
        print("-" * 70)
        
        for metric_name, metric_key in metrics:
            rb_value = self.results['rule_based'][metric_key]
            drqn_value = self.results['drqn'][metric_key]
            
            # Calculate improvement
            if metric_key in ['death_by_wumpus', 'death_by_pit', 'timeout_rate', 'avg_steps']:
                # Lower is better
                improvement = ((rb_value - drqn_value) / rb_value * 100) if rb_value != 0 else 0
            else:
                # Higher is better
                improvement = ((drqn_value - rb_value) / rb_value * 100) if rb_value != 0 else 0
            
            improvement_str = f"{improvement:+.1f}%"
            
            print(f"{metric_name:<25} {rb_value:>15.2f} {drqn_value:>15.2f} {improvement_str:>15}")
        
        print("=" * 70)
    
    def save_results(self, filepath='/home/claude/comparison_results.json'):
        """Save comparison results to file"""
        # Convert to JSON-serializable format
        results_to_save = {}
        for agent_type in ['rule_based', 'drqn']:
            results_to_save[agent_type] = {
                k: v for k, v in self.results[agent_type].items() 
                if k != 'scores'  # Don't save all scores
            }
            results_to_save[agent_type]['score_stats'] = {
                'mean': float(np.mean(self.results[agent_type]['scores'])),
                'std': float(np.std(self.results[agent_type]['scores'])),
                'min': float(np.min(self.results[agent_type]['scores'])),
                'max': float(np.max(self.results[agent_type]['scores']))
            }
        
        with open(filepath, 'w') as f:
            json.dump(results_to_save, f, indent=2)
        
        print(f"\nResults saved to {filepath}")
    
    def plot_comparison(self, save_path='/home/claude/comparison_plot.png'):
        """Create visualization comparing agents"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Rule-Based vs DRQN Agent Comparison', fontsize=16, fontweight='bold')
        
        # 1. Win Rate Comparison
        ax1 = axes[0, 0]
        agents = ['Rule-Based', 'DRQN']
        win_rates = [
            self.results['rule_based']['win_rate'],
            self.results['drqn']['win_rate']
        ]
        colors = ['#3498db', '#2ecc71']
        ax1.bar(agents, win_rates, color=colors, alpha=0.8)
        ax1.set_ylabel('Win Rate (%)')
        ax1.set_title('Win Rate Comparison')
        ax1.grid(axis='y', alpha=0.3)
        for i, v in enumerate(win_rates):
            ax1.text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')
        
        # 2. Score Distribution
        ax2 = axes[0, 1]
        ax2.hist(self.results['rule_based']['scores'], bins=30, alpha=0.5, 
                label='Rule-Based', color='#3498db')
        ax2.hist(self.results['drqn']['scores'], bins=30, alpha=0.5, 
                label='DRQN', color='#2ecc71')
        ax2.set_xlabel('Score')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Score Distribution')
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        # 3. Episode Outcomes
        ax3 = axes[1, 0]
        outcomes = ['Wins', 'Death\n(Wumpus)', 'Death\n(Pit)', 'Timeout']
        rb_outcomes = [
            self.results['rule_based']['win_rate'],
            self.results['rule_based']['death_by_wumpus'],
            self.results['rule_based']['death_by_pit'],
            self.results['rule_based']['timeout_rate']
        ]
        drqn_outcomes = [
            self.results['drqn']['win_rate'],
            self.results['drqn']['death_by_wumpus'],
            self.results['drqn']['death_by_pit'],
            self.results['drqn']['timeout_rate']
        ]
        
        x = np.arange(len(outcomes))
        width = 0.35
        ax3.bar(x - width/2, rb_outcomes, width, label='Rule-Based', color='#3498db', alpha=0.8)
        ax3.bar(x + width/2, drqn_outcomes, width, label='DRQN', color='#2ecc71', alpha=0.8)
        ax3.set_ylabel('Percentage (%)')
        ax3.set_title('Episode Outcome Distribution')
        ax3.set_xticks(x)
        ax3.set_xticklabels(outcomes)
        ax3.legend()
        ax3.grid(axis='y', alpha=0.3)
        
        # 4. Key Metrics Radar Chart
        ax4 = axes[1, 1]
        categories = ['Win\nRate', 'Gold\nFound', 'Wumpus\nKilled', 'Efficiency']
        
        # Normalize metrics to 0-100 scale
        rb_metrics = [
            self.results['rule_based']['win_rate'],
            self.results['rule_based']['gold_found_rate'],
            self.results['rule_based']['wumpus_kill_rate'],
            100 - self.results['rule_based']['timeout_rate']  # Efficiency (inverse of timeout)
        ]
        drqn_metrics = [
            self.results['drqn']['win_rate'],
            self.results['drqn']['gold_found_rate'],
            self.results['drqn']['wumpus_kill_rate'],
            100 - self.results['drqn']['timeout_rate']
        ]
        
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        rb_metrics += rb_metrics[:1]
        drqn_metrics += drqn_metrics[:1]
        angles += angles[:1]
        
        ax4 = plt.subplot(224, projection='polar')
        ax4.plot(angles, rb_metrics, 'o-', linewidth=2, label='Rule-Based', color='#3498db')
        ax4.fill(angles, rb_metrics, alpha=0.25, color='#3498db')
        ax4.plot(angles, drqn_metrics, 'o-', linewidth=2, label='DRQN', color='#2ecc71')
        ax4.fill(angles, drqn_metrics, alpha=0.25, color='#2ecc71')
        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(categories)
        ax4.set_ylim(0, 100)
        ax4.set_title('Performance Radar', y=1.08)
        ax4.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax4.grid(True)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")
        plt.close()


def main():
    """Run comparison between agents"""
    comparison = AgentComparison()
    
    # Evaluate both agents
    comparison.evaluate_rule_based(num_episodes=1000)
    
    # Note: This will use untrained DRQN if model doesn't exist
    # You should train DRQN first using drqn_agent.py
    comparison.evaluate_drqn(num_episodes=1000)
    
    # Print and save results
    comparison.print_comparison()
    comparison.save_results()
    
    # Create visualization
    try:
        comparison.plot_comparison()
    except Exception as e:
        print(f"Could not create plot: {e}")
    
    print("\n" + "=" * 70)
    print("STRATEGY INSIGHTS")
    print("=" * 70)
    
    print("\n1. DECISION-MAKING IMPROVEMENTS:")
    print("   - DRQN learns when to take calculated risks vs staying safe")
    print("   - LSTM memory helps avoid revisiting same states (reduces loops)")
    print("   - Temporal patterns help predict Wumpus/pit locations")
    
    print("\n2. EXPLORATION vs EXPLOITATION:")
    print("   - Rule-based: Fixed strategy, often gets stuck")
    print("   - DRQN: Learns optimal exploration strategy through training")
    
    print("\n3. PARTIAL OBSERVABILITY:")
    print("   - Rule-based: Only uses current percepts")
    print("   - DRQN: LSTM maintains history of observations")
    
    print("\n4. GENERALIZATION:")
    print("   - Rule-based: Handcrafted rules may not cover all cases")
    print("   - DRQN: Learns from experience across many scenarios")


if __name__ == "__main__":
    main()
