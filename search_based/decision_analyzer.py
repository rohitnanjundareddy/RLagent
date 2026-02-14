import numpy as np
from collections import defaultdict
from wumpus_world import WumpusWorld
from agent_function import AgentFunction, Action
from wumpus_simulation import TransferPercept, WumpusSimulation


class DecisionAnalyzer:
    """Analyze agent's decision-making patterns and identify stuck states"""
    
    def __init__(self):
        self.decision_types = {
            'certain': 0,      # Agent knows exactly what to do
            'uncertain': 0,    # Agent has multiple safe options
            'risky': 0,        # Agent chooses to move into potential danger
            'stuck': 0,        # Agent returns NO_OP (stuck)
            'loop': 0          # Agent is in a repetitive loop
        }
        
        self.state_visits = defaultdict(int)
        self.action_sequences = []
        self.stuck_states = []
        self.loop_patterns = []
        
    def classify_decision(self, agent, obs, action):
        """Classify the type of decision the agent made"""
        current_pos = tuple(agent.agent_state.position)
        
        # Track state visits for loop detection
        state_key = (current_pos, obs['breeze'], obs['stench'])
        self.state_visits[state_key] += 1
        
        # Detect stuck state
        if action == Action.NO_OP:
            self.decision_types['stuck'] += 1
            self.stuck_states.append({
                'position': current_pos,
                'breeze': obs['breeze'],
                'stench': obs['stench'],
                'orientation': agent.agent_state.orientation.name
            })
            return 'stuck'
        
        # Detect loops (visiting same state multiple times)
        if self.state_visits[state_key] > 3:
            self.decision_types['loop'] += 1
            return 'loop'
        
        # Analyze neighbor safety
        neighbor_categories = agent.categorize_neighbors()
        safe_locations = neighbor_categories[0]
        dangerous_locations = neighbor_categories[1]
        unknown_locations = neighbor_categories[2]
        
        total_neighbors = len(safe_locations) + len(dangerous_locations) + len(unknown_locations)
        
        # Certain: Only one safe option or clear path
        if len(safe_locations) == 1 and len(dangerous_locations) + len(unknown_locations) > 0:
            self.decision_types['certain'] += 1
            return 'certain'
        
        # Uncertain: Multiple safe options
        if len(safe_locations) > 1:
            self.decision_types['uncertain'] += 1
            return 'uncertain'
        
        # Risky: Moving into dangerous/unknown territory
        if len(safe_locations) == 0 and action == Action.GO_FORWARD:
            self.decision_types['risky'] += 1
            return 'risky'
        
        return 'other'
    
    def analyze_episode(self, env, agent, max_steps=50):
        """Run one episode and collect decision data"""
        obs = env.reset()
        agent.__init__()
        
        episode_data = {
            'decisions': [],
            'positions': [],
            'actions': [],
            'stuck_count': 0,
            'loop_count': 0
        }
        
        self.state_visits.clear()
        
        for step in range(max_steps):
            if env.done:
                break
            
            percept = TransferPercept(obs)
            action = agent.process(percept)
            
            # Classify decision
            decision_type = self.classify_decision(agent, obs, action)
            episode_data['decisions'].append(decision_type)
            episode_data['positions'].append(tuple(agent.agent_state.position))
            episode_data['actions'].append(action)
            
            if decision_type == 'stuck':
                episode_data['stuck_count'] += 1
            elif decision_type == 'loop':
                episode_data['loop_count'] += 1
            
            # Execute in environment
            simulator = WumpusSimulation()
            env_action = simulator._map_action_to_env(action, agent)
            
            if env_action is not None:
                obs, reward, done = env.step(env_action)
        
        return episode_data
    
    def run_analysis(self, num_episodes=100):
        """Analyze multiple episodes to find patterns"""
        all_episodes = []
        
        print(f"Running decision analysis on {num_episodes} episodes...")
        print("=" * 70)
        
        for i in range(num_episodes):
            env = WumpusWorld()
            agent = AgentFunction()
            episode_data = self.analyze_episode(env, agent)
            all_episodes.append(episode_data)
            
            if (i + 1) % 20 == 0:
                print(f"Analyzed {i + 1}/{num_episodes} episodes...")
        
        return self.summarize_analysis(all_episodes)
    
    def summarize_analysis(self, all_episodes):
        """Summarize the decision analysis"""
        total_decisions = sum(self.decision_types.values())
        
        print("\n" + "=" * 70)
        print("DECISION ANALYSIS SUMMARY")
        print("=" * 70)
        
        print(f"\nTotal Decisions Made: {total_decisions}")
        print("\nDecision Type Distribution:")
        for decision_type, count in sorted(self.decision_types.items(), 
                                          key=lambda x: x[1], reverse=True):
            percentage = (count / total_decisions * 100) if total_decisions > 0 else 0
            print(f"  {decision_type.capitalize():12s}: {count:5d} ({percentage:5.2f}%)")
        
        # Analyze stuck states
        print(f"\n\nStuck State Analysis:")
        print(f"  Total stuck states encountered: {len(self.stuck_states)}")
        
        if self.stuck_states:
            # Group stuck states by characteristics
            stuck_with_breeze = sum(1 for s in self.stuck_states if s['breeze'])
            stuck_with_stench = sum(1 for s in self.stuck_states if s['stench'])
            stuck_with_both = sum(1 for s in self.stuck_states if s['breeze'] and s['stench'])
            
            print(f"  Stuck with breeze only: {stuck_with_breeze}")
            print(f"  Stuck with stench only: {stuck_with_stench}")
            print(f"  Stuck with both: {stuck_with_both}")
            print(f"  Stuck with neither: {len(self.stuck_states) - stuck_with_breeze - stuck_with_stench + stuck_with_both}")
        
        # Episode-level statistics
        stuck_episodes = sum(1 for ep in all_episodes if ep['stuck_count'] > 0)
        loop_episodes = sum(1 for ep in all_episodes if ep['loop_count'] > 0)
        
        print(f"\n\nEpisode-level Statistics:")
        print(f"  Episodes with stuck states: {stuck_episodes}/{len(all_episodes)} ({stuck_episodes/len(all_episodes)*100:.1f}%)")
        print(f"  Episodes with loops: {loop_episodes}/{len(all_episodes)} ({loop_episodes/len(all_episodes)*100:.1f}%)")
        
        avg_stuck_per_episode = np.mean([ep['stuck_count'] for ep in all_episodes])
        avg_loop_per_episode = np.mean([ep['loop_count'] for ep in all_episodes])
        
        print(f"  Average stuck states per episode: {avg_stuck_per_episode:.2f}")
        print(f"  Average loop iterations per episode: {avg_loop_per_episode:.2f}")
        
        return {
            'decision_types': self.decision_types,
            'stuck_states': self.stuck_states,
            'episodes': all_episodes
        }


def main():
    """Run decision analysis"""
    analyzer = DecisionAnalyzer()
    results = analyzer.run_analysis(num_episodes=100)
    
    # Save detailed results
    with open('/home/claude/decision_analysis.txt', 'w') as f:
        f.write("DECISION ANALYSIS RESULTS\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Total Decisions: {sum(analyzer.decision_types.values())}\n\n")
        
        f.write("Decision Types:\n")
        for decision_type, count in analyzer.decision_types.items():
            f.write(f"  {decision_type}: {count}\n")
        
        f.write(f"\n\nStuck States ({len(analyzer.stuck_states)} total):\n")
        for i, state in enumerate(analyzer.stuck_states[:20]):  # Show first 20
            f.write(f"  {i+1}. Position: {state['position']}, "
                   f"Breeze: {state['breeze']}, Stench: {state['stench']}, "
                   f"Orientation: {state['orientation']}\n")
    
    print("\n\nDetailed results saved to decision_analysis.txt")
    
    # Recommendations
    print("\n" + "=" * 70)
    print("RECOMMENDATIONS FOR IMPROVEMENT")
    print("=" * 70)
    
    stuck_rate = analyzer.decision_types['stuck'] / sum(analyzer.decision_types.values())
    loop_rate = analyzer.decision_types['loop'] / sum(analyzer.decision_types.values())
    
    print(f"\n1. STUCK STATES ({stuck_rate*100:.1f}% of decisions)")
    print("   Problem: Agent returns NO_OP when surrounded by danger")
    print("   Solution: DRQN can learn to take calculated risks")
    
    print(f"\n2. LOOPS ({loop_rate*100:.1f}% of decisions)")
    print("   Problem: Agent revisits same states repeatedly")
    print("   Solution: DRQN with LSTM can remember visited states")
    
    print(f"\n3. UNCERTAIN DECISIONS")
    print("   Problem: Agent doesn't optimize exploration strategy")
    print("   Solution: DRQN can learn optimal exploration policy")


if __name__ == "__main__":
    main()
