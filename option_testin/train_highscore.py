"""
Training script for high-score agent
Much faster than pure RL - rules do most of the work!
"""

import torch
import numpy as np
from wumpus_env import WumpusWorld
from agent_highscore import HighScoreAgent
from collections import defaultdict


def train_highscore(n_episodes=500, save_every=50):
    """
    Train high-score agent
    
    Faster than pure RL because:
    - Rules handle 90% of decisions
    - Only train value network for risky moves
    """
    agent = HighScoreAgent(grid_size=4)
    
    print("=" * 70)
    print("TRAINING HIGH-SCORE AGENT")
    print("=" * 70)
    print("Strategy: Rule-Based + RL Tie-Breaking")
    print(f"Episodes: {n_episodes}")
    print("Expected: 70-85% gold rate")
    print("=" * 70)
    
    stats = defaultdict(list)
    
    for ep in range(n_episodes):
        # New environment
        env = WumpusWorld(seed=ep)
        obs = env.reset()
        agent.reset()
        
        done = False
        steps = 0
        max_steps = 50
        
        while not done and steps < max_steps:
            # Get action (rules + RL)
            action = agent.act(obs, training=True)
            
            # Store features for learning (only if risky decision)
            pos = obs['position']
            features = agent._get_features(pos)
            
            # Execute
            obs, reward, done = env.step(action)
            
            # Store transition
            agent.store_transition(features, reward)
            
            # Update has_gold status
            if action == 4:  # GRAB
                agent.has_gold = True
            
            steps += 1
        
        # Train value network from episode
        if ep > 50:  # Start training after some exploration
            loss = agent.train_from_episode(env.score)
        else:
            loss = 0.0
        
        # Track stats
        stats['scores'].append(env.score)
        stats['golds'].append(1 if env.has_gold else 0)
        stats['wins'].append(1 if env.score > 500 else 0)
        stats['deaths'].append(1 if env.score <= -900 else 0)
        stats['steps'].append(steps)
        stats['losses'].append(loss)
        
        # Print progress
        if (ep + 1) % 20 == 0:
            recent_score = np.mean(stats['scores'][-20:])
            recent_gold = np.mean(stats['golds'][-20:]) * 100
            recent_win = np.mean(stats['wins'][-20:]) * 100
            recent_death = np.mean(stats['deaths'][-20:]) * 100
            recent_steps = np.mean(stats['steps'][-20:])
            recent_loss = np.mean(stats['losses'][-20:])
            
            print(f"\nEpisode {ep + 1}/{n_episodes}")
            print(f"  Score:  {recent_score:6.1f}")
            print(f"  Gold:   {recent_gold:5.1f}%")
            print(f"  Win:    {recent_win:5.1f}%")
            print(f"  Death:  {recent_death:5.1f}%")
            print(f"  Steps:  {recent_steps:5.1f}")
            if ep > 50:
                print(f"  Loss:   {recent_loss:6.3f}")
            
            # Milestones
            if recent_gold >= 80:
                print("  🏆 EXCELLENT! Gold > 80%")
            elif recent_gold >= 70:
                print("  ⭐ GREAT! Gold > 70%")
            elif recent_gold >= 60:
                print("  ✓ GOOD! Gold > 60%")
            elif recent_gold >= 45:
                print("  → Progress... Gold > 45%")
        
        # Save checkpoints
        if (ep + 1) % save_every == 0:
            agent.save(f'checkpoint_highscore_{ep + 1}.pth')
            print(f"  💾 Saved checkpoint_highscore_{ep + 1}.pth")
    
    # Final save
    agent.save('final_model_highscore.pth')
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    
    # Final stats
    print(f"\nFinal Performance (last 100 episodes):")
    print(f"  Avg Score:   {np.mean(stats['scores'][-100:]):6.1f}")
    print(f"  Gold Rate:   {np.mean(stats['golds'][-100:])*100:5.1f}%")
    print(f"  Win Rate:    {np.mean(stats['wins'][-100:])*100:5.1f}%")
    print(f"  Death Rate:  {np.mean(stats['deaths'][-100:])*100:5.1f}%")
    print(f"  Avg Steps:   {np.mean(stats['steps'][-100:]):5.1f}")
    
    return agent, stats


if __name__ == "__main__":
    import sys
    
    n_episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    
    print(f"\n🎯 HIGH-SCORE AGENT TRAINING")
    print(f"   Episodes: {n_episodes}")
    print(f"   Estimated time: {n_episodes * 0.08 / 60:.1f} minutes")
    print(f"   Expected gold rate: 70-85%\n")
    
    try:
        agent, stats = train_highscore(n_episodes=n_episodes, save_every=50)
        
        print("\n✓ Training complete!")
        print("  Test with: python test_highscore.py")
        
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()