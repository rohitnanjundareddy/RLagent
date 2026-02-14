"""
Test script for high-score agent
"""

import torch
import numpy as np
from wumpus_env import WumpusWorld
from agent_highscore import HighScoreAgent


def test_highscore(checkpoint_path='final_model_highscore.pth', n_episodes=100, seed_start=10000):
    """Test high-score agent"""
    print("=" * 70)
    print("TESTING HIGH-SCORE AGENT")
    print("=" * 70)
    
    # Load agent
    print(f"\nLoading agent from {checkpoint_path}...")
    agent = HighScoreAgent()
    
    try:
        agent.load(checkpoint_path)
        print("✓ Agent loaded successfully")
    except Exception as e:
        print(f"✗ Failed to load: {e}")
        print("  Running with untrained value network...")
    
    # Test results
    results = {
        'scores': [],
        'steps': [],
        'wins': [],
        'deaths': [],
        'timeouts': [],
        'gold_found': []
    }
    
    print(f"\nRunning {n_episodes} test episodes...")
    print("-" * 70)
    
    for test_idx in range(n_episodes):
        # New test environment
        env = WumpusWorld(seed=seed_start + test_idx)
        
        # Run episode
        obs = env.reset()
        agent.reset()
        done = False
        steps = 0
        max_steps = 50
        
        while not done and steps < max_steps:
            # Get action (no exploration)
            action = agent.act(obs, training=False)
            
            # Execute
            obs, reward, done = env.step(action)
            
            # Update has_gold
            if action == 4:
                agent.has_gold = True
            
            steps += 1
        
        # Record results
        results['scores'].append(env.score)
        results['steps'].append(steps)
        results['wins'].append(1 if env.score > 500 else 0)
        results['deaths'].append(1 if env.score <= -900 else 0)
        results['timeouts'].append(1 if steps >= 50 else 0)
        results['gold_found'].append(1 if env.has_gold else 0)
        
        # Progress
        if (test_idx + 1) % 10 == 0:
            print(f"Completed {test_idx + 1}/{n_episodes} episodes")
            print(f"  Current avg score: {np.mean(results['scores']):.1f}")
            print(f"  Current gold rate: {np.mean(results['gold_found'])*100:.1f}%")
    
    # Print results
    print("\n" + "=" * 70)
    print("TEST RESULTS")
    print("=" * 70)
    print(f"\nTotal Episodes: {n_episodes}")
    
    print("\n--- PERFORMANCE METRICS ---")
    print(f"Average Score: {np.mean(results['scores']):.2f} ± {np.std(results['scores']):.2f}")
    print(f"Median Score:  {np.median(results['scores']):.2f}")
    print(f"Best Score:    {np.max(results['scores']):.2f}")
    print(f"Worst Score:   {np.min(results['scores']):.2f}")
    
    print(f"\n--- SUCCESS RATES ---")
    print(f"Win Rate (Gold + Return):  {np.mean(results['wins'])*100:.2f}%")
    print(f"Gold Found Rate:           {np.mean(results['gold_found'])*100:.2f}%")
    print(f"Death Rate:                {np.mean(results['deaths'])*100:.2f}%")
    print(f"Timeout Rate:              {np.mean(results['timeouts'])*100:.2f}%")
    
    print(f"\n--- EFFICIENCY ---")
    print(f"Average Steps:             {np.mean(results['steps']):.2f}")
    wins_steps = [s for s, w in zip(results['steps'], results['wins']) if w]
    if wins_steps:
        print(f"Average Steps (Wins Only): {np.mean(wins_steps):.2f}")
    
    print("=" * 70)
    
    # Performance assessment
    gold_rate = np.mean(results['gold_found']) * 100
    
    print("\n" + "=" * 70)
    print("PERFORMANCE ASSESSMENT")
    print("=" * 70)
    
    if gold_rate >= 80:
        print("🏆 EXCELLENT! Agent performs at expert level!")
    elif gold_rate >= 70:
        print("⭐ GREAT! Agent performs very well!")
    elif gold_rate >= 60:
        print("✓ GOOD! Agent is competent!")
    elif gold_rate >= 45:
        print("→ OKAY. Agent needs more training.")
    else:
        print("⚠️  BELOW EXPECTED. Check rules implementation.")
    
    print(f"\nGold Rate: {gold_rate:.1f}%")
    print(f"Expected: 70-85% (rule-based should work immediately!)")
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    import sys
    import os
    
    # Check for checkpoint
    checkpoint = 'final_model_highscore.pth'
    
    if len(sys.argv) > 1:
        checkpoint = sys.argv[1]
    
    if not os.path.exists(checkpoint):
        print(f"Checkpoint {checkpoint} not found!")
        print("Testing with UNTRAINED agent (rules only)...")
        print("This should still work at 60-70%!\n")
        checkpoint = None
    
    # Test
    print("\n🧪 TESTING HIGH-SCORE AGENT\n")
    
    if checkpoint:
        results = test_highscore(checkpoint, n_episodes=100)
    else:
        # Test untrained agent
        results = test_highscore('dummy.pth', n_episodes=100)