"""
Test script for clean agent
"""

import torch
import numpy as np
from wumpus_env import WumpusWorld
from agent import agent
import matplotlib.pyplot as plt


def test_agent(checkpoint_path='final_model_clean.pth', n_episodes=100, seed_start=10000):
    """
    Test trained clean agent
    
    Args:
        checkpoint_path: Path to trained model
        n_episodes: Number of test episodes
        seed_start: Starting seed for test environments
    
    Returns:
        dict: Test results
    """
    print("=" * 70)
    print("TESTING CLEAN AGENT")
    print("=" * 70)
    
    # Load agent
    print(f"\nLoading agent from {checkpoint_path}...")
    agent = agent()
    
    try:
        agent.load(checkpoint_path)
        print("✓ Agent loaded successfully")
    except Exception as e:
        print(f"✗ Failed to load: {e}")
        return None
    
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
            # Get action
            action = agent.act(obs, training=False)
            
            # Execute
            obs, reward, done = env.step(action)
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
    
    return results


def plot_results(results, save_path='test_results_clean.png'):
    """Plot test results"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Score distribution
    axes[0, 0].hist(results['scores'], bins=30, edgecolor='black', alpha=0.7, color='skyblue')
    axes[0, 0].axvline(np.mean(results['scores']), color='red', linestyle='--',
                       label=f'Mean: {np.mean(results["scores"]):.1f}')
    axes[0, 0].set_xlabel('Score')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Score Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Scores over episodes
    axes[0, 1].plot(results['scores'], alpha=0.6, linewidth=0.8, color='navy')
    axes[0, 1].axhline(np.mean(results['scores']), color='red', linestyle='--',
                       label=f'Mean: {np.mean(results["scores"]):.1f}')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Score')
    axes[0, 1].set_title('Score Over Episodes')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Success rates
    metrics = ['Wins', 'Gold Found', 'Deaths', 'Timeouts']
    rates = [
        np.mean(results['wins']) * 100,
        np.mean(results['gold_found']) * 100,
        np.mean(results['deaths']) * 100,
        np.mean(results['timeouts']) * 100
    ]
    colors = ['green', 'gold', 'red', 'orange']
    axes[1, 0].bar(metrics, rates, color=colors, alpha=0.7, edgecolor='black')
    axes[1, 0].set_ylabel('Percentage (%)')
    axes[1, 0].set_title('Success Rates')
    axes[1, 0].grid(alpha=0.3, axis='y')
    
    # Steps distribution
    axes[1, 1].hist(results['steps'], bins=20, edgecolor='black', alpha=0.7, color='coral')
    axes[1, 1].axvline(np.mean(results['steps']), color='red', linestyle='--',
                       label=f'Mean: {np.mean(results["steps"]):.1f}')
    axes[1, 1].set_xlabel('Steps')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Steps Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved to {save_path}")
    plt.close()


if __name__ == "__main__":
    import sys
    import os
    
    # Check for checkpoint
    checkpoint = 'final_model_clean.pth'
    
    if len(sys.argv) > 1:
        checkpoint = sys.argv[1]
    
    if not os.path.exists(checkpoint):
        print(f"Checkpoint {checkpoint} not found!")
        print("Available checkpoints:")
        checkpoints = [f for f in os.listdir('.') if f.endswith('.pth') and 'clean' in f]
        if checkpoints:
            for cp in sorted(checkpoints):
                print(f"  - {cp}")
            checkpoint = sorted(checkpoints)[-1]
            print(f"\nUsing latest: {checkpoint}")
        else:
            print("No checkpoints found! Train first with: python train_clean.py")
            sys.exit(1)
    
    # Test
    print("\n🧪 TESTING CLEAN AGENT\n")
    results = test_agent(checkpoint, n_episodes=100)
    
    if results:
        plot_results(results)
        
        # Performance assessment
        gold_rate = np.mean(results['gold_found']) * 100
        
        print("\n" + "=" * 70)
        print("PERFORMANCE ASSESSMENT")
        print("=" * 70)
        
        if gold_rate >= 75:
            print("🏆 EXCELLENT! Agent performs at expert level!")
        elif gold_rate >= 65:
            print("⭐ GREAT! Agent performs very well!")
        elif gold_rate >= 50:
            print("✓ GOOD! Agent is competent!")
        elif gold_rate >= 30:
            print("→ OKAY. Agent needs more training.")
        else:
            print("⚠️  LOW. Agent needs significant improvement.")
        
        print(f"\nGold Rate: {gold_rate:.1f}%")
        print(f"Target: 65-80%")
        print("=" * 70)