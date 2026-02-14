import torch
import numpy as np
from wumpus_env import WumpusWorld
from agent import BeliefAwareOptionZeroAgent
import matplotlib.pyplot as plt
from collections import defaultdict


def test_agent(checkpoint_path, n_test_episodes=100, adaptation_episodes=3, seed_start=10000):
    """
    Test trained agent on new Wumpus configurations

    Args:
        checkpoint_path: Path to trained model checkpoint
        n_test_episodes: Number of test episodes
        adaptation_episodes: Episodes for adaptation (default 3)
        seed_start: Starting seed for test environments

    Returns:
        dict: Test results and statistics
    """
    print("=" * 60)
    print("TESTING TRAINED AGENT")
    print("=" * 60)

    # Load agent
    print(f"\nLoading agent from {checkpoint_path}...")
    agent = BeliefAwareOptionZeroAgent()

    try:
        checkpoint = torch.load(checkpoint_path)
        agent.embedding_net.load_state_dict(checkpoint['embedding_net'])
        for i, opt_state in enumerate(checkpoint['options']):
            agent.options[i].load_state_dict(opt_state)
        agent.meta_policy.load_state_dict(checkpoint['meta_policy'])
        print("✓ Agent loaded successfully")
    except Exception as e:
        print(f"✗ Failed to load agent: {e}")
        return None

    # Test results storage
    results = {
        'scores': [],
        'steps': [],
        'wins': [],
        'deaths': [],
        'timeouts': [],
        'gold_found': [],
        'wumpus_killed': []
    }

    print(f"\nRunning {n_test_episodes} test episodes...")
    print(f"Adaptation episodes per config: {adaptation_episodes}")
    print("-" * 60)

    for test_idx in range(n_test_episodes):
        # Create new test environment
        env = WumpusWorld(seed=seed_start + test_idx)

        # Adapt to this specific configuration
        agent.adapt(env, n_episodes=adaptation_episodes)

        # Reset and run test episode
        obs = env.reset()
        agent.state_manager.reset()
        agent.current_option_idx = None
        done = False

        episode_steps = 0
        max_episode_steps = 50

        while not done and episode_steps < max_episode_steps:
            # Get action from agent
            action = agent.act(obs)

            # Execute action
            obs, reward, done = env.step(action)
            env.print_world(show_hidden=True)
            episode_steps += 1

        # Record results
        results['scores'].append(env.score)
        results['steps'].append(env.steps)
        results['wins'].append(1 if env.score > 500 else 0)  # Gold + back home
        results['deaths'].append(1 if env.score <= -900 else 0)  # Died
        results['timeouts'].append(1 if env.steps >= 50 else 0)  # Timeout
        results['gold_found'].append(1 if env.has_gold else 0)
        results['wumpus_killed'].append(1 if not env.wumpus_alive and not env.has_arrow else 0)

        # Print progress
        if (test_idx + 1) % 10 == 0:
            print(f"Completed {test_idx + 1}/{n_test_episodes} episodes")
            print(f"  Current avg score: {np.mean(results['scores']):.1f}")
            print(f"  Current win rate: {np.mean(results['wins']) * 100:.1f}%")

    # Calculate statistics
    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)
    print(f"\nTotal Episodes: {n_test_episodes}")
    print(f"Adaptation Episodes per Config: {adaptation_episodes}")
    print("\n--- PERFORMANCE METRICS ---")
    print(f"Average Score: {np.mean(results['scores']):.2f} ± {np.std(results['scores']):.2f}")
    print(f"Median Score: {np.median(results['scores']):.2f}")
    print(f"Best Score: {np.max(results['scores']):.2f}")
    print(f"Worst Score: {np.min(results['scores']):.2f}")

    print(f"\n--- SUCCESS RATES ---")
    print(f"Win Rate (Gold + Return): {np.mean(results['wins']) * 100:.2f}%")
    print(f"Gold Found Rate: {np.mean(results['gold_found']) * 100:.2f}%")
    print(f"Death Rate: {np.mean(results['deaths']) * 100:.2f}%")
    print(f"Timeout Rate: {np.mean(results['timeouts']) * 100:.2f}%")
    print(f"Wumpus Killed Rate: {np.mean(results['wumpus_killed']) * 100:.2f}%")

    print(f"\n--- EFFICIENCY ---")
    print(f"Average Steps: {np.mean(results['steps']):.2f}")
    print(f"Average Steps (Wins Only): {np.mean([s for s, w in zip(results['steps'], results['wins']) if w]):.2f}")

    print("=" * 60)

    return results


def plot_results(results, save_path='test_results.png'):
    """
    Plot test results

    Args:
        results: Dictionary of test results
        save_path: Path to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Score distribution
    axes[0, 0].hist(results['scores'], bins=30, edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(np.mean(results['scores']), color='red', linestyle='--',
                       label=f'Mean: {np.mean(results["scores"]):.1f}')
    axes[0, 0].set_xlabel('Score')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Score Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Plot 2: Scores over episodes
    axes[0, 1].plot(results['scores'], alpha=0.6, linewidth=0.8)
    axes[0, 1].axhline(np.mean(results['scores']), color='red', linestyle='--',
                       label=f'Mean: {np.mean(results["scores"]):.1f}')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Score')
    axes[0, 1].set_title('Score Over Episodes')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # Plot 3: Success rates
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

    # Plot 4: Steps distribution
    axes[1, 1].hist(results['steps'], bins=20, edgecolor='black', alpha=0.7, color='skyblue')
    axes[1, 1].axvline(np.mean(results['steps']), color='red', linestyle='--',
                       label=f'Mean: {np.mean(results["steps"]):.1f}')
    axes[1, 1].set_xlabel('Steps')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Steps Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Results plot saved to {save_path}")
    plt.show()


def compare_checkpoints(checkpoint_paths, n_test_episodes=50):
    """
    Compare multiple checkpoints

    Args:
        checkpoint_paths: List of checkpoint paths
        n_test_episodes: Number of episodes per checkpoint

    Returns:
        dict: Comparison results
    """
    print("=" * 60)
    print("COMPARING CHECKPOINTS")
    print("=" * 60)

    comparison = {}

    for i, checkpoint_path in enumerate(checkpoint_paths):
        print(f"\n--- Testing Checkpoint {i + 1}/{len(checkpoint_paths)} ---")
        print(f"Path: {checkpoint_path}")

        results = test_agent(checkpoint_path, n_test_episodes=n_test_episodes,
                             adaptation_episodes=3, seed_start=10000)

        if results:
            comparison[checkpoint_path] = {
                'mean_score': np.mean(results['scores']),
                'win_rate': np.mean(results['wins']) * 100,
                'death_rate': np.mean(results['deaths']) * 100,
                'avg_steps': np.mean(results['steps'])
            }

    # Print comparison
    print("\n" + "=" * 60)
    print("CHECKPOINT COMPARISON")
    print("=" * 60)

    for checkpoint, metrics in comparison.items():
        print(f"\n{checkpoint}:")
        print(f"  Mean Score: {metrics['mean_score']:.2f}")
        print(f"  Win Rate: {metrics['win_rate']:.2f}%")
        print(f"  Death Rate: {metrics['death_rate']:.2f}%")
        print(f"  Avg Steps: {metrics['avg_steps']:.2f}")

    return comparison


def detailed_episode_test(checkpoint_path, n_episodes=5, render=True):
    """
    Test with detailed episode-by-episode output

    Args:
        checkpoint_path: Path to checkpoint
        n_episodes: Number of episodes
        render: Whether to render each step
    """
    print("=" * 60)
    print("DETAILED EPISODE TEST")
    print("=" * 60)

    # Load agent
    agent = BeliefAwareOptionZeroAgent()
    checkpoint = torch.load(checkpoint_path)
    agent.embedding_net.load_state_dict(checkpoint['embedding_net'])
    for i, opt_state in enumerate(checkpoint['options']):
        agent.options[i].load_state_dict(opt_state)
    agent.meta_policy.load_state_dict(checkpoint['meta_policy'])

    for ep in range(n_episodes):
        print(f"\n{'=' * 60}")
        print(f"EPISODE {ep + 1}/{n_episodes}")
        print(f"{'=' * 60}")

        env = WumpusWorld(seed=20000 + ep)

        # Adapt
        print(f"\nAdapting to environment...")
        agent.adapt(env, n_episodes=3)

        # Run episode
        obs = env.reset()
        agent.state_manager.reset()
        agent.current_option_idx = None
        done = False
        step = 0

        if render:
            env.render()

        while not done and step < 50:
            print(f"\n--- Step {step + 1} ---")

            # Get action
            action = agent.act(obs)
            action_name = env.action_names[action]

            print(f"Action: {action_name}")

            # Execute
            obs, reward, done = env.step(action)
            env.print_world(show_hidden=True)

            print(f"Reward: {reward}, Score: {env.score}")
            print(f"Breeze: {obs['breeze']}, Stench: {obs['stench']}, Glitter: {obs['glitter']}")

            if render:
                env.render()

            step += 1

        print(f"\n{'=' * 60}")
        print(f"EPISODE {ep + 1} COMPLETE")
        print(f"Final Score: {env.score}")
        print(f"Steps: {env.steps}")
        print(f"Result: {'WIN' if env.score > 500 else 'LOSS'}")
        print(f"{'=' * 60}")


def quick_test(checkpoint_path='final_model.pth', test_cases=1):
    """Quick 10-episode test"""
    print("\n🚀 QUICK TEST (10 episodes)\n")
    results = test_agent(checkpoint_path, n_test_episodes=test_cases, adaptation_episodes=3)
    if results:
        plot_results(results, save_path='quick_test_results.png')
    return results


def full_test(checkpoint_path='final_model.pth'):
    """Full 100-episode test"""
    print("\n🚀 FULL TEST (100 episodes)\n")
    results = test_agent(checkpoint_path, n_test_episodes=100, adaptation_episodes=3)
    if results:
        plot_results(results, save_path='full_test_results.png')
    return results


if __name__ == "__main__":
    import sys

    # Default: test the latest checkpoint
    checkpoint = 'final_model_maml.pth'

    # Check if checkpoint exists
    import os

    if not os.path.exists(checkpoint):
        print(f"Checkpoint {checkpoint} not found!")
        print("Looking for available checkpoints...")
        checkpoints = [f for f in os.listdir('.') if f.startswith('checkpoint_') and f.endswith('.pth')]
        if checkpoints:
            checkpoint = sorted(checkpoints)[-1]  # Get latest
            print(f"Using {checkpoint}")
        else:
            print("No checkpoints found! Please train the agent first.")
            sys.exit(1)

    # Menu
    print("\n" + "=" * 60)
    print("TEST OPTIONS")
    print("=" * 60)
    print("1. Quick Test (10 episodes)")
    print("2. Full Test (100 episodes)")
    print("3. Detailed Test (5 episodes with rendering)")
    print("4. Compare Checkpoints")
    print("=" * 60)

    choice = input("\nSelect option (1-4) [default: 1]: ").strip() or "1"
    runs=input("\n number of runs:").strip() or "1"

    if choice == "1":
        results = quick_test(checkpoint, int(runs))

    elif choice == "2":
        results = full_test(checkpoint)

    elif choice == "3":
        detailed_episode_test(checkpoint, n_episodes=5, render=True)

    elif choice == "4":
        print("\nEnter checkpoint paths (comma-separated):")
        print("Example: checkpoint_10.pth,checkpoint_50.pth,checkpoint_100.pth")
        paths_input = input("Paths: ").strip()
        paths = [p.strip() for p in paths_input.split(',')]

        # Check if all exist
        valid_paths = [p for p in paths if os.path.exists(p)]
        if not valid_paths:
            print("No valid checkpoint paths provided!")
        else:
            compare_checkpoints(valid_paths, n_test_episodes=30)

    else:
        print("Invalid choice!")