"""
Training script for clean agent
Standard policy gradient with advantage
"""

import torch
import torch.nn.functional as F
from wumpus_env import WumpusWorld
from agent_clean import CleanAgent
import numpy as np
from collections import defaultdict


def compute_returns(rewards, gamma=0.95):
    """Compute discounted returns"""
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return torch.FloatTensor(returns)


def collect_episode(agent, env, max_steps=50):
    """
    Collect one episode
    
    Returns:
        trajectory: dict with states, actions, rewards, log_probs, values
        info: dict with episode statistics
    """
    obs = env.reset()
    agent.reset()
    
    trajectory = {
        'states': [],
        'actions': [],
        'rewards': [],
        'log_probs': [],
        'values': []
    }
    
    done = False
    steps = 0
    
    while not done and steps < max_steps:
        # Update beliefs
        agent.state_manager.update(
            obs['position'], obs['breeze'], obs['stench'],
            obs['glitter'], obs['bump']
        )
        
        # Quick gold grab
        if obs['glitter']:
            action = 4
            obs, reward, done = env.step(action)
            
            # Reward shaping
            shaped_reward = reward + 100  # Bonus for grabbing gold
            trajectory['rewards'].append(shaped_reward)
            
            # Store dummy values for alignment (won't be used in loss)
            trajectory['states'].append(torch.zeros(8, 4, 4))
            trajectory['actions'].append(action)
            trajectory['log_probs'].append(torch.tensor(0.0, requires_grad=False))
            trajectory['values'].append(torch.tensor(0.0))
            
            steps += 1
            continue
        
        # Get state
        state_tensor = agent.state_manager.to_tensor()
        
        # Get action mask
        mask = agent.get_action_mask()
        
        # Select action (with gradients)
        action, log_prob = agent.select_action(state_tensor, mask, training=True)
        
        # Get value estimate
        if agent.use_value:
            value = agent.get_value(state_tensor)
        else:
            value = torch.tensor(0.0)
        
        # Store
        trajectory['states'].append(state_tensor)
        trajectory['actions'].append(action)
        trajectory['log_probs'].append(log_prob)
        trajectory['values'].append(value)
        
        # Execute
        obs, reward, done = env.step(action)
        
        # Reward shaping
        shaped_reward = reward
        if env.has_gold:
            shaped_reward += 50  # Bonus for holding gold
            if obs['position'] == [3, 0]:
                shaped_reward += 200  # Big bonus for returning home
        
        trajectory['rewards'].append(shaped_reward)
        steps += 1
    
    info = {
        'total_reward': sum(trajectory['rewards']),
        'steps': steps,
        'won': env.score > 500,
        'got_gold': env.has_gold,
        'died': env.score <= -900,
        'final_score': env.score
    }
    
    return trajectory, info


def train_step(agent, trajectory, entropy_coef=0.01):
    """
    Update agent from trajectory
    Uses advantage actor-critic
    """
    if len(trajectory['rewards']) < 2:
        return 0.0, 0.0
    
    # Compute returns
    returns = compute_returns(trajectory['rewards'], gamma=0.95)
    
    # Get values
    if agent.use_value:
        values = torch.stack(trajectory['values'])
        
        # Compute advantages
        advantages = returns - values.detach()
        
        # Normalize advantages
        if advantages.std() > 1e-6:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    else:
        # No value network - use returns directly
        advantages = returns
        if advantages.std() > 1e-6:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        values = torch.zeros_like(returns)
    
    # Policy loss (maximize advantage)
    policy_loss = 0
    entropy_loss = 0
    n_valid = 0
    
    for log_prob, advantage in zip(trajectory['log_probs'], advantages):
        if isinstance(log_prob, torch.Tensor) and log_prob.requires_grad:
            policy_loss += -log_prob * advantage
            
            # Entropy bonus for exploration
            entropy_loss += log_prob * entropy_coef
            
            n_valid += 1
    
    if n_valid == 0:
        return 0.0, 0.0
    
    policy_loss = policy_loss / n_valid
    entropy_loss = entropy_loss / n_valid
    
    # Value loss (if using value network)
    if agent.use_value:
        value_loss = F.mse_loss(values, returns)
    else:
        value_loss = torch.tensor(0.0)
    
    # Total loss
    total_loss = policy_loss + entropy_loss + value_loss
    
    # Update
    agent.optimizer_emb.zero_grad()
    agent.optimizer_pol.zero_grad()
    if agent.use_value:
        agent.optimizer_val.zero_grad()
    
    total_loss.backward()
    
    # Clip gradients
    torch.nn.utils.clip_grad_norm_(agent.embedding_net.parameters(), 1.0)
    torch.nn.utils.clip_grad_norm_(agent.policy_net.parameters(), 1.0)
    if agent.use_value:
        torch.nn.utils.clip_grad_norm_(agent.value_net.parameters(), 1.0)
    
    agent.optimizer_emb.step()
    agent.optimizer_pol.step()
    if agent.use_value:
        agent.optimizer_val.step()
    
    return policy_loss.item(), value_loss.item() if agent.use_value else 0.0


def train_clean(n_episodes=1000, save_every=100):
    """
    Train clean agent with standard policy gradient
    """
    agent = CleanAgent(grid_size=4, embedding_dim=128, use_value=True)
    
    print("=" * 70)
    print("TRAINING CLEAN AGENT")
    print("=" * 70)
    print("Architecture: State → Embedding → Policy → Action")
    print("No MAML, No Few-Shot, No Options")
    print(f"Episodes: {n_episodes}")
    print("=" * 70)
    
    stats = defaultdict(list)
    
    for ep in range(n_episodes):
        # New environment each episode
        env = WumpusWorld(seed=ep)
        
        # Collect episode
        trajectory, info = collect_episode(agent, env, max_steps=50)
        
        # Train
        policy_loss, value_loss = train_step(agent, trajectory)
        
        # Track stats
        stats['scores'].append(info['final_score'])
        stats['rewards'].append(info['total_reward'])
        stats['golds'].append(1 if info['got_gold'] else 0)
        stats['wins'].append(1 if info['won'] else 0)
        stats['deaths'].append(1 if info['died'] else 0)
        stats['steps'].append(info['steps'])
        stats['policy_loss'].append(policy_loss)
        stats['value_loss'].append(value_loss)
        
        # Print progress
        if (ep + 1) % 20 == 0:
            recent_score = np.mean(stats['scores'][-20:])
            recent_gold = np.mean(stats['golds'][-20:]) * 100
            recent_win = np.mean(stats['wins'][-20:]) * 100
            recent_death = np.mean(stats['deaths'][-20:]) * 100
            recent_steps = np.mean(stats['steps'][-20:])
            
            print(f"\nEpisode {ep + 1}/{n_episodes}")
            print(f"  Score:  {recent_score:6.1f}")
            print(f"  Gold:   {recent_gold:5.1f}%")
            print(f"  Win:    {recent_win:5.1f}%")
            print(f"  Death:  {recent_death:5.1f}%")
            print(f"  Steps:  {recent_steps:5.1f}")
            print(f"  P-Loss: {policy_loss:6.3f}")
            
            # Milestones
            if recent_gold >= 70:
                print("  🏆 EXCELLENT! Gold > 70%")
            elif recent_gold >= 60:
                print("  ⭐ GREAT! Gold > 60%")
            elif recent_gold >= 50:
                print("  ✓ GOOD! Gold > 50%")
            elif recent_gold >= 30:
                print("  → Progress... Gold > 30%")
            elif recent_gold < 10 and ep > 200:
                print("  ⚠️  Low gold rate - may need tuning")
        
        # Save checkpoints
        if (ep + 1) % save_every == 0:
            agent.save(f'checkpoint_clean_{ep + 1}.pth')
            print(f"  💾 Saved checkpoint_clean_{ep + 1}.pth")
    
    # Final save
    agent.save('final_model_clean.pth')
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    
    # Final stats (last 100 episodes)
    print(f"\nFinal Performance (last 100 episodes):")
    print(f"  Avg Score:   {np.mean(stats['scores'][-100:]):6.1f}")
    print(f"  Gold Rate:   {np.mean(stats['golds'][-100:])*100:5.1f}%")
    print(f"  Win Rate:    {np.mean(stats['wins'][-100:])*100:5.1f}%")
    print(f"  Death Rate:  {np.mean(stats['deaths'][-100:])*100:5.1f}%")
    print(f"  Avg Steps:   {np.mean(stats['steps'][-100:]):5.1f}")
    
    return agent, stats


if __name__ == "__main__":
    import sys
    
    n_episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    
    print(f"\n🎯 CLEAN ARCHITECTURE TRAINING")
    print(f"   Episodes: {n_episodes}")
    print(f"   Estimated time: {n_episodes * 0.1 / 60:.1f} minutes")
    print(f"   Expected gold rate: 65-80%\n")
    
    try:
        agent, stats = train_clean(n_episodes=n_episodes, save_every=100)
        
        print("\n✓ Training complete!")
        print("  Test with: python test_clean.py")
        
    except KeyboardInterrupt:
        print("\n⚠️  Training interrupted")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()