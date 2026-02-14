import torch
import torch.nn as nn
import torch.nn.functional as F
from wumpus_env import WumpusWorld
from agent import BeliefAwareOptionZeroAgent
import numpy as np
from collections import defaultdict
import copy


def compute_returns(rewards, gamma=0.99):
    """Compute discounted returns"""
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return torch.FloatTensor(returns)


def collect_episode(agent, env, max_steps=50):
    """
    Collect a single episode trajectory
    
    Returns:
        trajectory: Dict with states, actions, rewards, log_probs
        episode_info: Dict with episode statistics
    """
    obs = env.reset()
    agent.reset()
    
    trajectory = {
        'embeddings': [],
        'similarities': [],
        'actions': [],
        'rewards': [],
        'option_log_probs': [],
        'meta_log_probs': [],
        'option_indices': []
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
            action = 4  # GRAB
            obs, reward, done = env.step(action)
            trajectory['rewards'].append(reward)
            steps += 1
            continue
        
        # Get state representation
        state_tensor = agent.state_manager.to_tensor()
        embedding = agent.embedding_net(state_tensor.unsqueeze(0)).squeeze(0)
        similarities = agent.prototype_manager.get_similarities(state_tensor)
        
        # Select option (meta-policy)
        if agent.current_option_idx is None or agent._should_switch_option(embedding, similarities):
            option_idx, meta_log_prob = agent.meta_policy.select_option(embedding, similarities)
            agent.current_option_idx = option_idx
            trajectory['meta_log_probs'].append(meta_log_prob)
        
        # Get action from option
        current_option = agent.options[agent.current_option_idx]
        action, option_log_prob = current_option.get_action(embedding, similarities)
        
        # Validate and possibly override
        is_valid, risk_score, reason = agent.state_manager.validate_action(action)
        
        # If too risky, try alternatives
        if not is_valid or risk_score > 0.8:
            # Try other actions from same option
            for _ in range(3):
                action, option_log_prob = current_option.get_action(embedding, similarities)
                is_valid, risk_score, reason = agent.state_manager.validate_action(action)
                if is_valid and risk_score < 0.8:
                    break
            
            # If still bad, use safe fallback
            if not is_valid or risk_score > 0.8:
                action = 6  # NO_OP
                option_log_prob = torch.tensor(0.0, requires_grad=False)
        
        # Store trajectory
        trajectory['embeddings'].append(embedding)
        trajectory['similarities'].append(similarities)
        trajectory['actions'].append(action)
        trajectory['option_log_probs'].append(option_log_prob)
        trajectory['option_indices'].append(agent.current_option_idx)
        
        # Execute
        obs, reward, done = env.step(action)
        trajectory['rewards'].append(reward)
        steps += 1
    
    episode_info = {
        'total_reward': sum(trajectory['rewards']),
        'steps': steps,
        'won': env.score > 500,
        'got_gold': env.has_gold,
        'died': env.score <= -900,
        'final_score': env.score
    }
    
    return trajectory, episode_info


def inner_loop_update(agent, env, n_episodes=5, inner_lr=0.001):
    """
    Inner loop: Fast adaptation to specific environment
    
    This is like MAML's inner loop - quick task-specific adaptation
    
    Returns:
        adapted_params: Task-adapted parameters
        adaptation_loss: Loss on support set
    """
    # Clone current parameters
    original_params = {
        'embedding': copy.deepcopy(agent.embedding_net.state_dict()),
        'options': [copy.deepcopy(opt.state_dict()) for opt in agent.options],
        'meta': copy.deepcopy(agent.meta_policy.state_dict())
    }
    
    # Collect support episodes and adapt
    support_trajectories = []
    support_info = []
    
    for ep in range(n_episodes):
        trajectory, info = collect_episode(agent, env, max_steps=50)
        support_trajectories.append(trajectory)
        support_info.append(info)
    
    # Compute loss on support set
    total_loss = 0
    n_valid = 0
    
    for traj in support_trajectories:
        if len(traj['rewards']) < 2:
            continue
            
        returns = compute_returns(traj['rewards'], gamma=0.95)
        
        # Normalize returns
        if returns.std() > 1e-6:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # Policy gradient loss
        for log_prob, G in zip(traj['option_log_probs'], returns):
            if isinstance(log_prob, torch.Tensor) and log_prob.requires_grad:
                total_loss += -log_prob * G
                n_valid += 1
        
        # Meta-policy loss (less frequent updates)
        if len(traj['meta_log_probs']) > 0:
            for meta_log_prob in traj['meta_log_probs']:
                if isinstance(meta_log_prob, torch.Tensor) and meta_log_prob.requires_grad:
                    total_loss += -meta_log_prob * returns.mean() * 0.1  # Smaller weight
    
    if n_valid > 0:
        total_loss = total_loss / n_valid
        
        # Gradient step (inner loop)
        agent.optimizers['embedding'].zero_grad()
        for opt_optim in agent.optimizers['options']:
            opt_optim.zero_grad()
        agent.optimizers['meta'].zero_grad()
        
        total_loss.backward()
        
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(agent.embedding_net.parameters(), 1.0)
        for opt in agent.options:
            torch.nn.utils.clip_grad_norm_(opt.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(agent.meta_policy.parameters(), 1.0)
        
        # Take step with inner_lr
        for param_group in agent.optimizers['embedding'].param_groups:
            param_group['lr'] = inner_lr
        for opt_optim in agent.optimizers['options']:
            for param_group in opt_optim.param_groups:
                param_group['lr'] = inner_lr
        for param_group in agent.optimizers['meta'].param_groups:
            param_group['lr'] = inner_lr
        
        agent.optimizers['embedding'].step()
        for opt_optim in agent.optimizers['options']:
            opt_optim.step()
        agent.optimizers['meta'].step()
    
    # Get adapted parameters
    adapted_params = {
        'embedding': copy.deepcopy(agent.embedding_net.state_dict()),
        'options': [copy.deepcopy(opt.state_dict()) for opt in agent.options],
        'meta': copy.deepcopy(agent.meta_policy.state_dict())
    }
    
    # Restore original parameters
    agent.embedding_net.load_state_dict(original_params['embedding'])
    for i, opt_state in enumerate(original_params['options']):
        agent.options[i].load_state_dict(opt_state)
    agent.meta_policy.load_state_dict(original_params['meta'])
    
    avg_reward = np.mean([info['total_reward'] for info in support_info])
    
    return adapted_params, total_loss if n_valid > 0 else torch.tensor(0.0), avg_reward


def outer_loop_update(agent, env, adapted_params, n_episodes=3, outer_lr=0.0001):
    """
    Outer loop: Meta-learning update
    
    Use adapted parameters to collect query set and compute meta-gradient
    
    Returns:
        meta_loss: Loss on query set (for logging)
        query_reward: Average reward on query episodes
    """
    # Load adapted parameters
    agent.embedding_net.load_state_dict(adapted_params['embedding'])
    for i, opt_state in enumerate(adapted_params['options']):
        agent.options[i].load_state_dict(opt_state)
    agent.meta_policy.load_state_dict(adapted_params['meta'])
    
    # Collect query episodes
    query_trajectories = []
    query_info = []
    
    for ep in range(n_episodes):
        trajectory, info = collect_episode(agent, env, max_steps=50)
        query_trajectories.append(trajectory)
        query_info.append(info)
    
    # Compute meta loss on query set
    total_loss = 0
    n_valid = 0
    
    for traj in query_trajectories:
        if len(traj['rewards']) < 2:
            continue
            
        returns = compute_returns(traj['rewards'], gamma=0.95)
        
        if returns.std() > 1e-6:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        for log_prob, G in zip(traj['option_log_probs'], returns):
            if isinstance(log_prob, torch.Tensor) and log_prob.requires_grad:
                total_loss += -log_prob * G
                n_valid += 1
        
        # Meta-policy loss
        if len(traj['meta_log_probs']) > 0:
            for meta_log_prob in traj['meta_log_probs']:
                if isinstance(meta_log_prob, torch.Tensor) and meta_log_prob.requires_grad:
                    total_loss += -meta_log_prob * returns.mean() * 0.1
    
    if n_valid > 0:
        total_loss = total_loss / n_valid
        
        # Meta-gradient step
        agent.optimizers['embedding'].zero_grad()
        for opt_optim in agent.optimizers['options']:
            opt_optim.zero_grad()
        agent.optimizers['meta'].zero_grad()
        
        total_loss.backward()
        
        # Clip
        torch.nn.utils.clip_grad_norm_(agent.embedding_net.parameters(), 1.0)
        for opt in agent.options:
            torch.nn.utils.clip_grad_norm_(opt.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(agent.meta_policy.parameters(), 1.0)
        
        # Update with outer_lr
        for param_group in agent.optimizers['embedding'].param_groups:
            param_group['lr'] = outer_lr
        for opt_optim in agent.optimizers['options']:
            for param_group in opt_optim.param_groups:
                param_group['lr'] = outer_lr
        for param_group in agent.optimizers['meta'].param_groups:
            param_group['lr'] = outer_lr
        
        agent.optimizers['embedding'].step()
        for opt_optim in agent.optimizers['options']:
            opt_optim.step()
        agent.optimizers['meta'].step()
    
    avg_reward = np.mean([info['total_reward'] for info in query_info])
    win_rate = np.mean([info['won'] for info in query_info])
    gold_rate = np.mean([info['got_gold'] for info in query_info])
    
    return total_loss if n_valid > 0 else torch.tensor(0.0), avg_reward, win_rate, gold_rate


def meta_train_maml(n_tasks=200, support_episodes=5, query_episodes=3, 
                    inner_lr=0.001, outer_lr=0.0001):
    """
    Meta-train using MAML-style algorithm
    
    For each task (Wumpus configuration):
        1. Clone parameters
        2. Inner loop: Fast adaptation using support set
        3. Outer loop: Meta-update using query set
    """
    agent = BeliefAwareOptionZeroAgent()
    
    print("=" * 70)
    print("META-TRAINING WITH MAML")
    print("=" * 70)
    print(f"Tasks: {n_tasks}")
    print(f"Support episodes per task: {support_episodes}")
    print(f"Query episodes per task: {query_episodes}")
    print(f"Inner LR: {inner_lr}, Outer LR: {outer_lr}")
    print("=" * 70)
    
    stats = defaultdict(list)
    
    for task_idx in range(n_tasks):
        print(f"\n{'='*70}")
        print(f"TASK {task_idx + 1}/{n_tasks}")
        print(f"{'='*70}")
        
        # Create new environment (new task)
        env = WumpusWorld(seed=task_idx)
        
        # Compute prototypes for this task
        print("Computing prototypes...")
        agent.adapt(env, n_episodes=3)
        
        # Inner loop: Task-specific adaptation
        print(f"Inner loop: Adapting with {support_episodes} episodes...")
        adapted_params, inner_loss, support_reward = inner_loop_update(
            agent, env, n_episodes=support_episodes, inner_lr=inner_lr
        )
        
        # Outer loop: Meta-learning update
        print(f"Outer loop: Meta-update with {query_episodes} episodes...")
        meta_loss, query_reward, win_rate, gold_rate = outer_loop_update(
            agent, env, adapted_params, n_episodes=query_episodes, outer_lr=outer_lr
        )
        
        # Log statistics
        stats['support_reward'].append(support_reward)
        stats['query_reward'].append(query_reward)
        stats['win_rate'].append(win_rate)
        stats['gold_rate'].append(gold_rate)
        stats['inner_loss'].append(inner_loss.item() if isinstance(inner_loss, torch.Tensor) else 0)
        stats['meta_loss'].append(meta_loss.item() if isinstance(meta_loss, torch.Tensor) else 0)
        
        print(f"\nTask {task_idx + 1} Results:")
        print(f"  Support Reward: {support_reward:.1f}")
        print(f"  Query Reward: {query_reward:.1f}")
        print(f"  Win Rate: {win_rate*100:.1f}%")
        print(f"  Gold Rate: {gold_rate*100:.1f}%")
        print(f"  Inner Loss: {stats['inner_loss'][-1]:.4f}")
        print(f"  Meta Loss: {stats['meta_loss'][-1]:.4f}")
        
        # Running averages (last 10 tasks)
        if len(stats['query_reward']) >= 10:
            recent_reward = np.mean(stats['query_reward'][-10:])
            recent_win = np.mean(stats['win_rate'][-10:])
            recent_gold = np.mean(stats['gold_rate'][-10:])
            
            print(f"\nLast 10 Tasks Average:")
            print(f"  Reward: {recent_reward:.1f}")
            print(f"  Win Rate: {recent_win*100:.1f}%")
            print(f"  Gold Rate: {recent_gold*100:.1f}%")
        
        # Save checkpoint every 20 tasks
        if (task_idx + 1) % 20 == 0:
            checkpoint_path = f'checkpoint_maml_{task_idx + 1}.pth'
            agent.save(checkpoint_path)
            print(f"\n✓ Saved {checkpoint_path}")
            
            # Save stats
            import pickle
            with open(f'stats_maml_{task_idx + 1}.pkl', 'wb') as f:
                pickle.dump(dict(stats), f)
    
    # Final save
    print("\n" + "=" * 70)
    print("META-TRAINING COMPLETE!")
    print("=" * 70)
    
    agent.save('final_model_maml.pth')
    
    # Print final statistics
    print(f"\nFinal Performance (last 20 tasks):")
    print(f"  Average Reward: {np.mean(stats['query_reward'][-20:]):.1f}")
    print(f"  Win Rate: {np.mean(stats['win_rate'][-20:])*100:.1f}%")
    print(f"  Gold Rate: {np.mean(stats['gold_rate'][-20:])*100:.1f}%")
    
    return agent, stats


if __name__ == "__main__":
    import sys
    
    # Check for command line args
    n_tasks = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    
    try:
        agent, stats = meta_train_maml(
            n_tasks=n_tasks,
            support_episodes=5,
            query_episodes=3,
            inner_lr=0.001,
            outer_lr=0.0001
        )
        
        print("\n✓ Training completed successfully!")
        
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    except Exception as e:
        print(f"\n\nTraining failed: {e}")
        import traceback
        traceback.print_exc()
