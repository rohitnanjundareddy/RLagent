import torch
import torch.nn as nn
import torch.nn.functional as F
from wumpus_env import WumpusWorld
from agent import BeliefAwareOptionZeroAgent
import numpy as np


def compute_returns(rewards, gamma=0.99):
    """Compute discounted returns"""
    returns = []
    G = 0
    for r in reversed(rewards):
        G = r + gamma * G
        returns.insert(0, G)
    return returns


def check_model_health(model):
    """Check if model has NaN or Inf"""
    for param in model.parameters():
        if torch.isnan(param).any() or torch.isinf(param).any():
            return False
    return True


def reset_option(agent, option_idx):
    """Reset a corrupted option"""
    from model import Option

    agent.options[option_idx] = Option(
        f'Option_{option_idx}',
        n_actions=7,
        embedding_dim=agent.embedding_dim,
        n_categories=5
    )

    # Reinitialize weights
    for m in agent.options[option_idx].modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=0.01)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    # Create new optimizer
    agent.optimizers['options'][option_idx] = torch.optim.Adam(
        agent.options[option_idx].parameters(),
        lr=1e-4
    )

    print(f"    ⚠ Reset option {option_idx}")


def meta_train(n_configs=100, episodes_per_config=10):
    """
    Meta-train agent across multiple Wumpus configurations
    """
    agent = BeliefAwareOptionZeroAgent()

    print(f"Starting meta-training on {n_configs} configurations...")

    # Track which options are healthy
    corrupted_options = set()

    for config_idx in range(n_configs):
        print(f"\n=== Config {config_idx + 1}/{n_configs} ===")

        # Create new environment
        env = WumpusWorld(seed=config_idx)

        # Check and reset corrupted options before adaptation
        for opt_idx in range(len(agent.options)):
            if not check_model_health(agent.options[opt_idx]):
                reset_option(agent, opt_idx)
                corrupted_options.add(opt_idx)

        # Adapt to this config (compute prototypes)
        agent.adapt(env, n_episodes=5)

        # Train on this config
        for ep in range(episodes_per_config):
            obs = env.reset()
            agent.state_manager.reset()
            agent.current_option_idx = None
            done = False

            # Collect trajectory
            trajectory = {
                'states': [],
                'actions': [],
                'rewards': [],
                'log_probs': [],
                'option_indices': []
            }

            step_count = 0
            max_steps_per_episode = 50
            episode_failed = False

            while not done and step_count < max_steps_per_episode and not episode_failed:
                # Get state
                state_tensor = agent.state_manager.to_tensor()

                # Embed (no grad for selection)
                with torch.no_grad():
                    embedding = agent.embedding_net(state_tensor.unsqueeze(0)).squeeze(0)

                # Check for NaN in embedding
                if torch.isnan(embedding).any():
                    print(f"  Episode {ep + 1}: NaN in embedding, skipping episode")
                    episode_failed = True
                    break

                # Get similarities
                similarities = agent.prototype_manager.get_similarities(state_tensor)

                # Check for NaN in similarities
                if any(np.isnan(v) for v in similarities.values()):
                    print(f"  Episode {ep + 1}: NaN in similarities, skipping episode")
                    episode_failed = True
                    break

                # Select option
                if agent.current_option_idx is None or agent._should_switch_option(embedding, similarities):
                    try:
                        agent.current_option_idx, meta_log_prob = agent.meta_policy.select_option(embedding,
                                                                                                  similarities)
                    except (ValueError, RuntimeError) as e:
                        print(f"  Episode {ep + 1}: Error selecting option: {e}")
                        episode_failed = True
                        break

                # Check if selected option is healthy
                if not check_model_health(agent.options[agent.current_option_idx]):
                    reset_option(agent, agent.current_option_idx)

                current_option = agent.options[agent.current_option_idx]

                # Get action with gradient (for training)
                try:
                    embedding_with_grad = agent.embedding_net(state_tensor.unsqueeze(0)).squeeze(0)

                    # Check embedding before using it
                    if torch.isnan(embedding_with_grad).any():
                        print(f"  Episode {ep + 1}: NaN in embedding_with_grad, skipping")
                        episode_failed = True
                        break

                    action, log_prob = current_option.get_action(embedding_with_grad, similarities)

                    # Check for NaN in log_prob
                    if torch.isnan(log_prob).any():
                        print(f"  Episode {ep + 1}: NaN in log_prob, using random action")
                        action = np.random.randint(0, 4)
                        log_prob = torch.tensor(0.0, requires_grad=False)

                except (ValueError, RuntimeError) as e:
                    print(f"  Episode {ep + 1}: Error in get_action: {e}, using random")
                    action = np.random.randint(0, 4)
                    log_prob = torch.tensor(0.0, requires_grad=False)

                # Validate action
                is_valid, risk_score, reason = agent.state_manager.validate_action(action)

                # If invalid, try a few times
                attempt = 0
                while not is_valid and attempt < 3:
                    try:
                        action, log_prob = current_option.get_action(embedding_with_grad, similarities)
                        is_valid, risk_score, reason = agent.state_manager.validate_action(action)
                    except (ValueError, RuntimeError):
                        action = np.random.randint(0, 4)
                        is_valid = False
                    attempt += 1

                if not is_valid:
                    action = 6  # NO_OP

                # Store trajectory data
                trajectory['states'].append(state_tensor)
                trajectory['actions'].append(action)
                trajectory['log_probs'].append(log_prob)
                trajectory['option_indices'].append(agent.current_option_idx)

                # Execute action
                obs, reward, done = env.step(action)
                trajectory['rewards'].append(reward)

                # Update beliefs
                agent.state_manager.update(
                    obs['position'],
                    obs['breeze'],
                    obs['stench'],
                    obs['glitter'],
                    obs['bump']
                )

                step_count += 1

            # Skip if episode failed
            if episode_failed or len(trajectory['rewards']) < 2:
                print(f"  Episode {ep + 1}: Skipped (episode failed or too short)")
                continue

            # Compute returns
            returns = compute_returns(trajectory['rewards'])
            returns_tensor = torch.FloatTensor(returns)

            # Check for NaN in returns
            if torch.isnan(returns_tensor).any() or torch.isinf(returns_tensor).any():
                print(f"  Episode {ep + 1}: Skipped (NaN/Inf in returns)")
                continue

            # Normalize returns carefully
            if len(returns) > 1:
                returns_mean = returns_tensor.mean()
                returns_std = returns_tensor.std()

                # Only normalize if std is reasonable
                if returns_std > 1e-6 and not torch.isnan(returns_std) and not torch.isinf(returns_std):
                    returns_tensor = (returns_tensor - returns_mean) / (returns_std + 1e-8)
                elif not torch.isnan(returns_mean):
                    returns_tensor = returns_tensor - returns_mean
                else:
                    print(f"  Episode {ep + 1}: Skipped (invalid normalization)")
                    continue

            # Compute policy gradient loss
            policy_loss = 0
            valid_steps = 0

            for log_prob, G in zip(trajectory['log_probs'], returns_tensor):
                # Skip if not a proper tensor
                if not isinstance(log_prob, torch.Tensor):
                    continue
                if not log_prob.requires_grad:
                    continue

                # Check for NaN
                if torch.isnan(log_prob).any() or torch.isnan(G).any():
                    continue

                loss_term = -log_prob * G

                if torch.isnan(loss_term).any() or torch.isinf(loss_term).any():
                    continue

                policy_loss += loss_term
                valid_steps += 1

            if valid_steps == 0:
                print(f"  Episode {ep + 1}: Skipped (no valid gradient steps)")
                continue

            policy_loss = policy_loss / valid_steps

            # Final NaN check
            if torch.isnan(policy_loss).any() or torch.isinf(policy_loss).any():
                print(f"  Episode {ep + 1}: Skipped (NaN/Inf loss)")
                continue

            # Update option that was used most
            option_idx = max(set(trajectory['option_indices']),
                             key=trajectory['option_indices'].count)

            # Check option health before update
            if not check_model_health(agent.options[option_idx]):
                print(f"  Episode {ep + 1}: Option {option_idx} corrupted, resetting")
                reset_option(agent, option_idx)
                continue

            # Zero gradients
            agent.optimizers['options'][option_idx].zero_grad()

            try:
                # Backward
                policy_loss.backward()

                # Check gradients
                has_nan_grad = False
                for param in agent.options[option_idx].parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                            has_nan_grad = True
                            break

                if has_nan_grad:
                    print(f"  Episode {ep + 1}: NaN/Inf gradient detected, skipping update")
                    agent.optimizers['options'][option_idx].zero_grad()
                    continue

                # Clip gradients
                torch.nn.utils.clip_grad_norm_(
                    agent.options[option_idx].parameters(),
                    max_norm=0.5
                )

                # Update
                agent.optimizers['options'][option_idx].step()

                # Check health after update
                if not check_model_health(agent.options[option_idx]):
                    print(f"  Episode {ep + 1}: Option {option_idx} corrupted after update, resetting")
                    reset_option(agent, option_idx)
                    continue

            except RuntimeError as e:
                print(f"  Episode {ep + 1}: Runtime error during update: {e}")
                agent.optimizers['options'][option_idx].zero_grad()
                continue

            total_reward = sum(trajectory['rewards'])
            print(f"  Episode {ep + 1}: Reward={total_reward:.1f}, Loss={policy_loss.item():.4f}, Steps={env.steps}")

        # Save checkpoint every 10 configs
        if (config_idx + 1) % 10 == 0:
            # Check all models
            all_healthy = True
            all_healthy = all_healthy and check_model_health(agent.embedding_net)
            all_healthy = all_healthy and check_model_health(agent.meta_policy)
            for opt in agent.options:
                all_healthy = all_healthy and check_model_health(opt)

            if all_healthy:
                torch.save({
                    'embedding_net': agent.embedding_net.state_dict(),
                    'options': [opt.state_dict() for opt in agent.options],
                    'meta_policy': agent.meta_policy.state_dict(),
                    'config_idx': config_idx,
                    'corrupted_options': list(corrupted_options)
                }, f'checkpoint_{config_idx + 1}.pth')
                print(f"  ✓ Saved checkpoint_{config_idx + 1}.pth")
            else:
                print(f"  ✗ Skipped checkpoint (model contains NaN/Inf)")

    print("\nMeta-training complete!")
    print(f"Corrupted options during training: {corrupted_options}")
    return agent


if __name__ == "__main__":
    try:
        agent = meta_train(n_configs=1000, episodes_per_config=10)

        # Save final model (if healthy)
        all_healthy = True
        all_healthy = all_healthy and check_model_health(agent.embedding_net)
        all_healthy = all_healthy and check_model_health(agent.meta_policy)
        for opt in agent.options:
            all_healthy = all_healthy and check_model_health(opt)

        if all_healthy:
            torch.save({
                'embedding_net': agent.embedding_net.state_dict(),
                'options': [opt.state_dict() for opt in agent.options],
                'meta_policy': agent.meta_policy.state_dict()
            }, 'final_model.pth')
            print("✓ Saved final_model.pth")
        else:
            print("✗ Final model contains NaN/Inf, not saved")

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    except Exception as e:
        print(f"\n\nTraining failed with error: {e}")
        import traceback

        traceback.print_exc()