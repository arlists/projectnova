"""
Phase 3: RL fine-tuning with style rewards + rlgym-sim integration.

Takes the pretrained NOVA policy (GC-level) and fine-tunes it with:
  - Style discriminator reward
  - Novelty reward (prevents repetition)
  - Randomized objectives (forces versatility)
  - KL penalty to pretrained policy (preserves mechanics)

Uses PPO with rlgym v2 + RocketSim (no game client needed).

Usage:
    python -m training.style_rl
    python -m training.style_rl --pretrained checkpoints/pretrain/nova_pretrained_final.pt
    python -m training.style_rl --n-proc 32
"""

from __future__ import annotations

import argparse
import copy
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Bernoulli
import yaml

from models.policy import NovaPolicy, build_nova_policy
from models.discriminator import StyleDiscriminator
from training.rewards import NovaReward, NoveltyArchive, detect_goal


# ─── rlgym v2 custom components ─────────────────────────────────────

STATE_DIM = 35


class NovaObsBuilder:
    """
    Custom ObsBuilder that produces NOVA's 35-dim state vector.

    Layout:
      [0:3]   player pos    [3:6]   player vel
      [6:9]   player rot    [9:12]  player angvel
      [12]    player boost
      [13:16] ball pos      [16:19] ball vel
      [19:22] ball angvel
      [22:25] opponent pos  [25:28] opponent vel
      [28:31] opponent rot  [31:34] opponent angvel
      [34]    opponent boost
    """

    def get_obs_space(self):
        from rlgym.api import ObsSpaceType
        return np.zeros(STATE_DIM, dtype=np.float32)

    def reset(self, agents, initial_state, shared_info):
        pass

    def build_obs(self, agents, state, shared_info) -> dict:
        obs = {}
        agent_list = list(agents)

        for i, agent in enumerate(agent_list):
            car = state.cars[agent]
            ball = state.ball

            # Find opponent
            opponent_agent = None
            for other in agent_list:
                if other != agent:
                    opponent_agent = other
                    break

            s = np.zeros(STATE_DIM, dtype=np.float32)

            # Player state
            s[0:3] = car.physics.position
            s[3:6] = car.physics.linear_velocity
            s[6:9] = car.physics.euler_angles
            s[9:12] = car.physics.angular_velocity
            s[12] = car.boost_amount * 100.0  # normalize to 0-100

            # Ball state
            s[13:16] = ball.position
            s[16:19] = ball.linear_velocity
            s[19:22] = ball.angular_velocity

            # Opponent state
            if opponent_agent is not None:
                opp = state.cars[opponent_agent]
                s[22:25] = opp.physics.position
                s[25:28] = opp.physics.linear_velocity
                s[28:31] = opp.physics.euler_angles
                s[31:34] = opp.physics.angular_velocity
                s[34] = opp.boost_amount * 100.0

            obs[agent] = s

        return obs


class NovaActionParser:
    """
    Converts NOVA's 8-dim action vector to rlgym format.

    NOVA output: [throttle, steer, yaw, pitch, roll, jump, boost, handbrake]
    rlgym expects the same 8-dim format.
    """

    def __init__(self, tick_skip: int = 8):
        self.tick_skip = tick_skip

    def get_action_space(self):
        return np.zeros(8, dtype=np.float32)

    def parse_actions(self, actions: dict, state, shared_info) -> dict:
        parsed = {}
        for agent, action in actions.items():
            a = np.array(action, dtype=np.float32)
            # Clip continuous actions to [-1, 1]
            a[:5] = np.clip(a[:5], -1.0, 1.0)
            # Round binary actions
            a[5:] = (a[5:] > 0.5).astype(np.float32)
            parsed[agent] = a
        return parsed


class NovaRewardFunction:
    """
    rlgym RewardFunction that wraps NOVA's style reward system.

    Accumulates state history per episode and computes style/novelty/objective
    rewards at each step.
    """

    def __init__(self, nova_reward: NovaReward, seq_len: int = 150):
        self.nova_reward = nova_reward
        self.seq_len = seq_len
        self.state_buffers: dict[str, deque] = {}

    def reset(self, agents, initial_state, shared_info):
        self.state_buffers = {}
        for agent in agents:
            self.state_buffers[agent] = deque(maxlen=self.seq_len)
        self.nova_reward.new_episode()

    def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info) -> dict:
        rewards = {}

        for agent in agents:
            # Build current state vector (same as obs builder)
            car = state.cars[agent]
            ball = state.ball

            s = np.zeros(STATE_DIM, dtype=np.float32)
            s[0:3] = car.physics.position
            s[3:6] = car.physics.linear_velocity
            s[6:9] = car.physics.euler_angles
            s[9:12] = car.physics.angular_velocity
            s[12] = car.boost_amount * 100.0
            s[13:16] = ball.position
            s[16:19] = ball.linear_velocity
            s[19:22] = ball.angular_velocity

            # Find opponent
            for other in agents:
                if other != agent:
                    opp = state.cars[other]
                    s[22:25] = opp.physics.position
                    s[25:28] = opp.physics.linear_velocity
                    s[28:31] = opp.physics.euler_angles
                    s[31:34] = opp.physics.angular_velocity
                    s[34] = opp.boost_amount * 100.0
                    break

            self.state_buffers[agent].append(s)

            # Only compute style reward when we have enough history
            if len(self.state_buffers[agent]) >= self.seq_len:
                seq = np.array(self.state_buffers[agent])
                reward_info = self.nova_reward.compute(seq)
                rewards[agent] = reward_info["total"]
            else:
                # Simple reward while building up history
                # Reward touching ball and being aerial
                ball_dist = np.linalg.norm(s[13:16] - s[0:3])
                height_bonus = max(0, s[2] - 300) / 2000.0
                rewards[agent] = -ball_dist / 10000.0 + height_bonus * 0.1

        return rewards


# ─── Environment builder ─────────────────────────────────────────────

def build_nova_env(nova_reward: NovaReward = None, tick_skip: int = 8):
    """
    Build an rlgym v2 environment configured for NOVA training.

    Returns a function that creates the env (for use with rlgym-ppo's n_proc).
    """

    def _build():
        from rlgym.api import RLGym
        from rlgym.rocket_league.done_conditions import GoalCondition, NoTouchTimeoutCondition
        from rlgym.rocket_league.sim import RocketSimEngine
        from rlgym.rocket_league.state_mutators import (
            MutatorSequence, FixedTeamSizeMutator, KickoffMutator
        )

        # 1v1 self-play
        state_mutator = MutatorSequence(
            FixedTeamSizeMutator(blue_size=1, orange_size=1),
            KickoffMutator(),
        )

        obs_builder = NovaObsBuilder()
        action_parser = NovaActionParser(tick_skip=tick_skip)

        # Use NOVA reward if provided, otherwise basic reward
        if nova_reward is not None:
            reward_fn = NovaRewardFunction(nova_reward)
        else:
            reward_fn = NovaRewardFunction(NovaReward(
                style_model=StyleDiscriminator(),
                device="cpu",
            ))

        termination_cond = GoalCondition()
        truncation_cond = NoTouchTimeoutCondition(timeout=15)

        env = RLGym(
            state_mutator=state_mutator,
            obs_builder=obs_builder,
            action_parser=action_parser,
            reward_fn=reward_fn,
            termination_cond=termination_cond,
            truncation_cond=truncation_cond,
            transition_engine=RocketSimEngine(),
        )

        # Wrap for gym compatibility
        try:
            from rlgym_ppo.util import RLGymV2GymWrapper
            return RLGymV2GymWrapper(env)
        except ImportError:
            return env

    return _build


# ─── PPO Agent ───────────────────────────────────────────────────────

class PPOAgent(nn.Module):
    """
    PPO wrapper around NOVA policy for RL training.

    Adds a value head and converts the diffusion policy into a
    stochastic policy suitable for PPO.
    """

    def __init__(self, policy: NovaPolicy, value_hidden: int = 256):
        super().__init__()
        self.policy = policy

        self.value_head = nn.Sequential(
            nn.Linear(256, value_hidden),
            nn.GELU(),
            nn.Linear(value_hidden, value_hidden),
            nn.GELU(),
            nn.Linear(value_hidden, 1),
        )

        self.log_std = nn.Parameter(torch.zeros(5))

    def get_value(self, state_history: torch.Tensor) -> torch.Tensor:
        state_embed = self.policy.state_encoder(state_history)
        return self.value_head(state_embed).squeeze(-1)

    def get_action_and_value(
        self, state_history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        state_embed = self.policy.state_encoder(state_history)

        with torch.no_grad():
            mean_action = self.policy.sample(state_history)[:, 0, :]

        continuous_mean = mean_action[:, :5]
        std = self.log_std.exp().expand_as(continuous_mean)
        continuous_dist = Normal(continuous_mean, std)
        continuous_action = continuous_dist.rsample()
        continuous_action = torch.tanh(continuous_action)

        binary_logits = mean_action[:, 5:]
        binary_dist = Bernoulli(logits=binary_logits * 5.0)
        binary_action = binary_dist.sample()

        action = torch.cat([continuous_action, binary_action], dim=-1)

        continuous_lp = continuous_dist.log_prob(
            torch.atanh(continuous_action.clamp(-0.999, 0.999))
        ).sum(-1)
        binary_lp = binary_dist.log_prob(binary_action).sum(-1)
        log_prob = continuous_lp + binary_lp

        entropy = continuous_dist.entropy().sum(-1) + binary_dist.entropy().sum(-1)
        value = self.value_head(state_embed).squeeze(-1)

        return action, log_prob, entropy, value

    def evaluate_actions(
        self, state_history: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state_embed = self.policy.state_encoder(state_history)

        with torch.no_grad():
            mean_action = self.policy.sample(state_history)[:, 0, :]

        continuous_mean = mean_action[:, :5]
        std = self.log_std.exp().expand_as(continuous_mean)
        continuous_dist = Normal(continuous_mean, std)

        binary_logits = mean_action[:, 5:]
        binary_dist = Bernoulli(logits=binary_logits * 5.0)

        continuous_lp = continuous_dist.log_prob(
            torch.atanh(actions[:, :5].clamp(-0.999, 0.999))
        ).sum(-1)
        binary_lp = binary_dist.log_prob(actions[:, 5:]).sum(-1)
        log_prob = continuous_lp + binary_lp

        entropy = continuous_dist.entropy().sum(-1) + binary_dist.entropy().sum(-1)
        value = self.value_head(state_embed).squeeze(-1)

        return log_prob, entropy, value


# ─── Rollout buffer ──────────────────────────────────────────────────

class RolloutBuffer:
    def __init__(self):
        self.obs = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def add(self, obs, action, log_prob, reward, value, done):
        self.obs.append(obs)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_gae(self, last_value: float, gamma: float = 0.99, lam: float = 0.95):
        rewards = np.array(self.rewards)
        values = np.array(self.values + [last_value])
        dones = np.array(self.dones)

        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0

        for t in reversed(range(T)):
            delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + gamma * lam * (1 - dones[t]) * gae
            advantages[t] = gae

        returns = advantages + np.array(self.values)
        return advantages, returns

    def clear(self):
        self.__init__()

    def __len__(self):
        return len(self.rewards)


# ─── KL divergence ───────────────────────────────────────────────────

def compute_kl(current: NovaPolicy, frozen: NovaPolicy, states: torch.Tensor) -> float:
    with torch.no_grad():
        curr = current.sample(states)[:, 0, :5]
        froz = frozen.sample(states)[:, 0, :5]
        return F.mse_loss(curr, froz).item()


# ─── Main training ───────────────────────────────────────────────────

def train_with_rlgym_ppo(
    pretrained_path: Path,
    discriminator_path: Path | None,
    config: dict,
    output_dir: Path,
    n_proc: int = 32,
):
    """
    Train using rlgym-ppo's Learner (the standard community approach).
    This handles multi-process env vectorization automatically.
    """
    from rlgym_ppo import Learner

    rl_config = config.get("style_rl", {})

    # Build env factory
    env_factory = build_nova_env(tick_skip=8)

    min_inference_size = max(1, int(round(n_proc * 0.9)))

    learner = Learner(
        env_create_function=env_factory,
        n_proc=n_proc,
        min_inference_size=min_inference_size,
        metrics_logger=None,
        ppo_batch_size=rl_config.get("n_steps", 50000),
        ts_per_iteration=rl_config.get("n_steps", 50000),
        exp_buffer_size=rl_config.get("n_steps", 50000) * 3,
        ppo_minibatch_size=rl_config.get("batch_size", 50000),
        ppo_ent_coef=rl_config.get("ent_coef", 0.01),
        ppo_epochs=rl_config.get("n_epochs", 4),
        standardize_returns=True,
        standardize_obs=False,
        save_every_ts=1_000_000,
        timestep_limit=rl_config.get("total_timesteps", 5_000_000_000),
        log_to_wandb=True,
        wandb_project_name=rl_config.get("wandb_project", "nova-style-rl"),
        wandb_run_name="nova-rl",
        checkpoint_load_folder=str(pretrained_path.parent) if pretrained_path else None,
    )

    print(f"Starting rlgym-ppo training with {n_proc} processes")
    learner.learn()


def train_manual_ppo(
    pretrained_path: Path,
    discriminator_path: Path | None,
    config: dict,
    output_dir: Path,
):
    """
    Manual PPO loop with NOVA's custom reward system.
    Use this when you need full control over the reward (style/novelty/KL).
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir.mkdir(parents=True, exist_ok=True)

    rl_config = config.get("style_rl", {})
    policy_config = config.get("policy", {})
    data_config = config.get("data", {})

    # Build model
    full_config = {**policy_config, "data": data_config}
    policy = build_nova_policy(full_config)
    checkpoint = torch.load(pretrained_path, map_location=device)
    policy.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded pretrained policy from {pretrained_path}")

    pretrained_frozen = copy.deepcopy(policy).eval()
    for p in pretrained_frozen.parameters():
        p.requires_grad = False

    agent = PPOAgent(policy).to(device)

    # Style discriminator
    style_model = StyleDiscriminator()
    if discriminator_path and discriminator_path.exists():
        style_model.load_state_dict(torch.load(discriminator_path, map_location=device))

    # Reward
    reward_weights = rl_config.get("rewards", {})
    nova_reward = NovaReward(
        style_model=style_model,
        style_weight=reward_weights.get("style_weight", 2.0),
        novelty_weight=reward_weights.get("novelty_weight", 3.0),
        objective_weight=reward_weights.get("objective_weight", 1.0),
        kl_weight=reward_weights.get("kl_penalty_weight", 0.1),
        goal_weight=reward_weights.get("goal_weight", 1.0),
        device=device,
    )

    # Build environment
    env_factory = build_nova_env(nova_reward=nova_reward, tick_skip=8)
    env = env_factory()

    optimizer = torch.optim.Adam(agent.parameters(), lr=rl_config.get("learning_rate", 3e-4))

    # PPO hyperparams
    n_steps = rl_config.get("n_steps", 4096)
    batch_size = rl_config.get("batch_size", 2048)
    n_epochs = rl_config.get("n_epochs", 4)
    clip_range = rl_config.get("clip_range", 0.2)
    ent_coef = rl_config.get("ent_coef", 0.01)
    vf_coef = rl_config.get("vf_coef", 0.5)
    max_grad_norm = rl_config.get("max_grad_norm", 0.5)
    gamma = rl_config.get("gamma", 0.99)
    gae_lambda = rl_config.get("gae_lambda", 0.95)
    total_timesteps = rl_config.get("total_timesteps", 5_000_000_000)
    save_every = 500_000
    history_frames = data_config.get("history_frames", 32)

    # Wandb
    use_wandb = False
    wandb_project = rl_config.get("wandb_project")
    if wandb_project:
        try:
            import wandb
            wandb.init(project=wandb_project, config=rl_config)
            use_wandb = True
        except ImportError:
            pass

    print(f"\nStarting manual PPO on {device}")
    print(f"  Total timesteps: {total_timesteps:,}")
    print(f"  Steps per rollout: {n_steps}")
    print(f"  Reward: style={reward_weights.get('style_weight', 2.0)} "
          f"novelty={reward_weights.get('novelty_weight', 3.0)} "
          f"obj={reward_weights.get('objective_weight', 1.0)}")
    print()

    # ─── PPO Training Loop ──────────────────────────────────────────

    global_step = 0
    num_updates = 0
    start_time = time.time()
    episode_rewards = deque(maxlen=100)
    episode_reward = 0.0

    obs = env.reset()
    state_history = deque(maxlen=history_frames)

    # Fill initial history with zeros
    for _ in range(history_frames):
        state_history.append(np.zeros(STATE_DIM, dtype=np.float32))

    while global_step < total_timesteps:
        buffer = RolloutBuffer()
        nova_reward.new_episode()

        # ── Collect rollout ──────────────────────────────────────────
        agent.eval()
        for step in range(n_steps):
            state_history.append(obs if isinstance(obs, np.ndarray) else np.zeros(STATE_DIM))

            # Build history tensor
            hist = np.array(list(state_history), dtype=np.float32)
            hist_tensor = torch.from_numpy(hist).unsqueeze(0).to(device)

            with torch.no_grad():
                action, log_prob, entropy, value = agent.get_action_and_value(hist_tensor)

            action_np = action[0].cpu().numpy()
            log_prob_val = log_prob[0].item()
            value_val = value[0].item()

            # Step environment
            next_obs, reward, done, info = env.step(action_np)

            buffer.add(
                obs=hist.copy(),
                action=action_np.copy(),
                log_prob=log_prob_val,
                reward=float(reward),
                value=value_val,
                done=float(done),
            )

            episode_reward += float(reward)
            global_step += 1
            obs = next_obs

            if done:
                episode_rewards.append(episode_reward)
                episode_reward = 0.0
                obs = env.reset()
                state_history.clear()
                for _ in range(history_frames):
                    state_history.append(np.zeros(STATE_DIM, dtype=np.float32))
                nova_reward.new_episode()

        # ── Compute advantages ───────────────────────────────────────
        with torch.no_grad():
            last_hist = np.array(list(state_history), dtype=np.float32)
            last_tensor = torch.from_numpy(last_hist).unsqueeze(0).to(device)
            last_value = agent.get_value(last_tensor)[0].item()

        advantages, returns = buffer.compute_gae(last_value, gamma, gae_lambda)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # ── PPO Update ───────────────────────────────────────────────
        agent.train()

        b_obs = np.array(buffer.obs)
        b_actions = np.array(buffer.actions)
        b_log_probs = np.array(buffer.log_probs)
        b_advantages = advantages
        b_returns = returns

        n_samples = len(buffer)
        indices = np.arange(n_samples)

        total_pg_loss = 0
        total_v_loss = 0
        total_entropy = 0
        n_updates_epoch = 0

        for epoch in range(n_epochs):
            np.random.shuffle(indices)

            for start_idx in range(0, n_samples, batch_size):
                end_idx = min(start_idx + batch_size, n_samples)
                mb_idx = indices[start_idx:end_idx]

                mb_obs = torch.from_numpy(b_obs[mb_idx]).to(device)
                mb_actions = torch.from_numpy(b_actions[mb_idx]).to(device)
                mb_old_lp = torch.from_numpy(b_log_probs[mb_idx]).to(device)
                mb_advantages = torch.from_numpy(b_advantages[mb_idx]).to(device)
                mb_returns = torch.from_numpy(b_returns[mb_idx]).to(device)

                new_lp, entropy, new_values = agent.evaluate_actions(mb_obs, mb_actions)

                # Policy loss (clipped)
                ratio = torch.exp(new_lp - mb_old_lp)
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                v_loss = F.mse_loss(new_values, mb_returns)

                # Entropy bonus
                ent_loss = -entropy.mean()

                loss = pg_loss + vf_coef * v_loss + ent_coef * ent_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                optimizer.step()

                total_pg_loss += pg_loss.item()
                total_v_loss += v_loss.item()
                total_entropy += entropy.mean().item()
                n_updates_epoch += 1

        num_updates += 1

        # ── Logging ──────────────────────────────────────────────────
        elapsed = time.time() - start_time
        sps = global_step / elapsed

        avg_reward = np.mean(episode_rewards) if episode_rewards else 0
        avg_pg = total_pg_loss / max(n_updates_epoch, 1)
        avg_vl = total_v_loss / max(n_updates_epoch, 1)
        avg_ent = total_entropy / max(n_updates_epoch, 1)

        # KL from pretrained
        with torch.no_grad():
            sample_hist = torch.from_numpy(b_obs[:16]).to(device)
            kl = compute_kl(policy, pretrained_frozen, sample_hist)

        print(
            f"Update {num_updates:>5d} | "
            f"Step {global_step:>10,d} | "
            f"Reward: {avg_reward:>7.2f} | "
            f"PG: {avg_pg:.4f} | "
            f"VL: {avg_vl:.4f} | "
            f"Ent: {avg_ent:.3f} | "
            f"KL: {kl:.4f} | "
            f"SPS: {sps:.0f}"
        )

        if use_wandb:
            import wandb
            wandb.log({
                "reward/mean": avg_reward,
                "loss/policy": avg_pg,
                "loss/value": avg_vl,
                "loss/entropy": avg_ent,
                "kl/pretrained": kl,
                "perf/sps": sps,
                "perf/global_step": global_step,
                "objective": nova_reward.current_objective.name,
            }, step=global_step)

        # ── Save checkpoint ──────────────────────────────────────────
        if global_step % save_every < n_steps:
            ckpt_path = output_dir / f"nova_rl_step_{global_step}.pt"
            torch.save({
                "agent_state_dict": agent.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "global_step": global_step,
                "num_updates": num_updates,
            }, ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

    # Final save
    torch.save({
        "agent_state_dict": agent.state_dict(),
        "policy_state_dict": policy.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "global_step": global_step,
    }, output_dir / "nova_rl_final.pt")
    print(f"\nTraining complete! {global_step:,} steps in {(time.time()-start_time)/3600:.1f}h")

    env.close()


# ─── Entry point ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="NOVA Style RL fine-tuning")
    parser.add_argument(
        "--pretrained", type=Path,
        default=Path("checkpoints/pretrain/nova_pretrained_final.pt"),
    )
    parser.add_argument("--discriminator", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/style_rl"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--n-proc", type=int, default=32)
    parser.add_argument(
        "--mode", choices=["rlgym-ppo", "manual"], default="manual",
        help="'rlgym-ppo' uses the community Learner (multi-proc, fast). "
             "'manual' uses our custom PPO loop (full control over rewards)."
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.mode == "rlgym-ppo":
        train_with_rlgym_ppo(
            args.pretrained, args.discriminator, config, args.output_dir, args.n_proc
        )
    else:
        train_manual_ppo(
            args.pretrained, args.discriminator, config, args.output_dir
        )


if __name__ == "__main__":
    main()
