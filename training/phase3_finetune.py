"""
Phase 3: Offline Style Fine-tuning + Dream RL.

Two complementary approaches that both run on GPU — no CPU bottleneck:

A) OFFLINE STYLE FINE-TUNING (Reward-Weighted Regression)
   - Sample action sequences from pretrained diffusion policy
   - Score them with style discriminator + novelty + objectives
   - Fine-tune on the highest-scored samples
   - Like RLHF for language models — no environment needed
   - Makes the bot STYLISH

B) DREAM RL (PPO inside learned world model)
   - Roll out episodes inside the neural world model (pure GPU)
   - PPO updates from dreamed experience
   - Teaches the bot to actually LAND tricks (physics awareness)
   - Makes tricks CONNECT

Together: A makes it creative, B makes it competent. ~2-3 hours on A100.

Usage:
    python -m training.phase3_finetune
    python -m training.phase3_finetune --pretrained checkpoints/pretrain/nova_pretrained_final.pt
"""

from __future__ import annotations

import argparse
import copy
import os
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
from models.world_model import WorldModel
from training.rewards import (
    NovaReward, NoveltyArchive, compute_objective_score,
    sample_objective, detect_goal, DETECTORS,
)


# ─── Part A: Offline Style Fine-tuning ──────────────────────────────

class OfflineStyleTrainer:
    """
    Reward-Weighted Regression: sample from policy, score, train on best.

    This is the "RLHF for freestyle" approach:
    1. Given a state from replay data, sample K action sequences
    2. Score each with style/novelty/objective rewards
    3. Weight training loss by reward — high-reward samples dominate
    4. Policy learns to generate stylish actions without any env
    """

    def __init__(
        self,
        policy: NovaPolicy,
        style_model: StyleDiscriminator,
        world_model: WorldModel,
        pretrained_frozen: NovaPolicy,
        num_candidates: int = 8,
        temperature: float = 0.7,
        style_weight: float = 2.0,
        novelty_weight: float = 3.0,
        objective_weight: float = 1.0,
        kl_weight: float = 0.1,
        device: str = "cuda",
    ):
        self.policy = policy
        self.style_model = style_model.to(device).eval()
        self.world_model = world_model.to(device).eval()
        self.pretrained_frozen = pretrained_frozen
        self.num_candidates = num_candidates
        self.temperature = temperature
        self.device = device

        # Reward weights
        self.style_weight = style_weight
        self.novelty_weight = novelty_weight
        self.objective_weight = objective_weight
        self.kl_weight = kl_weight

        # Novelty tracking
        self.novelty_archive = NoveltyArchive(capacity=10000)

    @torch.no_grad()
    def score_candidates(
        self,
        state_history: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        """
        Score K candidate action sequences.

        state_history: (B, history_frames, 35)
        candidates:    (B, K, chunk_size, 8)

        Returns: (B, K) reward scores
        """
        B, K, T, A = candidates.shape
        scores = torch.zeros(B, K, device=self.device)

        current_state = state_history[:, -1, :]  # (B, 35)

        for k in range(K):
            action_seq = candidates[:, k]  # (B, T, 8)

            # Simulate forward using world model to get state trajectory
            trajectory = self._simulate_trajectory(current_state, action_seq)
            # trajectory: (B, T, 35)

            for b in range(B):
                traj_np = trajectory[b].cpu().numpy()

                # Style score
                if len(traj_np) >= 10:
                    traj_for_style = traj_np
                    # Pad to 150 if needed
                    if len(traj_for_style) < 150:
                        pad = np.zeros((150 - len(traj_for_style), 35), dtype=np.float32)
                        traj_for_style = np.concatenate([traj_for_style, pad])
                    style_input = torch.from_numpy(traj_for_style[:150]).unsqueeze(0).to(self.device)
                    style_score = self.style_model(style_input).item()
                else:
                    style_score = 0.0

                # Novelty score
                novelty_score = self.novelty_archive.compute_novelty(traj_np)

                # Objective score
                objective = sample_objective()
                obj_score = compute_objective_score(traj_np, objective)

                # Goal bonus
                goal_score = detect_goal(traj_np)

                total = (
                    self.style_weight * style_score
                    + self.novelty_weight * novelty_score
                    + self.objective_weight * obj_score
                    + goal_score
                )
                scores[b, k] = total

        return scores

    @torch.no_grad()
    def _simulate_trajectory(
        self, state: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """
        Use world model to simulate trajectory from actions.

        state:   (B, 35)
        actions: (B, T, 8)

        Returns: (B, T, 35) predicted states
        """
        B, T, _ = actions.shape
        trajectory = torch.zeros(B, T, self.world_model.state_dim, device=self.device)

        current = state
        for t in range(T):
            trajectory[:, t] = current
            next_state, _, _ = self.world_model(current, actions[:, t])
            current = next_state

        return trajectory

    def train_step(
        self,
        state_history: torch.Tensor,
        action_chunks: torch.Tensor,
        optimizer: torch.optim.Optimizer,
    ) -> dict:
        """
        One step of reward-weighted regression.

        state_history: (B, history_frames, 35) — from replay data
        action_chunks: (B, chunk_size, 8) — original human actions
        """
        B = state_history.shape[0]
        self.policy.train()

        # 1. Sample K candidates from current policy
        candidates = []
        for _ in range(self.num_candidates):
            sampled = self.policy.sample(state_history)  # (B, chunk_size, 8)
            candidates.append(sampled)
        candidates = torch.stack(candidates, dim=1)  # (B, K, chunk_size, 8)

        # 2. Also include the original human action as a candidate
        all_candidates = torch.cat([
            candidates,
            action_chunks.unsqueeze(1),  # (B, 1, chunk_size, 8)
        ], dim=1)  # (B, K+1, chunk_size, 8)

        # 3. Score all candidates
        scores = self.score_candidates(state_history, all_candidates)  # (B, K+1)

        # 4. Convert scores to weights via softmax
        weights = F.softmax(scores / self.temperature, dim=-1)  # (B, K+1)

        # 5. Select best candidate per batch element
        best_idx = scores.argmax(dim=-1)  # (B,)
        best_actions = all_candidates[
            torch.arange(B, device=self.device), best_idx
        ]  # (B, chunk_size, 8)

        # 6. Also compute weighted mixture target
        # Reshape for weighted sum: (B, K+1, 1, 1) * (B, K+1, chunk_size, 8)
        weighted_target = (
            weights.unsqueeze(-1).unsqueeze(-1) * all_candidates
        ).sum(dim=1)  # (B, chunk_size, 8)

        # 7. Train: minimize loss on best actions (reward-weighted)
        # Use mix of best-of-N and weighted regression
        loss_best = self.policy.compute_loss(state_history, best_actions)
        loss_weighted = self.policy.compute_loss(state_history, weighted_target)

        # KL penalty: don't drift too far from pretrained
        with torch.no_grad():
            pretrained_sample = self.pretrained_frozen.sample(state_history)
        kl_loss = F.mse_loss(
            self.policy.sample(state_history)[:, :, :5],
            pretrained_sample[:, :, :5],
        )

        total_loss = 0.5 * loss_best + 0.5 * loss_weighted + self.kl_weight * kl_loss

        optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        optimizer.step()

        # Update novelty archive with best trajectories
        with torch.no_grad():
            best_traj = self._simulate_trajectory(
                state_history[:, -1, :], best_actions
            )
            for b in range(min(B, 4)):  # don't flood archive
                self.novelty_archive.add(best_traj[b].cpu().numpy())

        return {
            "loss": total_loss.item(),
            "loss_best": loss_best.item(),
            "loss_weighted": loss_weighted.item(),
            "kl_loss": kl_loss.item(),
            "mean_score": scores.mean().item(),
            "best_score": scores.max(dim=-1).values.mean().item(),
        }


# ─── Part B: Dream RL (PPO inside world model) ─────────────────────

class DreamPPOAgent(nn.Module):
    """
    PPO agent that trains inside the learned world model.

    Same as the regular PPOAgent but designed for dreamed rollouts.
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

    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        """state: (B, history_frames, 35) or (B, 35)"""
        if state.dim() == 2:
            state = state.unsqueeze(1).expand(-1, 32, -1)
        embed = self.policy.state_encoder(state)
        return self.value_head(embed).squeeze(-1)

    def get_action_and_value(
        self, state_history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if state_history.dim() == 2:
            state_history = state_history.unsqueeze(1).expand(-1, 32, -1)

        embed = self.policy.state_encoder(state_history)

        with torch.no_grad():
            mean_action = self.policy.sample(state_history)[:, 0, :]

        continuous_mean = mean_action[:, :5]
        std = self.log_std.exp().expand_as(continuous_mean)
        cont_dist = Normal(continuous_mean, std)
        continuous = torch.tanh(cont_dist.rsample())

        binary_logits = mean_action[:, 5:]
        bin_dist = Bernoulli(logits=binary_logits * 5.0)
        binary = bin_dist.sample()

        action = torch.cat([continuous, binary], dim=-1)

        log_prob = (
            cont_dist.log_prob(torch.atanh(continuous.clamp(-0.999, 0.999))).sum(-1)
            + bin_dist.log_prob(binary).sum(-1)
        )
        entropy = cont_dist.entropy().sum(-1) + bin_dist.entropy().sum(-1)
        value = self.value_head(embed).squeeze(-1)

        return action, log_prob, entropy, value


class DreamRL:
    """
    PPO training inside the learned world model.

    Instead of stepping RocketSim (CPU), we step the neural world model (GPU).
    Massively parallel: simulate 256+ episodes simultaneously.
    """

    def __init__(
        self,
        agent: DreamPPOAgent,
        world_model: WorldModel,
        style_model: StyleDiscriminator,
        novelty_archive: NoveltyArchive,
        # PPO
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        # Dream
        dream_batch: int = 256,
        dream_horizon: int = 150,
        device: str = "cuda",
    ):
        self.agent = agent.to(device)
        self.world_model = world_model.to(device).eval()
        self.style_model = style_model.to(device).eval()
        self.novelty_archive = novelty_archive
        self.device = device

        self.optimizer = torch.optim.Adam(agent.parameters(), lr=lr)

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.dream_batch = dream_batch
        self.dream_horizon = dream_horizon

    @torch.no_grad()
    def collect_dream_rollout(
        self, initial_states: torch.Tensor
    ) -> dict:
        """
        Run episodes inside the world model.

        initial_states: (B, 35) — sampled from replay data

        Returns dict with rollout tensors.
        """
        B = initial_states.shape[0]
        H = self.dream_horizon

        states = torch.zeros(B, H, 35, device=self.device)
        actions = torch.zeros(B, H, 8, device=self.device)
        log_probs = torch.zeros(B, H, device=self.device)
        values = torch.zeros(B, H, device=self.device)
        rewards = torch.zeros(B, H, device=self.device)
        dones = torch.zeros(B, H, device=self.device)

        state = initial_states
        # Build fake history by repeating initial state
        history = state.unsqueeze(1).expand(-1, 32, -1)

        self.agent.eval()
        for t in range(H):
            states[:, t] = state
            action, log_prob, _, value = self.agent.get_action_and_value(history)
            actions[:, t] = action
            log_probs[:, t] = log_prob
            values[:, t] = value

            # Step world model
            next_state, done_prob, model_reward = self.world_model(state, action)

            # Compute style-aware reward for this step
            rewards[:, t] = model_reward.squeeze(-1)
            dones[:, t] = (done_prob.squeeze(-1) > 0.5).float()

            state = next_state
            # Update history (shift and append)
            history = torch.cat([history[:, 1:, :], state.unsqueeze(1)], dim=1)

        # Compute episode-level style rewards and add to per-step rewards
        style_bonus = self._compute_style_rewards(states)
        rewards += style_bonus

        # Last value for GAE
        last_value = self.agent.get_value(history)

        return {
            "states": states,
            "actions": actions,
            "log_probs": log_probs,
            "values": values,
            "rewards": rewards,
            "dones": dones,
            "last_value": last_value,
        }

    @torch.no_grad()
    def _compute_style_rewards(self, trajectories: torch.Tensor) -> torch.Tensor:
        """
        Compute per-step style bonus from full episode trajectories.
        Distributes episode-level rewards across steps.

        trajectories: (B, H, 35)
        Returns: (B, H) per-step bonus
        """
        B, H, _ = trajectories.shape
        bonus = torch.zeros(B, H, device=self.device)

        for b in range(B):
            traj_np = trajectories[b].cpu().numpy()

            # Pad to 150 for style model
            if H < 150:
                pad = np.zeros((150 - H, 35), dtype=np.float32)
                traj_padded = np.concatenate([traj_np, pad])
            else:
                traj_padded = traj_np[:150]

            # Style score
            style_input = torch.from_numpy(traj_padded).unsqueeze(0).to(self.device)
            style_score = self.style_model(style_input).item()

            # Novelty
            novelty = self.novelty_archive.compute_novelty(traj_np)

            # Objective
            objective = sample_objective()
            obj_score = compute_objective_score(traj_np, objective)

            # Total episode bonus, distributed across steps
            episode_bonus = 2.0 * style_score + 3.0 * novelty + obj_score
            bonus[b] = episode_bonus / H

            # Update archive
            self.novelty_archive.add(traj_np)

        return bonus

    def ppo_update(self, rollout: dict, n_epochs: int = 4, batch_size: int = 2048) -> dict:
        """Run PPO update on dreamed rollout."""
        B, H = rollout["rewards"].shape

        # Compute GAE
        advantages, returns = self._compute_gae(
            rollout["rewards"], rollout["values"],
            rollout["dones"], rollout["last_value"]
        )

        # Flatten (B, H) -> (B*H,)
        flat_states = rollout["states"].reshape(-1, 35)
        flat_actions = rollout["actions"].reshape(-1, 8)
        flat_log_probs = rollout["log_probs"].reshape(-1)
        flat_advantages = advantages.reshape(-1)
        flat_returns = returns.reshape(-1)

        # Normalize advantages
        flat_advantages = (flat_advantages - flat_advantages.mean()) / (flat_advantages.std() + 1e-8)

        N = len(flat_states)
        total_pg_loss = 0
        total_v_loss = 0
        total_entropy = 0
        n_updates = 0

        self.agent.train()
        for _ in range(n_epochs):
            indices = torch.randperm(N, device=self.device)
            for start in range(0, N, batch_size):
                idx = indices[start:start + batch_size]

                mb_states = flat_states[idx]
                mb_actions = flat_actions[idx]
                mb_old_lp = flat_log_probs[idx]
                mb_adv = flat_advantages[idx]
                mb_ret = flat_returns[idx]

                # Evaluate
                # Build fake history from single state
                mb_hist = mb_states.unsqueeze(1).expand(-1, 32, -1)
                embed = self.agent.policy.state_encoder(mb_hist)

                with torch.no_grad():
                    mean_action = self.agent.policy.sample(mb_hist)[:, 0, :]

                cont_mean = mean_action[:, :5]
                std = self.agent.log_std.exp().expand_as(cont_mean)
                cont_dist = Normal(cont_mean, std)
                bin_dist = Bernoulli(logits=mean_action[:, 5:] * 5.0)

                new_lp = (
                    cont_dist.log_prob(torch.atanh(mb_actions[:, :5].clamp(-0.999, 0.999))).sum(-1)
                    + bin_dist.log_prob(mb_actions[:, 5:]).sum(-1)
                )
                entropy = cont_dist.entropy().sum(-1) + bin_dist.entropy().sum(-1)
                new_value = self.agent.value_head(embed).squeeze(-1)

                # PPO losses
                ratio = torch.exp(new_lp - mb_old_lp)
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range)
                pg_loss = torch.max(pg1, pg2).mean()

                v_loss = F.mse_loss(new_value, mb_ret)
                ent_loss = -entropy.mean()

                loss = pg_loss + self.vf_coef * v_loss + self.ent_coef * ent_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), 0.5)
                self.optimizer.step()

                total_pg_loss += pg_loss.item()
                total_v_loss += v_loss.item()
                total_entropy += entropy.mean().item()
                n_updates += 1

        return {
            "pg_loss": total_pg_loss / max(n_updates, 1),
            "v_loss": total_v_loss / max(n_updates, 1),
            "entropy": total_entropy / max(n_updates, 1),
            "mean_reward": rollout["rewards"].mean().item(),
            "mean_advantage": advantages.mean().item(),
        }

    def _compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        last_value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """GAE computation on GPU."""
        B, H = rewards.shape
        advantages = torch.zeros_like(rewards)
        gae = torch.zeros(B, device=self.device)

        next_value = last_value
        for t in reversed(range(H)):
            mask = 1.0 - dones[:, t]
            delta = rewards[:, t] + self.gamma * next_value * mask - values[:, t]
            gae = delta + self.gamma * self.gae_lambda * mask * gae
            advantages[:, t] = gae
            next_value = values[:, t]

        returns = advantages + values
        return advantages, returns


# ─── Combined Phase 3 Training ──────────────────────────────────────

def train_phase3(
    pretrained_path: Path,
    world_model_path: Path,
    discriminator_path: Path = None,
    config_path: Path = Path("configs/default.yaml"),
    output_dir: Path = Path("checkpoints/phase3"),
    replay_states_path: Path = Path("data/parsed/states.npy"),
    replay_actions_path: Path = Path("data/labeled/action_chunks.npy"),
    max_steps: int = 50000,
    device: str = "cuda",
):
    """
    Combined Phase 3: alternating offline style + dream RL.

    Schedule:
    - Steps 1-20K:    70% offline style, 30% dream RL (build creativity first)
    - Steps 20K-40K:  50/50 (balance style and competence)
    - Steps 40K-50K:  30% offline, 70% dream RL (polish execution)
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    rl_config = config.get("style_rl", {})
    policy_config = config.get("policy", {})
    data_config = config.get("data", {})

    # ─── Load models ──────────────────────────────────────────────
    print("Loading models...")

    # Policy
    full_config = {**policy_config, "data": data_config}
    policy = build_nova_policy(full_config)
    ckpt = torch.load(pretrained_path, map_location=device)
    if "model_state_dict" in ckpt:
        policy.load_state_dict(ckpt["model_state_dict"])
    elif "policy_state_dict" in ckpt:
        policy.load_state_dict(ckpt["policy_state_dict"])
    policy = policy.to(device)
    print(f"  Policy: {policy.param_count():,} params")

    # Frozen copy for KL
    pretrained_frozen = copy.deepcopy(policy).eval()
    for p in pretrained_frozen.parameters():
        p.requires_grad = False

    # World model
    world_model = WorldModel().to(device)
    wm_ckpt = torch.load(world_model_path, map_location=device)
    world_model.load_state_dict(wm_ckpt["model_state_dict"])
    world_model.eval()
    print(f"  World model: {world_model.param_count():,} params")

    # Style discriminator
    style_model = StyleDiscriminator().to(device)
    if discriminator_path and Path(discriminator_path).exists():
        style_model.load_state_dict(torch.load(discriminator_path, map_location=device))
    style_model.eval()

    # ─── Load replay data for offline training ────────────────────
    print("Loading replay data...")
    all_states = np.load(replay_states_path, mmap_mode="r")
    all_actions = np.load(replay_actions_path, mmap_mode="r")
    num_samples = min(len(all_states), len(all_actions))
    history_frames = data_config.get("history_frames", 32)
    chunk_size = data_config.get("chunk_size", 16)
    print(f"  Replay data: {num_samples:,} frames")

    # ─── Setup trainers ──────────────────────────────────────────
    reward_weights = rl_config.get("rewards", {})
    novelty_archive = NoveltyArchive(capacity=10000)

    # Part A: Offline style trainer
    offline_trainer = OfflineStyleTrainer(
        policy=policy,
        style_model=style_model,
        world_model=world_model,
        pretrained_frozen=pretrained_frozen,
        num_candidates=8,
        style_weight=reward_weights.get("style_weight", 2.0),
        novelty_weight=reward_weights.get("novelty_weight", 3.0),
        objective_weight=reward_weights.get("objective_weight", 1.0),
        kl_weight=reward_weights.get("kl_penalty_weight", 0.1),
        device=device,
    )
    offline_optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4, weight_decay=0.01)

    # Part B: Dream RL
    dream_agent = DreamPPOAgent(policy).to(device)
    dream_rl = DreamRL(
        agent=dream_agent,
        world_model=world_model,
        style_model=style_model,
        novelty_archive=novelty_archive,
        dream_batch=256,
        dream_horizon=150,
        device=device,
    )

    # Wandb
    use_wandb = False
    try:
        import wandb
        wandb.init(project="nova-phase3", config=rl_config)
        use_wandb = True
    except ImportError:
        pass

    # ─── Training loop ────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Phase 3: Offline Style + Dream RL")
    print(f"  Max steps: {max_steps:,}")
    print(f"  Device: {device}")
    print(f"{'='*60}\n")

    start_time = time.time()

    for step in range(max_steps):
        # Adaptive schedule
        progress = step / max_steps
        if progress < 0.4:
            offline_prob = 0.7
        elif progress < 0.8:
            offline_prob = 0.5
        else:
            offline_prob = 0.3

        do_offline = np.random.random() < offline_prob

        if do_offline:
            # ── Part A: Offline style step ────────────────────────
            # Sample random state histories from replay data
            batch_size = 32
            valid_start = history_frames + chunk_size
            idx = np.random.randint(valid_start, num_samples - chunk_size, batch_size)

            # Build state histories
            histories = np.zeros((batch_size, history_frames, 35), dtype=np.float32)
            chunks = np.zeros((batch_size, chunk_size, 8), dtype=np.float32)
            for i, start_idx in enumerate(idx):
                h_start = start_idx - history_frames
                histories[i] = all_states[h_start:start_idx]
                # Action chunks need reshaping — they might be flat
                raw_actions = all_actions[start_idx:start_idx + chunk_size]
                if raw_actions.ndim == 1:
                    chunks[i] = raw_actions.reshape(chunk_size, -1)[:, :8]
                else:
                    chunks[i] = raw_actions[:, :8]

            hist_tensor = torch.from_numpy(histories).to(device)
            chunk_tensor = torch.from_numpy(chunks).to(device)

            info = offline_trainer.train_step(hist_tensor, chunk_tensor, offline_optimizer)
            mode = "OFFLINE"

        else:
            # ── Part B: Dream RL step ─────────────────────────────
            # Sample initial states from replay data
            idx = np.random.randint(0, num_samples, 256)
            initial_states = torch.from_numpy(
                np.array(all_states[idx])
            ).to(device)

            rollout = dream_rl.collect_dream_rollout(initial_states)
            info = dream_rl.ppo_update(rollout, n_epochs=2, batch_size=2048)
            mode = "DREAM"

        # ── Logging ───────────────────────────────────────────────
        if (step + 1) % 100 == 0:
            elapsed = time.time() - start_time
            sps = (step + 1) / elapsed

            if mode == "OFFLINE":
                print(
                    f"Step {step+1:>6,d}/{max_steps:,} [{mode:>7s}] | "
                    f"Loss: {info['loss']:.4f} | "
                    f"Score: {info['best_score']:.3f} | "
                    f"KL: {info['kl_loss']:.4f} | "
                    f"SPS: {sps:.1f}"
                )
            else:
                print(
                    f"Step {step+1:>6,d}/{max_steps:,} [{mode:>7s}] | "
                    f"PG: {info['pg_loss']:.4f} | "
                    f"VL: {info['v_loss']:.4f} | "
                    f"Reward: {info['mean_reward']:.3f} | "
                    f"SPS: {sps:.1f}"
                )

            if use_wandb:
                import wandb
                log_data = {"step": step, "mode": mode, "sps": sps}
                log_data.update({f"{mode.lower()}/{k}": v for k, v in info.items()})
                wandb.log(log_data, step=step)

        # ── Save checkpoint ───────────────────────────────────────
        if (step + 1) % 10000 == 0:
            ckpt_path = output_dir / f"nova_phase3_step_{step+1}.pt"
            torch.save({
                "policy_state_dict": policy.state_dict(),
                "dream_agent_state_dict": dream_agent.state_dict(),
                "step": step + 1,
            }, ckpt_path)
            print(f"  Saved: {ckpt_path}")

    # ─── Final save ───────────────────────────────────────────────
    final_path = output_dir / "nova_phase3_final.pt"
    torch.save({
        "policy_state_dict": policy.state_dict(),
        "dream_agent_state_dict": dream_agent.state_dict(),
        "step": max_steps,
    }, final_path)

    elapsed = time.time() - start_time
    print(f"\nPhase 3 complete! {max_steps:,} steps in {elapsed/3600:.1f}h")
    print(f"Saved to {final_path}")


# ─── Entry point ─────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="NOVA Phase 3: Offline Style + Dream RL")
    parser.add_argument(
        "--pretrained", type=Path,
        default=Path("checkpoints/pretrain/nova_pretrained_final.pt"),
    )
    parser.add_argument(
        "--world-model", type=Path,
        default=Path("checkpoints/world_model.pt"),
    )
    parser.add_argument("--discriminator", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/phase3"))
    parser.add_argument("--states", type=Path, default=Path("data/parsed/states.npy"))
    parser.add_argument("--actions", type=Path, default=Path("data/labeled/action_chunks.npy"))
    parser.add_argument("--max-steps", type=int, default=50000)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    train_phase3(
        pretrained_path=args.pretrained,
        world_model_path=args.world_model,
        discriminator_path=args.discriminator,
        config_path=args.config,
        output_dir=args.output_dir,
        replay_states_path=args.states,
        replay_actions_path=args.actions,
        max_steps=args.max_steps,
        device=device,
    )


if __name__ == "__main__":
    main()
