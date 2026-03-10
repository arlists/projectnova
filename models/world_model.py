"""
Learned World Model: predicts next game state from current state + action.

Replaces CPU-bound RocketSim with a GPU-native neural simulator.
Trained on millions of replay frames — learns Rocket League physics.

Input:  state (35,) + action (8,) = 43 floats
Output: next_state (35,) — predicted state one tick later

Also supports multi-step rollouts for "dreaming" — running entire
episodes inside the model on GPU with zero CPU bottleneck.

Architecture: residual MLP with normalization. Simple but effective —
we're predicting physics, not generating images. ~2M params.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class WorldModel(nn.Module):
    """
    Predicts next_state = f(state, action).

    Predicts state DELTA (residual) rather than absolute state,
    since most of the state doesn't change much frame-to-frame.
    This makes learning much easier.
    """

    def __init__(
        self,
        state_dim: int = 35,
        action_dim: int = 8,
        hidden_dim: int = 512,
        num_layers: int = 6,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        input_dim = state_dim + action_dim

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        layers = []
        for _ in range(num_layers):
            layers.append(ResBlock(hidden_dim, dropout))
        self.backbone = nn.Sequential(*layers)

        # Predict state delta
        self.delta_head = nn.Linear(hidden_dim, state_dim)

        # Predict done probability (goal scored, etc.)
        self.done_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # Predict intrinsic reward (how "cool" this transition was)
        self.reward_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # State normalization stats (updated during training)
        self.register_buffer("state_mean", torch.zeros(state_dim))
        self.register_buffer("state_std", torch.ones(state_dim))

    def normalize(self, state: torch.Tensor) -> torch.Tensor:
        return (state - self.state_mean) / (self.state_std + 1e-8)

    def denormalize(self, state: torch.Tensor) -> torch.Tensor:
        return state * (self.state_std + 1e-8) + self.state_mean

    def forward(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict next state, done probability, and reward.

        state:  (B, 35)
        action: (B, 8)

        Returns:
            next_state: (B, 35)
            done_prob:  (B, 1)  — sigmoid probability
            reward:     (B, 1)
        """
        state_norm = self.normalize(state)
        x = torch.cat([state_norm, action], dim=-1)
        x = self.input_proj(x)
        x = self.backbone(x)

        # Predict delta in normalized space, then denormalize
        delta = self.delta_head(x)
        next_state = state + delta * (self.state_std + 1e-8)

        done_prob = torch.sigmoid(self.done_head(x))
        reward = self.reward_head(x)

        return next_state, done_prob, reward

    @torch.no_grad()
    def rollout(
        self,
        initial_state: torch.Tensor,
        policy_fn,
        horizon: int = 150,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Dream: roll out a full episode inside the world model.

        initial_state: (B, 35)
        policy_fn: callable(state_history) -> action (B, 8)
        horizon: number of steps to simulate

        Returns:
            states:  (B, horizon, 35)
            actions: (B, horizon, 8)
            rewards: (B, horizon)
        """
        B = initial_state.shape[0]
        device = initial_state.device

        states = torch.zeros(B, horizon, self.state_dim, device=device)
        actions = torch.zeros(B, horizon, self.action_dim, device=device)
        rewards = torch.zeros(B, horizon, device=device)

        state = initial_state
        states[:, 0] = state

        for t in range(horizon):
            # Get action from policy
            action = policy_fn(state)
            if temperature != 1.0:
                action[:, :5] = action[:, :5] * temperature

            actions[:, t] = action

            # Step world model
            next_state, done_prob, reward = self.forward(state, action)

            rewards[:, t] = reward.squeeze(-1)

            if t < horizon - 1:
                states[:, t + 1] = next_state

            state = next_state

        return states, actions, rewards

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


# ─── Training utilities ─────────────────────────────────────────────

class WorldModelTrainer:
    """
    Trains the world model on replay data.

    Uses consecutive frame pairs: (state_t, action_t) -> state_{t+1}
    """

    def __init__(
        self,
        model: WorldModel,
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        device: str = "cuda",
    ):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

    def compute_normalization_stats(self, states: np.ndarray):
        """Compute and set state normalization from training data."""
        mean = torch.from_numpy(states.mean(axis=0).astype(np.float32))
        std = torch.from_numpy(states.std(axis=0).astype(np.float32))
        std = torch.clamp(std, min=1e-6)
        self.model.state_mean.copy_(mean)
        self.model.state_std.copy_(std)

    def train_step(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        next_states: torch.Tensor,
    ) -> dict:
        """
        Single training step.

        states:      (B, 35) — current state
        actions:     (B, 8)  — action taken
        next_states: (B, 35) — resulting state
        """
        self.model.train()

        pred_next, pred_done, pred_reward = self.model(states, actions)

        # State prediction loss (main objective)
        state_loss = F.mse_loss(pred_next, next_states)

        # Done prediction — detect goal (ball y > 5120)
        actual_done = (torch.abs(next_states[:, 14]) > 5120).float().unsqueeze(-1)
        done_loss = F.binary_cross_entropy(pred_done, actual_done)

        total_loss = state_loss + 0.1 * done_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        return {
            "loss": total_loss.item(),
            "state_loss": state_loss.item(),
            "done_loss": done_loss.item(),
        }


def train_world_model(
    states_path: str,
    actions_path: str,
    output_path: str = "checkpoints/world_model.pt",
    max_steps: int = 200000,
    batch_size: int = 4096,
    lr: float = 3e-4,
    device: str = "cuda",
):
    """
    Train world model from parsed replay data.

    states_path:  path to states.npy (T, 35) — consecutive frames
    actions_path: path to action_chunks.npy or labeled actions
    """
    print("Loading data...")
    all_states = np.load(states_path, mmap_mode="r")
    all_actions = np.load(actions_path, mmap_mode="r")

    # Use consecutive frames as (state, action) -> next_state pairs
    T = min(len(all_states) - 1, len(all_actions))
    print(f"Training pairs: {T:,}")

    model = WorldModel()
    print(f"World model params: {model.param_count():,}")

    trainer = WorldModelTrainer(model, lr=lr, device=device)

    # Compute normalization from a sample
    sample_idx = np.random.choice(T, min(100000, T), replace=False)
    trainer.compute_normalization_stats(np.array(all_states[sample_idx]))

    print(f"\nTraining for {max_steps:,} steps...")
    for step in range(max_steps):
        idx = np.random.randint(0, T, batch_size)

        states = torch.from_numpy(np.array(all_states[idx])).to(device)
        actions = torch.from_numpy(np.array(all_actions[idx])).to(device)
        next_states = torch.from_numpy(np.array(all_states[idx + 1])).to(device)

        info = trainer.train_step(states, actions, next_states)

        if (step + 1) % 5000 == 0:
            print(
                f"  Step {step+1:>7,d}/{max_steps:,} | "
                f"Loss: {info['loss']:.6f} | "
                f"State: {info['state_loss']:.6f} | "
                f"Done: {info['done_loss']:.4f}"
            )

    # Save
    import os
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "state_mean": model.state_mean,
        "state_std": model.state_std,
    }, output_path)
    print(f"\nWorld model saved to {output_path}")

    return model


if __name__ == "__main__":
    model = WorldModel()
    print(f"World Model — {model.param_count():,} parameters")

    B = 8
    state = torch.randn(B, 35)
    action = torch.randn(B, 8)

    next_state, done, reward = model(state, action)
    print(f"Predicted next state: {next_state.shape}")
    print(f"Done prob: {done.squeeze().tolist()}")
    print(f"Reward: {reward.squeeze().tolist()}")

    # Test rollout
    def dummy_policy(s):
        return torch.randn(s.shape[0], 8)

    states, actions, rewards = model.rollout(state, dummy_policy, horizon=50)
    print(f"Dream rollout: states={states.shape}, actions={actions.shape}")
