"""
Style Discriminator: judges "was that play sick?" (0-1)

Auto-labeled from replay data:
  - Positive: aerials, flip resets, ceiling plays, multi-touch combos
  - Negative: ground-only, simple shots, repetitive sequences

Used as a reward signal during RL fine-tuning (Phase 3).
"""

import numpy as np
import torch
import torch.nn as nn


# Auto-labeling thresholds (tuned for Rocket League units)
AERIAL_HEIGHT = 500.0        # car z position indicating aerial
FLIP_RESET_VEL_THRESHOLD = 50.0  # upward vel after being inverted
CEILING_HEIGHT = 2000.0      # near ceiling
HIGH_SPIN_THRESHOLD = 3.0    # angular velocity magnitude
GOAL_Y_THRESHOLD = 5120.0    # ball y near goal line


class StyleDiscriminator(nn.Module):
    """
    Watches a sequence of game states and outputs a "style score" (0-1).

    Input:  (batch, seq_len, state_dim) — ~5 seconds of gameplay
    Output: (batch, 1) — how exciting/stylish was that sequence
    """

    def __init__(
        self,
        state_dim: int = 35,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
        seq_len: int = 150,  # ~5 seconds at 30fps
    ):
        super().__init__()
        self.seq_len = seq_len

        self.state_proj = nn.Linear(state_dim, hidden_dim)
        self.pos_embed = nn.Embedding(seq_len, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state_sequence: torch.Tensor) -> torch.Tensor:
        """
        state_sequence: (B, T, state_dim)
        returns: (B, 1) style score in [0, 1]
        """
        B, T, _ = state_sequence.shape
        positions = torch.arange(T, device=state_sequence.device)

        x = self.state_proj(state_sequence) + self.pos_embed(positions)
        x = self.encoder(x)
        x = x.mean(dim=1)  # pool across time

        return torch.sigmoid(self.head(x))


# ─── Auto-labeling ──────────────────────────────────────────────────

def compute_style_features(states: np.ndarray) -> dict:
    """
    Compute style features from a state sequence.

    states: (T, 35) game state array

    Returns dict of features used for auto-labeling.
    """
    player_pos = states[:, 0:3]
    player_vel = states[:, 3:6]
    player_rot = states[:, 6:9]
    player_angvel = states[:, 9:12]
    ball_pos = states[:, 13:16]
    ball_vel = states[:, 16:19]

    # Heights
    car_height = player_pos[:, 2]
    ball_height = ball_pos[:, 2]

    # Aerial time (car above threshold)
    aerial_frames = np.sum(car_height > AERIAL_HEIGHT)
    aerial_ratio = aerial_frames / len(states)

    # Max height reached
    max_height = np.max(car_height)

    # Ceiling proximity
    ceiling_frames = np.sum(car_height > CEILING_HEIGHT)

    # Angular velocity (spinning)
    angvel_mag = np.linalg.norm(player_angvel, axis=1)
    max_spin = np.max(angvel_mag)
    avg_spin = np.mean(angvel_mag)
    high_spin_frames = np.sum(angvel_mag > HIGH_SPIN_THRESHOLD)

    # Ball-car distance (close = controlling)
    ball_car_dist = np.linalg.norm(ball_pos - player_pos, axis=1)
    close_frames = np.sum(ball_car_dist < 300)

    # Touches: approximate by sudden ball velocity changes
    ball_vel_changes = np.linalg.norm(np.diff(ball_vel, axis=0), axis=1)
    touches = np.sum(ball_vel_changes > 500)

    # Ball speed at potential goal (ball near y = ±5120)
    near_goal = np.abs(ball_pos[:, 1]) > GOAL_Y_THRESHOLD * 0.9
    goal_speed = np.max(np.linalg.norm(ball_vel[near_goal], axis=1)) if np.any(near_goal) else 0

    # Inverted car (potential flip reset): pitch close to pi or -pi
    car_pitch = player_rot[:, 0]
    inverted_frames = np.sum(np.abs(np.abs(car_pitch) - np.pi) < 0.5)

    return {
        "aerial_ratio": aerial_ratio,
        "max_height": max_height,
        "ceiling_frames": ceiling_frames,
        "max_spin": max_spin,
        "avg_spin": avg_spin,
        "high_spin_frames": high_spin_frames,
        "close_control_frames": close_frames,
        "touches": touches,
        "goal_speed": goal_speed,
        "inverted_frames": inverted_frames,
        "total_frames": len(states),
    }


def auto_label_sequence(features: dict) -> float:
    """
    Score a gameplay sequence 0.0 (boring) to 1.0 (sick) based on features.

    Uses a simple weighted heuristic. The discriminator will learn a more
    nuanced version from these labels.
    """
    score = 0.0

    # Aerial play is exciting
    score += min(features["aerial_ratio"] * 3.0, 1.0) * 0.25

    # High altitude = impressive
    score += min(features["max_height"] / 2500.0, 1.0) * 0.15

    # Ceiling plays
    if features["ceiling_frames"] > 5:
        score += 0.15

    # Spinning (car control)
    score += min(features["avg_spin"] / 5.0, 1.0) * 0.1

    # Multiple touches (combo play)
    score += min(features["touches"] / 5.0, 1.0) * 0.15

    # Close ball control in air (dribble/carry)
    if features["aerial_ratio"] > 0.2 and features["close_control_frames"] > 20:
        score += 0.1

    # Flip reset indicator
    if features["inverted_frames"] > 3 and features["aerial_ratio"] > 0.1:
        score += 0.1

    return min(score, 1.0)


def create_discriminator_dataset(
    states: np.ndarray,
    replay_boundaries: list[dict],
    seq_len: int = 150,
    stride: int = 30,  # sample every 1 second
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create auto-labeled dataset for training the style discriminator.

    Returns:
        sequences: (N, seq_len, state_dim)
        labels: (N,) float in [0, 1]
    """
    sequences = []
    labels = []

    for boundary in replay_boundaries:
        start = boundary["start"]
        end = boundary["end"]

        for t in range(start, end - seq_len, stride):
            seq = states[t : t + seq_len]
            if np.any(~np.isfinite(seq)):
                continue

            features = compute_style_features(seq)
            label = auto_label_sequence(features)

            sequences.append(seq)
            labels.append(label)

    return np.array(sequences, dtype=np.float32), np.array(labels, dtype=np.float32)


def train_discriminator(
    model: StyleDiscriminator,
    sequences: np.ndarray,
    labels: np.ndarray,
    epochs: int = 10,
    batch_size: int = 1024,
    lr: float = 3e-4,
    device: str = "cuda",
) -> StyleDiscriminator:
    """Train the style discriminator on auto-labeled data."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(sequences),
        torch.from_numpy(labels),
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True
    )

    model.train()
    for epoch in range(epochs):
        total_loss = 0
        n_batches = 0

        for seq_batch, label_batch in loader:
            seq_batch = seq_batch.to(device)
            label_batch = label_batch.to(device).unsqueeze(1)

            pred = model(seq_batch)
            loss = nn.functional.mse_loss(pred, label_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        print(f"Discriminator Epoch {epoch+1}/{epochs} — Loss: {avg_loss:.4f}")

    return model
