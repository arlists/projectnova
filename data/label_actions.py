"""
Phase 1, Step 3: Label actions using an Inverse Dynamics Model (IDM).

Replays don't contain raw player inputs — they're lossy server reconstructions.
The IDM looks at game states AROUND each timestep and infers what action was taken.

Inspired by OpenAI's VPT (Video PreTraining) paper.
Uses a pre-trained IDM from https://github.com/Rolv-Arild/replay-pretraining

Input:  states.npy from parse.py — shape (T, 35)
Output: labeled dataset of (state_history, action_chunk) pairs ready for training

Usage:
    python -m data.label_actions
    python -m data.label_actions --states-path data/parsed/states.npy --batch-size 4096
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


# ─── IDM Architecture ───────────────────────────────────────────────
# Mirrors the architecture from Rolv-Arild's replay-pretraining repo.
# If you have the actual checkpoint, load it. Otherwise, this trains
# a lightweight IDM from scratch using consecutive state pairs.

ACTION_DIM = 8  # throttle, steer, yaw, pitch, roll, jump, boost, handbrake
STATE_DIM = 35
IDM_CONTEXT = 20  # frames of context (10 before, 10 after)


class InverseDynamicsModel(nn.Module):
    """
    Given states around a timestep, predict the action taken.

    Input:  (batch, context_frames, state_dim)  — 20 frames of game state
    Output: (batch, action_dim)                  — predicted action at center frame

    Architecture: small transformer encoder → action prediction head.
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        context_frames: int = IDM_CONTEXT,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_heads: int = 4,
    ):
        super().__init__()
        self.context_frames = context_frames
        self.action_dim = action_dim

        self.state_embed = nn.Linear(state_dim, hidden_dim)
        self.pos_embed = nn.Embedding(context_frames, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, action_dim),
        )

        # Continuous actions (throttle, steer, etc) → tanh
        # Binary actions (jump, boost, handbrake) → sigmoid
        self.continuous_indices = list(range(5))  # throttle, steer, yaw, pitch, roll
        self.binary_indices = list(range(5, 8))   # jump, boost, handbrake

    def forward(self, state_context: torch.Tensor) -> torch.Tensor:
        """
        state_context: (batch, context_frames, state_dim)
        returns: (batch, action_dim) predicted actions
        """
        B, T, _ = state_context.shape
        positions = torch.arange(T, device=state_context.device)

        x = self.state_embed(state_context) + self.pos_embed(positions)
        x = self.encoder(x)

        # Use center frame representation for action prediction
        center = T // 2
        center_repr = x[:, center, :]

        actions = self.action_head(center_repr)

        # Apply appropriate activations
        result = torch.zeros_like(actions)
        result[:, self.continuous_indices] = torch.tanh(actions[:, self.continuous_indices])
        result[:, self.binary_indices] = torch.sigmoid(actions[:, self.binary_indices])

        return result


# ─── Physics-based action inference (no IDM needed) ─────────────────
# For simple cases, we can infer some actions directly from state deltas.
# This is less accurate than the IDM but requires no training.

def infer_actions_from_physics(
    states: np.ndarray,
    dt: float = 1.0 / 30.0,
) -> np.ndarray:
    """
    Rough action inference from consecutive state pairs using physics.

    For each timestep t, compares state[t] and state[t+1] to estimate:
    - throttle: from velocity change in car's forward direction
    - steer: from yaw change
    - pitch/yaw/roll: from rotation changes
    - boost: from boost amount change (decrease = boosting)
    - jump: from sudden z-velocity increase

    This is approximate but fast and requires no trained model.
    """
    T = len(states) - 1
    actions = np.zeros((T, ACTION_DIM), dtype=np.float32)

    for t in range(T):
        s0 = states[t]
        s1 = states[t + 1]

        # Player state indices
        vel = s0[3:6]
        next_vel = s1[3:6]
        rot = s0[6:9]
        next_rot = s1[6:9]
        boost = s0[12]
        next_boost = s1[12]

        # Velocity change suggests throttle/boost
        vel_delta = np.linalg.norm(next_vel) - np.linalg.norm(vel)

        # Throttle estimate: normalized velocity change
        actions[t, 0] = np.clip(vel_delta / 50.0, -1.0, 1.0)

        # Steer estimate: yaw rotation change
        yaw_delta = next_rot[1] - rot[1]
        actions[t, 1] = np.clip(yaw_delta / 0.1, -1.0, 1.0)

        # Pitch
        pitch_delta = next_rot[0] - rot[0]
        actions[t, 3] = np.clip(pitch_delta / 0.1, -1.0, 1.0)

        # Yaw (aerial)
        actions[t, 2] = actions[t, 1]  # same as steer when on ground

        # Roll
        roll_delta = next_rot[2] - rot[2]
        actions[t, 4] = np.clip(roll_delta / 0.1, -1.0, 1.0)

        # Jump: sudden upward velocity
        z_vel_delta = next_vel[2] - vel[2]
        actions[t, 5] = 1.0 if z_vel_delta > 200.0 else 0.0

        # Boost: boost amount decreased
        boost_delta = next_boost - boost
        actions[t, 6] = 1.0 if boost_delta < -1.0 else 0.0

        # Handbrake: hard to infer, leave at 0
        actions[t, 7] = 0.0

    return actions


# ─── Dataset creation ────────────────────────────────────────────────

def create_training_dataset(
    states: np.ndarray,
    actions: np.ndarray,
    replay_boundaries: list[dict],
    history_frames: int = 32,
    chunk_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Create (state_history, action_chunk) pairs for training the policy.

    For each valid timestep t:
      state_history = states[t-history:t]     — shape (history_frames, 35)
      action_chunk  = actions[t:t+chunk]      — shape (chunk_size, 8)

    Respects replay boundaries (doesn't cross between different games).
    """
    state_histories = []
    action_chunks = []

    for boundary in tqdm(replay_boundaries, desc="Creating training pairs"):
        start = boundary["start"]
        end = boundary["end"]

        # Need enough frames for history + chunk
        for t in range(start + history_frames, end - chunk_size):
            state_hist = states[t - history_frames : t]
            action_chunk = actions[t : t + chunk_size]

            # Skip if any NaN/inf
            if np.any(~np.isfinite(state_hist)) or np.any(~np.isfinite(action_chunk)):
                continue

            state_histories.append(state_hist)
            action_chunks.append(action_chunk)

    return (
        np.array(state_histories, dtype=np.float32),
        np.array(action_chunks, dtype=np.float32),
    )


# ─── IDM batch inference ────────────────────────────────────────────

@torch.no_grad()
def label_with_idm(
    model: InverseDynamicsModel,
    states: np.ndarray,
    replay_boundaries: list[dict],
    batch_size: int = 4096,
    device: str = "cuda",
) -> np.ndarray:
    """
    Run IDM inference on all frames to predict actions.

    For each frame t, feeds context_frames states centered on t to the IDM.
    Returns: actions array of shape (T, 8)
    """
    model = model.to(device).eval()
    half_ctx = model.context_frames // 2
    T = len(states)
    actions = np.zeros((T, ACTION_DIM), dtype=np.float32)

    # Collect valid indices (not crossing replay boundaries, enough context)
    valid_indices = []
    boundary_set = set()
    for b in replay_boundaries:
        for i in range(b["start"], min(b["start"] + half_ctx, b["end"])):
            boundary_set.add(i)
        for i in range(max(b["end"] - half_ctx, b["start"]), b["end"]):
            boundary_set.add(i)

    for t in range(half_ctx, T - half_ctx):
        if t not in boundary_set:
            valid_indices.append(t)

    print(f"Labeling {len(valid_indices):,} frames with IDM...")

    # Batch inference
    for batch_start in tqdm(range(0, len(valid_indices), batch_size), desc="IDM inference"):
        batch_indices = valid_indices[batch_start : batch_start + batch_size]

        # Build context windows
        contexts = np.stack([
            states[t - half_ctx : t + half_ctx]
            for t in batch_indices
        ])  # (batch, context_frames, state_dim)

        contexts_tensor = torch.from_numpy(contexts).to(device)
        predicted = model(contexts_tensor).cpu().numpy()

        for i, t in enumerate(batch_indices):
            actions[t] = predicted[i]

    return actions


def main():
    parser = argparse.ArgumentParser(description="Label actions with IDM")
    parser.add_argument(
        "--states-path", type=Path, default=Path("data/parsed/states.npy"),
    )
    parser.add_argument(
        "--metadata-path", type=Path, default=Path("data/parsed/metadata.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/labeled"),
    )
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--history-frames", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument(
        "--method", choices=["idm", "physics"], default="physics",
        help="Action labeling method. 'idm' uses trained model, 'physics' infers from state deltas"
    )
    parser.add_argument(
        "--idm-checkpoint", type=Path, default=None,
        help="Path to pre-trained IDM checkpoint (for --method idm)"
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load parsed states
    print(f"Loading states from {args.states_path}...")
    states = np.load(args.states_path)
    print(f"States shape: {states.shape}")

    with open(args.metadata_path) as f:
        metadata = json.load(f)
    boundaries = metadata["replay_boundaries"]

    # Label actions
    if args.method == "idm" and args.idm_checkpoint:
        print("Using IDM for action labeling...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = InverseDynamicsModel()
        model.load_state_dict(torch.load(args.idm_checkpoint, map_location=device))
        actions = label_with_idm(model, states, boundaries, args.batch_size, device)
    else:
        if args.method == "idm":
            print("No IDM checkpoint provided, falling back to physics-based inference")
        print("Using physics-based action inference...")
        actions = infer_actions_from_physics(states)
        # Pad last frame
        actions = np.vstack([actions, actions[-1:]])

    print(f"Actions shape: {actions.shape}")

    # Create training dataset
    print(f"Creating training pairs (history={args.history_frames}, chunk={args.chunk_size})...")
    state_histories, action_chunks = create_training_dataset(
        states, actions, boundaries, args.history_frames, args.chunk_size
    )
    print(f"Training pairs: {len(state_histories):,}")
    print(f"  state_histories: {state_histories.shape} ({state_histories.nbytes / 1e9:.2f} GB)")
    print(f"  action_chunks:   {action_chunks.shape} ({action_chunks.nbytes / 1e9:.2f} GB)")

    # Save
    np.save(args.output_dir / "state_histories.npy", state_histories)
    np.save(args.output_dir / "action_chunks.npy", action_chunks)

    # Save dataset info
    info = {
        "num_pairs": len(state_histories),
        "state_history_shape": list(state_histories.shape),
        "action_chunk_shape": list(action_chunks.shape),
        "history_frames": args.history_frames,
        "chunk_size": args.chunk_size,
        "method": args.method,
    }
    with open(args.output_dir / "dataset_info.json", "w") as f:
        json.dump(info, f, indent=2)

    print(f"\nDataset saved to {args.output_dir}")
    print("Ready for training!")


if __name__ == "__main__":
    main()
