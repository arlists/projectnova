"""
Phase 3 Reward System: Novelty + Style + Randomized Objectives

Three components that together produce a bot with unique, varied freestyle:

1. Style Discriminator — "was that sick?" (learned judge)
2. Novelty Archive — "have I done this before?" (punishes repetition)
3. Randomized Objectives — "what should I try this game?" (forces versatility)
4. KL Penalty — "don't forget human mechanics" (AlphaStar trick)
"""

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from models.discriminator import StyleDiscriminator


# ─── Novelty Archive ────────────────────────────────────────────────

class NoveltyArchive:
    """
    Tracks state sequences the bot has visited.
    Rewards sequences that are far from anything seen before.

    Uses a fixed-size archive with random replacement.
    Distance is computed in a compressed feature space for efficiency.
    """

    def __init__(self, capacity: int = 10000, feature_dim: int = 32, k_nearest: int = 5):
        self.capacity = capacity
        self.k_nearest = k_nearest
        self.archive: list[np.ndarray] = []
        self.feature_dim = feature_dim

        # Simple random projection for fast feature compression
        self._projection = None

    def _get_projection(self, input_dim: int) -> np.ndarray:
        if self._projection is None or self._projection.shape[1] != input_dim:
            rng = np.random.RandomState(42)
            self._projection = rng.randn(self.feature_dim, input_dim).astype(np.float32)
            self._projection /= np.linalg.norm(self._projection, axis=1, keepdims=True)
        return self._projection

    def _compress(self, sequence: np.ndarray) -> np.ndarray:
        """Compress a state sequence to a fixed-size feature vector."""
        flat = sequence.flatten().astype(np.float64)
        norm = np.linalg.norm(flat)
        if norm > 0:
            flat = flat / norm
        else:
            return np.zeros(self.feature_dim, dtype=np.float32)
        proj = self._get_projection(len(flat)).astype(np.float64)
        result = np.dot(proj, flat)
        # Replace any NaN/inf from numerical issues
        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        return result.astype(np.float32)

    def compute_novelty(self, sequence: np.ndarray) -> float:
        """
        Compute novelty score for a state sequence.
        Higher = more novel (never seen something like this).
        Returns value in [0, 1].
        """
        if len(self.archive) < self.k_nearest:
            return 1.0  # everything is novel at the start

        feature = self._compress(sequence)
        archive_features = np.stack(self.archive)

        # K-nearest neighbor distance
        distances = np.linalg.norm(archive_features - feature, axis=1)
        k_nearest_dists = np.sort(distances)[:self.k_nearest]
        avg_dist = np.mean(k_nearest_dists)

        # Normalize to [0, 1] with adaptive scaling
        novelty = np.tanh(avg_dist / 100.0)
        return float(novelty)

    def add(self, sequence: np.ndarray):
        """Add a sequence to the archive."""
        feature = self._compress(sequence)
        if len(self.archive) >= self.capacity:
            # Random replacement
            idx = random.randint(0, self.capacity - 1)
            self.archive[idx] = feature
        else:
            self.archive.append(feature)


# ─── Episode Objectives ─────────────────────────────────────────────

@dataclass
class EpisodeObjective:
    name: str
    weights: dict[str, float]


OBJECTIVES = [
    EpisodeObjective("aerial_master", {"aerial": 3.0, "flip_reset": 5.0, "goal": 1.0}),
    EpisodeObjective("ceiling_demon", {"ceiling": 4.0, "spin": 2.0, "goal": 1.0}),
    EpisodeObjective("air_dribbler", {"air_dribble": 5.0, "double_tap": 3.0, "goal": 1.0}),
    EpisodeObjective("power_player", {"ground_pinch": 4.0, "power": 3.0, "goal": 1.0}),
    EpisodeObjective("combo_king", {"combo_length": 5.0, "variety": 3.0, "goal": 1.0}),
    EpisodeObjective("flipreset_god", {"flip_reset": 8.0, "aerial": 2.0, "goal": 0.5}),
    EpisodeObjective("musty_mania", {"musty": 6.0, "speed": 3.0, "goal": 1.0}),
]


def sample_objective() -> EpisodeObjective:
    """Randomly sample an episode objective."""
    return random.choice(OBJECTIVES)


# ─── Mechanic Detectors ─────────────────────────────────────────────

def detect_aerial(states: np.ndarray) -> float:
    """Detect aerial play. Returns 0-1 score."""
    car_z = states[:, 2]
    aerial_frames = np.sum(car_z > 500) / len(states)
    return min(aerial_frames * 3.0, 1.0)


def detect_flip_reset(states: np.ndarray) -> float:
    """Detect flip reset: car inverted in air with upward velocity after."""
    car_z = states[:, 2]
    car_pitch = states[:, 6]
    car_vel_z = states[:, 5]

    in_air = car_z > 500
    inverted = np.abs(np.abs(car_pitch) - np.pi) < 0.5
    upward_after = np.roll(car_vel_z, -5) > 200  # check velocity 5 frames later

    resets = np.sum(in_air & inverted & upward_after)
    return min(resets / 3.0, 1.0)


def detect_ceiling(states: np.ndarray) -> float:
    """Detect ceiling play."""
    car_z = states[:, 2]
    near_ceiling = np.sum(car_z > 2000)
    return min(near_ceiling / 30.0, 1.0)


def detect_spin(states: np.ndarray) -> float:
    """Detect high angular velocity (spinning)."""
    angvel = states[:, 9:12]
    mag = np.linalg.norm(angvel, axis=1)
    return min(np.mean(mag) / 5.0, 1.0)


def detect_air_dribble(states: np.ndarray) -> float:
    """Detect air dribble: ball and car close together in air."""
    car_pos = states[:, 0:3]
    ball_pos = states[:, 13:16]
    dist = np.linalg.norm(ball_pos - car_pos, axis=1)
    in_air = car_pos[:, 2] > 500

    dribble_frames = np.sum((dist < 300) & in_air)
    return min(dribble_frames / 60.0, 1.0)


def detect_double_tap(states: np.ndarray) -> float:
    """Detect ball hitting backboard then being redirected."""
    ball_vel = states[:, 16:19]
    vel_changes = np.linalg.norm(np.diff(ball_vel, axis=0), axis=1)
    big_changes = np.sum(vel_changes > 800)
    return min(big_changes / 3.0, 1.0)


def detect_ground_pinch(states: np.ndarray) -> float:
    """Detect ground pinch: ball suddenly goes very fast near ground."""
    ball_z = states[:, 15]
    ball_speed = np.linalg.norm(states[:, 16:19], axis=1)
    near_ground = ball_z < 200
    fast = ball_speed > 3000
    return min(np.sum(near_ground & fast) / 5.0, 1.0)


def detect_power(states: np.ndarray) -> float:
    """Detect high ball speed."""
    ball_speed = np.linalg.norm(states[:, 16:19], axis=1)
    return min(np.max(ball_speed) / 4000.0, 1.0)


def detect_combo_length(states: np.ndarray) -> float:
    """Detect long combo: multiple touches without ball touching ground."""
    ball_z = states[:, 15]
    ball_vel = states[:, 16:19]

    # Approximate touches
    vel_changes = np.linalg.norm(np.diff(ball_vel, axis=0), axis=1)
    touches = vel_changes > 500

    # Find longest streak of ball in air with touches
    in_air = ball_z > 200
    combo = 0
    max_combo = 0
    for i in range(len(in_air) - 1):
        if in_air[i] and touches[i]:
            combo += 1
            max_combo = max(max_combo, combo)
        elif not in_air[i]:
            combo = 0

    return min(max_combo / 5.0, 1.0)


def detect_goal(states: np.ndarray) -> float:
    """Detect if ball crossed goal line."""
    ball_y = states[:, 14]
    return 1.0 if np.any(np.abs(ball_y) > 5120) else 0.0


DETECTORS = {
    "aerial": detect_aerial,
    "flip_reset": detect_flip_reset,
    "ceiling": detect_ceiling,
    "spin": detect_spin,
    "air_dribble": detect_air_dribble,
    "double_tap": detect_double_tap,
    "ground_pinch": detect_ground_pinch,
    "power": detect_power,
    "combo_length": detect_combo_length,
    "goal": detect_goal,
    # These use simple proxies
    "musty": detect_flip_reset,  # similar detection
    "speed": detect_power,
    "variety": detect_combo_length,
}


def compute_objective_score(states: np.ndarray, objective: EpisodeObjective) -> float:
    """Compute reward score for a specific objective."""
    score = 0.0
    for mechanic, weight in objective.weights.items():
        detector = DETECTORS.get(mechanic)
        if detector:
            score += weight * detector(states)
    return score


# ─── Combined Reward ─────────────────────────────────────────────────

class NovaReward:
    """
    Combined reward function for Phase 3 RL fine-tuning.

    reward = style_weight * style_score
           + novelty_weight * novelty_score
           + objective_weight * objective_score
           - kl_weight * kl_divergence
    """

    def __init__(
        self,
        style_model: StyleDiscriminator,
        style_weight: float = 2.0,
        novelty_weight: float = 3.0,
        objective_weight: float = 1.0,
        kl_weight: float = 0.1,
        goal_weight: float = 1.0,
        device: str = "cuda",
    ):
        self.style_model = style_model.to(device).eval()
        self.novelty_archive = NoveltyArchive()
        self.style_weight = style_weight
        self.novelty_weight = novelty_weight
        self.objective_weight = objective_weight
        self.kl_weight = kl_weight
        self.goal_weight = goal_weight
        self.device = device

        self.current_objective = sample_objective()

    def new_episode(self):
        """Call at the start of each episode to randomize objective."""
        self.current_objective = sample_objective()

    @torch.no_grad()
    def compute(
        self,
        state_sequence: np.ndarray,
        kl_divergence: float = 0.0,
    ) -> dict:
        """
        Compute reward for a gameplay sequence.

        state_sequence: (T, 35) numpy array
        kl_divergence: KL between current and pretrained policy

        Returns dict with component scores and total reward.
        """
        # 1. Style discriminator score
        seq_tensor = torch.from_numpy(state_sequence).unsqueeze(0).to(self.device)
        style_score = self.style_model(seq_tensor).item()

        # 2. Novelty score
        novelty_score = self.novelty_archive.compute_novelty(state_sequence)
        self.novelty_archive.add(state_sequence)

        # 3. Objective score
        obj_score = compute_objective_score(state_sequence, self.current_objective)

        # 4. Goal bonus
        goal_score = detect_goal(state_sequence)

        # 5. KL penalty
        kl_penalty = kl_divergence

        # Total
        total = (
            self.style_weight * style_score
            + self.novelty_weight * novelty_score
            + self.objective_weight * obj_score
            + self.goal_weight * goal_score
            - self.kl_weight * kl_penalty
        )

        return {
            "total": total,
            "style": style_score,
            "novelty": novelty_score,
            "objective": obj_score,
            "objective_name": self.current_objective.name,
            "goal": goal_score,
            "kl_penalty": kl_penalty,
        }
