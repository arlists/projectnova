"""
Evaluation: Load trained NOVA model and watch it play in rlgym v2 + RocketSim.

Usage:
    python -m eval.test_in_rlgym
    python -m eval.test_in_rlgym --checkpoint checkpoints/style_rl/nova_rl_final.pt
    python -m eval.test_in_rlgym --checkpoint checkpoints/pretrain/nova_pretrained_final.pt
"""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

from models.policy import NovaPolicy, build_nova_policy
from training.style_rl import NovaObsBuilder, NovaActionParser, STATE_DIM


class NovaAgent:
    """
    Wraps NOVA policy for live gameplay in rlgym.

    Uses action chunking: only re-queries diffusion model every N steps,
    executing buffered actions in between for smoother play.
    """

    def __init__(
        self,
        policy: NovaPolicy,
        history_frames: int = 32,
        replan_every: int = 8,
        device: str = "cuda",
    ):
        self.policy = policy.to(device).eval()
        self.device = device
        self.history_frames = history_frames
        self.replan_every = replan_every

        self.state_history = deque(maxlen=history_frames)
        self.action_queue = deque()

    def reset(self):
        self.state_history.clear()
        self.action_queue.clear()

    def act(self, obs: np.ndarray) -> np.ndarray:
        self.state_history.append(obs)

        if len(self.action_queue) == 0 and len(self.state_history) >= self.history_frames:
            self._replan()

        if len(self.action_queue) > 0:
            return self.action_queue.popleft()
        return np.zeros(8, dtype=np.float32)

    @torch.no_grad()
    def _replan(self):
        history = np.array(list(self.state_history), dtype=np.float32)
        hist_tensor = torch.from_numpy(history).unsqueeze(0).to(self.device)
        chunks = self.policy.sample(hist_tensor)
        actions = chunks[0].cpu().numpy()
        for i in range(min(self.replan_every, len(actions))):
            self.action_queue.append(actions[i])


def load_model(checkpoint_path: Path, config: dict, device: str) -> NovaPolicy:
    policy_config = config.get("policy", {})
    data_config = config.get("data", {})
    full_config = {**policy_config, "data": data_config}

    policy = build_nova_policy(full_config)

    ckpt = torch.load(checkpoint_path, map_location=device)

    # Handle both pretrain and RL checkpoints
    if "model_state_dict" in ckpt:
        policy.load_state_dict(ckpt["model_state_dict"])
    elif "policy_state_dict" in ckpt:
        policy.load_state_dict(ckpt["policy_state_dict"])
    elif "agent_state_dict" in ckpt:
        # Extract policy weights from PPOAgent state dict
        agent_sd = ckpt["agent_state_dict"]
        policy_sd = {
            k.replace("policy.", ""): v
            for k, v in agent_sd.items()
            if k.startswith("policy.")
        }
        policy.load_state_dict(policy_sd)

    return policy


def run_eval(checkpoint_path: Path, config: dict, num_games: int = 10, render: bool = True):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    policy = load_model(checkpoint_path, config, device)
    print(f"Loaded NOVA: {policy.param_count():,} params from {checkpoint_path}")

    agent = NovaAgent(policy, device=device)

    try:
        from rlgym.api import RLGym
        from rlgym.rocket_league.done_conditions import GoalCondition, NoTouchTimeoutCondition
        from rlgym.rocket_league.sim import RocketSimEngine, RLViserRenderer
        from rlgym.rocket_league.state_mutators import (
            MutatorSequence, FixedTeamSizeMutator, KickoffMutator
        )
        from rlgym.rocket_league.reward_functions import GoalReward

        state_mutator = MutatorSequence(
            FixedTeamSizeMutator(blue_size=1, orange_size=1),
            KickoffMutator(),
        )

        env = RLGym(
            state_mutator=state_mutator,
            obs_builder=NovaObsBuilder(),
            action_parser=NovaActionParser(tick_skip=8),
            reward_fn=GoalReward(),
            termination_cond=GoalCondition(),
            truncation_cond=NoTouchTimeoutCondition(timeout=30),
            transition_engine=RocketSimEngine(),
            renderer=RLViserRenderer() if render else None,
        )

        print(f"\nPlaying {num_games} games...")
        print("=" * 50)

        wins = 0
        total_goals = 0

        for game in range(num_games):
            obs_dict = env.reset()
            agent.reset()
            done = False
            steps = 0

            agents = list(obs_dict.keys())
            nova_agent = agents[0]  # NOVA controls blue

            while not done:
                # NOVA plays blue
                nova_obs = obs_dict[nova_agent]
                nova_action = agent.act(nova_obs)

                # Opponent: random or another policy
                actions = {}
                for a in agents:
                    if a == nova_agent:
                        actions[a] = nova_action
                    else:
                        actions[a] = np.random.uniform(-1, 1, 8).astype(np.float32)
                        actions[a][5:] = (actions[a][5:] > 0).astype(np.float32)

                obs_dict, reward_dict, terminated, truncated = env.step(actions)
                done = any(terminated.values()) or any(truncated.values())
                steps += 1

            reward = reward_dict.get(nova_agent, 0)
            won = reward > 0
            if won:
                wins += 1
            total_goals += abs(reward)

            result = "WIN" if won else "LOSS" if reward < 0 else "DRAW"
            print(f"  Game {game+1:>2d}/{num_games}: {result} | {steps} steps")

        print("=" * 50)
        print(f"Results: {wins}/{num_games} wins ({wins/num_games*100:.0f}%)")

        env.close()

    except ImportError as e:
        print(f"rlgym not available: {e}")
        print("\nRunning offline smoke test...")

        for i in range(5):
            agent.reset()
            for _ in range(50):
                fake_state = np.random.randn(STATE_DIM).astype(np.float32)
                action = agent.act(fake_state)

            print(f"  Game {i+1}: action sample = [{', '.join(f'{a:.2f}' for a in action)}]")

        print("\nModel produces valid actions. Install rlgym to play live:")
        print("  pip install rlgym rlgym-sim")


def main():
    parser = argparse.ArgumentParser(description="Test NOVA in rlgym")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path("checkpoints/pretrain/nova_pretrained_final.pt"),
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--num-games", type=int, default=10)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    run_eval(args.checkpoint, config, args.num_games, render=not args.no_render)


if __name__ == "__main__":
    main()
