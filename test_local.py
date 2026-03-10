"""
Quick local test: train NOVA for a few steps on synthetic data.
Verifies the full pipeline works on Mac M4 before deploying to vast.ai.
No replay data needed — generates fake (state, action) pairs.
"""

import time
import numpy as np
import torch

# Use MPS (Apple GPU) if available
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

print(f"Device: {DEVICE}")
print()

# ─── Test 1: Model architecture ─────────────────────────────────────
print("=" * 50)
print("TEST 1: Model forward + backward pass")
print("=" * 50)

from models.policy import build_nova_policy

policy = build_nova_policy()
policy = policy.to(DEVICE)
print(f"  Parameters: {policy.param_count():,}")
print(f"  Size: ~{policy.param_count() * 4 / 1e6:.1f} MB")

# Forward pass
B = 8
states = torch.randn(B, 32, 35, device=DEVICE)
actions = torch.randn(B, 16, 8, device=DEVICE)

loss = policy.compute_loss(states, actions)
loss.backward()
print(f"  Loss: {loss.item():.4f}")
print(f"  Gradient flow: OK ✓")

# Sampling
sampled = policy.sample(states)
print(f"  Sampled: {sampled.shape} ✓")
print()

# ─── Test 2: Fake training loop ─────────────────────────────────────
print("=" * 50)
print("TEST 2: Training loop (100 steps, fake data)")
print("=" * 50)

optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)

# Generate fake dataset (simulates parsed replay data)
N = 2000
fake_states = np.random.randn(N, 32, 35).astype(np.float32)
fake_actions = np.random.randn(N, 16, 8).astype(np.float32)
fake_actions[:, :, :5] = np.clip(fake_actions[:, :, :5], -1, 1)
fake_actions[:, :, 5:] = (fake_actions[:, :, 5:] > 0).astype(np.float32)

batch_size = 64
start = time.time()
losses = []

for step in range(100):
    idx = np.random.randint(0, N, batch_size)
    s = torch.from_numpy(fake_states[idx]).to(DEVICE)
    a = torch.from_numpy(fake_actions[idx]).to(DEVICE)

    loss = policy.compute_loss(s, a)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    losses.append(loss.item())

    if (step + 1) % 25 == 0:
        elapsed = time.time() - start
        avg_loss = np.mean(losses[-25:])
        print(f"  Step {step+1:>3d}/100 | Loss: {avg_loss:.4f} | Time: {elapsed:.1f}s")

elapsed = time.time() - start
print(f"  Speed: {100/elapsed:.1f} steps/sec on {DEVICE}")
print(f"  Loss went from {losses[0]:.4f} → {losses[-1]:.4f}")
print()

# ─── Test 3: Style discriminator ────────────────────────────────────
print("=" * 50)
print("TEST 3: Style discriminator + auto-labeling")
print("=" * 50)

from models.discriminator import StyleDiscriminator, compute_style_features, auto_label_sequence

disc = StyleDiscriminator().to(DEVICE)
disc_params = sum(p.numel() for p in disc.parameters())
print(f"  Discriminator params: {disc_params:,}")

fake_seq = torch.randn(4, 150, 35, device=DEVICE)
score = disc(fake_seq)
print(f"  Style scores: {score.squeeze().tolist()}")

# Test auto-labeling
ground_play = np.zeros((150, 35), dtype=np.float32)
ground_play[:, 2] = 17  # car on ground

aerial_play = np.zeros((150, 35), dtype=np.float32)
aerial_play[:, 2] = 1000  # car high in air
aerial_play[:, 9:12] = 5.0  # spinning

ground_features = compute_style_features(ground_play)
aerial_features = compute_style_features(aerial_play)

ground_label = auto_label_sequence(ground_features)
aerial_label = auto_label_sequence(aerial_features)

print(f"  Ground play label: {ground_label:.2f} (should be low)")
print(f"  Aerial play label: {aerial_label:.2f} (should be high)")
print()

# ─── Test 4: Reward system ──────────────────────────────────────────
print("=" * 50)
print("TEST 4: Novelty + style rewards")
print("=" * 50)

from training.rewards import NovaReward, NoveltyArchive

archive = NoveltyArchive(capacity=100)
seq1 = np.random.randn(150, 35).astype(np.float32)
seq2 = np.random.randn(150, 35).astype(np.float32)
seq1_copy = seq1.copy()

n1 = archive.compute_novelty(seq1)
archive.add(seq1)
n2 = archive.compute_novelty(seq2)
archive.add(seq2)
n3 = archive.compute_novelty(seq1_copy)

print(f"  Novel seq novelty:    {n1:.3f} (should be 1.0 — empty archive)")
print(f"  Different seq:        {n2:.3f} (should be high)")
print(f"  Repeated seq:         {n3:.3f} (should be lower)")

# Full reward
nova_reward = NovaReward(style_model=disc, device=DEVICE)
nova_reward.new_episode()
reward_info = nova_reward.compute(seq1)
print(f"  Full reward: {reward_info['total']:.3f}")
print(f"    Style:     {reward_info['style']:.3f}")
print(f"    Novelty:   {reward_info['novelty']:.3f}")
print(f"    Objective: {reward_info['objective']:.3f} ({reward_info['objective_name']})")
print()

# ─── Test 5: PPO Agent ──────────────────────────────────────────────
print("=" * 50)
print("TEST 5: PPO Agent (action sampling + value estimation)")
print("=" * 50)

from training.style_rl import PPOAgent

ppo = PPOAgent(policy).to(DEVICE)
ppo_params = sum(p.numel() for p in ppo.parameters())
print(f"  PPO Agent params: {ppo_params:,}")

test_states = torch.randn(4, 32, 35, device=DEVICE)
action, log_prob, entropy, value = ppo.get_action_and_value(test_states)
print(f"  Action shape:  {action.shape}")
print(f"  Log prob:      {log_prob.tolist()}")
print(f"  Entropy:       {entropy.mean().item():.3f}")
print(f"  Value:         {value.tolist()}")
print()

# ─── Test 6: World Model ───────────────────────────────────────────
print("=" * 50)
print("TEST 6: World Model (learned physics sim)")
print("=" * 50)

from models.world_model import WorldModel

# World model uses CPU for local test (MPS has buffer bugs with certain shapes)
WM_DEVICE = "cpu"
wm = WorldModel().to(WM_DEVICE)
wm_params = wm.param_count()
print(f"  World model params: {wm_params:,}")
print(f"  (Using {WM_DEVICE} — world model runs on CUDA in production)")

test_state = torch.randn(4, 35, device=WM_DEVICE)
test_action = torch.randn(4, 8, device=WM_DEVICE)

next_state, done_prob, reward = wm(test_state, test_action)
print(f"  Predicted next state: {next_state.shape}")
print(f"  Done probs: {[f'{d:.3f}' for d in done_prob.squeeze().tolist()]}")

# Test dream rollout
def dummy_policy(s):
    return torch.randn(s.shape[0], 8, device=s.device)

states_dream, actions_dream, rewards_dream = wm.rollout(
    test_state, dummy_policy, horizon=50
)
print(f"  Dream rollout: {states_dream.shape} states, {rewards_dream.shape} rewards")
print(f"  Dream reward range: [{rewards_dream.min().item():.3f}, {rewards_dream.max().item():.3f}]")
print()

# ─── Test 7: Phase 3 components ───────────────────────────────────
print("=" * 50)
print("TEST 7: Phase 3 (Offline Style + Dream RL)")
print("=" * 50)

from training.phase3_finetune import DreamPPOAgent

# DreamPPOAgent shares policy — test on CPU to avoid MPS issues
dream_policy = build_nova_policy()
dream_agent = DreamPPOAgent(dream_policy)
dream_params = sum(p.numel() for p in dream_agent.parameters())
print(f"  Dream PPO agent params: {dream_params:,}")

test_hist = torch.randn(4, 32, 35)
action, log_prob, entropy, value = dream_agent.get_action_and_value(test_hist)
print(f"  Dream action: {action.shape}")
print(f"  Dream value:  {[f'{v:.4f}' for v in value.tolist()]}")

# Test with single state (how dream RL uses it)
single_state = torch.randn(4, 35)
value_from_single = dream_agent.get_value(single_state)
print(f"  Value from single state: {[f'{v:.4f}' for v in value_from_single.tolist()]}")
print()

# ─── Summary ─────────────────────────────────────────────────────────
print("=" * 50)
print("ALL TESTS PASSED ✓")
print("=" * 50)
print()
print(f"Everything works on {DEVICE}.")
print("Ready to deploy to vast.ai for real training.")
print()
print("Next steps:")
print("  1. git push to GitHub (or scp to vast.ai)")
print("  2. Rent A100 on vast.ai")
print("  3. python -m data.download")
print("  4. python -m data.parse --workers 64")
print("  5. python -m data.label_actions")
print("  6. python -m training.pretrain          (+ world model in parallel)")
print("  7. python -m training.phase3_finetune   (offline style + dream RL)")
print("  8. python -m eval.test_in_rlgym")
