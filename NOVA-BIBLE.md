# Project NOVA — The Freestyle Rocket League Bot

## What Is This

An SSL+ level Rocket League bot that freestyles with its own unique style. Not a Nexto clone. Not a copy of any human player. A bot that invents mechanical sequences nobody has ever done — flip resets into mustys into ceiling double taps that look alien.

Built in ~6 hours of compute, ~$10-15 on vast.ai.

---

## Core Insight (Why This Is Different)

The entire RL Rocket League community trains bots with pure reinforcement learning — billions of steps of trial and error from scratch. This takes weeks/months and hundreds of dollars.

We skip all of that. **147 million human replays already exist on ballchasing.com.** SSL players have already solved Rocket League mechanics. We just learn from them (supervised learning), then push beyond with style-focused RL.

The approach:
1. Learn mechanics from diverse human SSL replays (supervised, fast)
2. Develop unique style via novelty + style rewards (RL, short)

This is the AlphaStar recipe (imitation → RL) combined with DreamerV3-era efficiency, applied to Rocket League. Nobody in the RL bot community has done this properly.

---

## Architecture Overview

```
Phase 1: Data Pipeline       → ~1 hour
Phase 2: Supervised Pretrain  → ~2-3 hours
Phase 3: Style RL Fine-tune   → ~2-3 hours
                                ─────────
                          Total: ~6 hours, ~$10-15
```

### Phase 1: Data Pipeline

**Goal**: Get millions of (state, action) pairs from real SSL humans.

**Data Sources**:
- Kaggle SSL Replay Datasets (curated by Rolv-Arild, Necto/Nexto creator)
  - https://www.kaggle.com/datasets/rolvarild/rocket-league-ranked-replays-season-14-ssl
  - https://www.kaggle.com/datasets/rolvarild/rocket-league-ranked-replays-season-15-ssl
  - https://www.kaggle.com/datasets/rolvarild/high-level-rocket-league-replay-dataset (124GB, 120k replays, GC+/SSL)
- ballchasing.com API (147M replays, filter by SSL rank)
  - API docs: https://ballchasing.com/doc/api
  - Python wrapper: https://github.com/Rolv-Arild/python-ballchasing
  - Auth: token from https://ballchasing.com/upload (link Steam account)
  - Rate limits: 200 downloads/hr free, 2000/hr for Champion patrons

**Replay Parsing** — use subtr-actor (NOT carball):
- https://github.com/rlrml/subtr-actor
- Rust-based, built on boxcars (https://github.com/nickbabcock/boxcars)
- Has NDArrayCollector — outputs NumPy arrays directly for ML
- Processes each replay in milliseconds (vs seconds for carball/Python)
- Python bindings via boxcars-py: https://github.com/SaltieRL/boxcars-py
- 10,000 replays parallelized across 64 cores = minutes

**Action Labeling** — Inverse Dynamics Model (IDM):
- Replays don't contain raw player inputs — they're lossy server reconstructions
- The IDM looks at game states before and after a timestep and infers the action
- Pre-trained IDM exists: https://github.com/Rolv-Arild/replay-pretraining
- Inspired by OpenAI's VPT (Video PreTraining) paper
- Input: 20 frames (~0.67s) of game state around a timestep
- Output: predicted action (8-dim)
- Run as batch inference on GPU — millions of frames in ~20-30 min on A100

**State Space** (per frame, ~35 floats):
```
Player: position(3), velocity(3), rotation(3), angular_velocity(3), boost(1) = 13
Ball:   position(3), velocity(3), angular_velocity(3) = 9
Opponent: same as player = 13
Total: ~35 floats per frame
```

**Action Space** (8 dimensions, from rlgym):
```
throttle [-1, 1]
steer    [-1, 1]
yaw      [-1, 1]
pitch    [-1, 1]
roll     [-1, 1]
jump     {0, 1}
boost    {0, 1}
handbrake {0, 1}
```

**Output**: Memory-mapped NumPy arrays of (state_history, action_chunk) pairs.

---

### Phase 2: Supervised Pre-training

**Goal**: Bot goes from nothing to creative GC-level by learning from human SSL gameplay.

**Model**: Diffusion Policy with Action Chunking (~20M parameters)

Why this specific architecture:
- **Diffusion**: Generates DIVERSE outputs from the same input. Same game state → different creative solutions each time. Unlike a deterministic policy that always does the same thing.
- **Action Chunking (16 steps)**: Predicts next 16 actions at once, not just the next one. Fixes the compounding error problem of behavioral cloning. Plans ahead like a human does.
- **Transformer encoder**: Attends to 32 frames of history to understand context.
- **20M params**: Rocket League state/action space is tiny (~35 state dims, 8 action dims). Don't need a huge model. Trains fast on A100.

**Architecture**:
```
Input:  32 frames of game state (32 × 35 = 1120 floats)
        ↓
TransformerEncoder (4 layers, 4 heads, 256 hidden dim)
        ↓
State embedding (256 dim)
        ↓
ConditionalDDPM (6 layers, 512 hidden dim, 20 denoise steps)
        ↓
Output: 16 future actions (16 × 8 = 128 floats)
```

**Training**: Standard diffusion training
1. Take real (state_history, action_chunk) pairs
2. Add noise to the action chunks
3. Train model to predict/remove the noise
4. At inference: start from pure noise → iteratively denoise → clean actions

**Hyperparameters**:
- Batch size: 2048 (A100 80GB handles this easily for 20M param model)
- Learning rate: 1e-4 with cosine decay
- ~500K gradient steps
- ~2-3 hours on A100

**Expected result**: Bot plays at Champion-GC level. Knows aerials, flip resets, ceiling shots, ground plays. Has seen thousands of different SSL players' styles.

---

### Phase 3: Offline Style + Dream RL (THE KEY INNOVATION)

**Goal**: Push from "plays like a human GC" to "freestyles like an alien with its own unique style."

**Why this is different**: Traditional RL bots spend billions of steps in CPU-bound RocketSim. We bypass the CPU bottleneck entirely with two GPU-native approaches running in parallel.

#### Part A: Offline Style Fine-tuning (Reward-Weighted Regression)

Like RLHF for ChatGPT, but for freestyle moves. No environment needed.

1. Given a game state from replay data, sample K action sequences from the diffusion model
2. Score each with style discriminator + novelty + objectives
3. Fine-tune the model on the best-scoring sequences
4. Repeat — policy gets progressively more stylish

This is pure GPU work. No RocketSim, no CPU bottleneck.

#### Part B: Dream RL (PPO inside Learned World Model)

Train a neural network to simulate Rocket League physics (~2M params):
```
WorldModel: (state, action) → next_state
```
Trained on millions of replay frames — learns ball physics, car movement, collisions.

Then run PPO **inside the dream** — entirely on GPU, massively parallel:
- Simulate 256 episodes simultaneously
- Style/novelty/objective rewards computed on dreamed trajectories
- No CPU involved at all

This teaches the bot to actually LAND tricks — not just attempt them.

#### Combined Schedule (adaptive):
```
Steps 1-20K:    70% offline style, 30% dream RL  (build creativity)
Steps 20K-40K:  50/50 balanced                    (style + competence)
Steps 40K-50K:  30% offline, 70% dream RL         (polish execution)
```

#### Reward Components (same for both parts):

1. **Style Discriminator** — neural judge: "was that sick?" (0-1)
   - Auto-labeled from replay features (aerial time, flip resets, spins)
   - Train ~30 min on A100

2. **Novelty Archive** — punishes repetition
   - Same trick twice → zero reward. Forces constant invention.

3. **Randomized Objectives** — forces versatility
   - Each episode randomly optimizes for: aerials / ceiling plays / combos / pinches / etc.

4. **KL Regularization** — AlphaStar trick
   - Stay close to pretrained human policy. Can't devolve into random flailing.

**Phase 3 Setup**:
- **No RocketSim needed** — both approaches are pure GPU
- Combined reward: 2.0 × style + 3.0 × novelty + 1.0 × objective - 0.1 × kl
- ~50K training steps, ~2-3 hours on A100
- World model trained in parallel with Phase 2 pretrain (adds ~30 min)

---

## Infrastructure

### vast.ai Instance

**What to rent**:
```
GPU:    1x A100 80GB SXM (for training + IDM inference)
vCPUs:  64+ (for parallel replay parsing)
RAM:    128GB+
Disk:   500GB+ (for replay data + parsed arrays)
Price:  ~$1.00-1.50/hr
```

**Everything runs on vast.ai**:
- Downloading data (datacenter internet: 10Gbps)
- Parsing replays (64 vCPUs)
- IDM inference (GPU)
- All training (A100)
- RL fine-tuning (GPU + CPU for rlgym-sim)

**Local machine** = only for writing code + SSH + monitoring wandb

**Workflow**:
```
Local: write code → git push → SSH into vast.ai → run
vast.ai: download data, parse, train, RL
Monitor: wandb.ai in browser (training curves, metrics)
Result: scp final model weights back (~80MB .pt file)
```

### Key vast.ai Offers (as of March 2025)

Single-machine (simpler, good enough):
| ID | vCPUs | RAM | $/hr |
|----|-------|-----|------|
| Quebec 4x4090 (29537414) | 128 | 128GB | $1.09 |
| Norway 4x4090 (27612904) | 256 | 515GB | $1.23 |
| France 4x4090 (31129847) | 128 | 257GB | $1.07 |

Search command: `vastai search offers 'gpu_name=RTX_4090 num_gpus>=4 reliability>0.95 rented=False' -o 'dph_total'`

For A100: `vastai search offers 'gpu_name=A100 reliability>0.95 rented=False' -o 'dph_total'`

---

## Dependencies & Tools

### Core Libraries
- **rlgym-sim**: Rocket League gym with RocketSim (no game client) — https://github.com/AechPro/rocket-league-gym-sim
- **rlgym**: Core gym interface — https://rlgym.org/
- **RocketSim**: Fast C++ Rocket League physics sim — used by rlgym-sim
- **subtr-actor**: Rust replay parser with NDArray output — https://github.com/rlrml/subtr-actor
- **boxcars**: Rust replay parser (subtr-actor depends on this) — https://github.com/nickbabcock/boxcars
- **boxcars-py**: Python bindings — https://github.com/SaltieRL/boxcars-py

### ML Libraries
- **PyTorch**: Model training
- **diffusers** (or custom DDPM): Diffusion policy implementation
- **wandb**: Training monitoring — https://wandb.ai

### Pre-trained Models
- **IDM (Inverse Dynamics Model)**: https://github.com/Rolv-Arild/replay-pretraining
- **EARL**: Extensible Attention-based RL model — https://github.com/Rolv-Arild/EARL-pytorch

### Data Sources
- **Kaggle datasets**: See Phase 1 above
- **ballchasing.com**: 147M replays, API at https://ballchasing.com/doc/api
- **carball**: Replay analysis library (backup if subtr-actor has issues) — https://github.com/SaltieRL/carball

### For Deployment (playing in actual Rocket League)
- **RLBot**: Framework for running bots in-game — https://rlbot.org/
- **RLBot v5**: Latest version — https://rlbot.org/v5/

---

## Key Research / Inspiration

| Paper/Project | What We Take From It |
|--------------|---------------------|
| AlphaStar (DeepMind) | Imitation learning → RL pipeline, KL regularization to human policy |
| OpenAI VPT (Video PreTraining) | IDM concept — infer actions from state observations |
| Decision Transformer | RL as sequence modeling, conditioning on desired return |
| DreamerV3 | World models for sample efficiency (future upgrade path) |
| IRIS | Superhuman Atari in 2hrs real-time experience |
| Diffusion Policy (Columbia) | Action chunking, diverse action generation, 46.9% SOTA improvement |
| Necto/Nexto (Rolv-Arild) | Existing RL bot infrastructure, replay-pretraining, IDM, datasets |
| Seer (Neville Walo) | Master thesis on RL in Rocket League, self-play approach |

---

## Project Structure

```
ProjectNova/
├── NOVA-BIBLE.md              ← this file
├── data/
│   ├── download.py            # Pull SSL replays from Kaggle
│   ├── parse.py               # boxcars-py → NDArrays
│   └── label_actions.py       # IDM → action labels
├── models/
│   ├── policy.py              # Diffusion policy + action chunking (~16M params)
│   ├── discriminator.py       # Style judge network (~600K params)
│   └── world_model.py         # Learned physics sim (~2M params) ← NEW
├── training/
│   ├── pretrain.py            # Phase 2: supervised on human data
│   ├── phase3_finetune.py     # Phase 3: offline style + dream RL ← NEW
│   ├── style_rl.py            # Phase 3 (alt): online RL with rlgym-sim
│   └── rewards.py             # Novelty + style + randomized objectives
├── eval/
│   └── test_in_rlgym.py       # Watch it play in rlgym-sim
├── configs/
│   └── default.yaml           # All hyperparameters in one place
├── test_local.py              # Mac M4 smoke test
└── requirements.txt
```

---

## Build Order

| # | File | Time | Dependencies |
|---|------|------|-------------|
| 1 | `data/download.py` | 20 min | kaggle CLI |
| 2 | `data/parse.py` | 1-2 hrs | subtr-actor/boxcars-py |
| 3 | `data/label_actions.py` | 1 hr | replay-pretraining IDM |
| 4 | `models/policy.py` | 2-3 hrs | PyTorch |
| 5 | `training/pretrain.py` | 1-2 hrs | policy.py, data pipeline |
| 6 | `models/discriminator.py` | 1 hr | PyTorch |
| 7 | `training/rewards.py` | 1-2 hrs | discriminator.py |
| 8 | `training/style_rl.py` | 2-3 hrs | rlgym-sim, rewards.py, policy.py |
| 9 | `eval/test_in_rlgym.py` | 1 hr | rlgym/RLBot |

**Coding time: ~1-2 weeks. Training time: one afternoon.**

---

## Timeline on Training Day

```
0:00  Spin up vast.ai A100 (~$1.50/hr)
0:05  Download SSL replays from Kaggle
0:15  Parse with boxcars-py (Rust, 64-core parallel)
0:30  Run IDM batch inference for action labels
1:00  DATA READY — start 3 things in parallel:
      ├── Supervised pretraining (policy)        ← GPU
      ├── Train world model (physics sim)        ← GPU (can share or use 2nd GPU)
      └── Train style discriminator              ← GPU (small, 30 min)
3:00  ALL MODELS READY
3:00  Phase 3: Offline Style + Dream RL
      ├── Part A: Sample → Score → Fine-tune (pure GPU)
      └── Part B: PPO inside world model (pure GPU, 256 parallel episodes)
5:30  DONE — unique freestyle bot, ~$8-15 total compute

      Shut down vast.ai instance
      scp model.pt back to local machine
      Load into RLBot and watch it freestyle
```

---

## Why This Bot Will Be Unique

1. **Trained on DIVERSE humans** — not one bot, not one player. Thousands of SSL players with different styles. Model learns the distribution of possible creative mechanics.

2. **Diffusion generates variety** — same situation produces different creative solutions each time. Like how Stable Diffusion creates unique images from the same prompt.

3. **Novelty reward prevents repetition** — doing the same trick twice gives zero reward. Bot is forced to constantly invent new sequences.

4. **Randomized objectives force versatility** — can't become a one-trick pony. Must master aerials AND ceiling shots AND ground plays AND everything else.

5. **Style discriminator rewards creativity** — learned from real exciting plays, judges "was that sick?" Not hand-coded rules.

6. **KL regularization keeps it grounded** — can't devolve into random flailing. Stays close to real physics-viable mechanics while pushing creative boundaries.

The result: a bot that plays like no human and no existing bot. Its own alien freestyle identity.
