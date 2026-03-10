"""
Phase 2: Supervised pre-training of NOVA policy on human SSL data.

Trains the diffusion policy to imitate diverse SSL human gameplay.
After this, the bot plays at ~Champion-GC level with varied mechanics.

Usage:
    python -m training.pretrain
    python -m training.pretrain --data-dir data/labeled --batch-size 2048 --max-steps 500000
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import yaml

from models.policy import NovaPolicy, build_nova_policy


class ReplayDataset(Dataset):
    """Dataset of (state_history, action_chunk) pairs from parsed replays."""

    def __init__(self, data_dir: Path):
        self.state_histories = np.load(data_dir / "state_histories.npy", mmap_mode="r")
        self.action_chunks = np.load(data_dir / "action_chunks.npy", mmap_mode="r")
        assert len(self.state_histories) == len(self.action_chunks)
        print(f"Loaded dataset: {len(self)} pairs")

    def __len__(self):
        return len(self.state_histories)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.state_histories[idx].copy()),
            torch.from_numpy(self.action_chunks[idx].copy()),
        )


class Trainer:
    def __init__(
        self,
        model: NovaPolicy,
        dataset: ReplayDataset,
        config: dict,
        output_dir: Path,
    ):
        self.model = model
        self.dataset = dataset
        self.config = config
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = self.model.to(self.device)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.get("learning_rate", 1e-4),
            weight_decay=config.get("weight_decay", 0.01),
        )

        # Dataloader
        self.loader = DataLoader(
            dataset,
            batch_size=config.get("batch_size", 2048),
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True,
        )

        # LR scheduler
        max_steps = config.get("max_steps", 500000)
        warmup = config.get("warmup_steps", 1000)
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=config.get("learning_rate", 1e-4),
            total_steps=max_steps,
            pct_start=warmup / max_steps,
            anneal_strategy="cos",
        )

        self.max_steps = max_steps
        self.eval_every = config.get("eval_every", 10000)
        self.save_every = config.get("save_every", 25000)
        self.grad_clip = config.get("gradient_clip", 1.0)

        # Wandb
        self.use_wandb = False
        wandb_project = config.get("wandb_project")
        if wandb_project:
            try:
                import wandb
                wandb.init(project=wandb_project, config=config)
                wandb.watch(model, log_freq=1000)
                self.use_wandb = True
                print(f"Wandb logging to project: {wandb_project}")
            except ImportError:
                print("wandb not installed, skipping logging")

        self.global_step = 0
        self.epoch = 0

    def train(self):
        print(f"\nStarting training on {self.device}")
        print(f"  Model params:  {self.model.param_count():,}")
        print(f"  Dataset size:  {len(self.dataset):,}")
        print(f"  Batch size:    {self.config.get('batch_size', 2048)}")
        print(f"  Max steps:     {self.max_steps:,}")
        print(f"  LR:            {self.config.get('learning_rate', 1e-4)}")
        print()

        self.model.train()
        running_loss = 0.0
        log_interval = 100
        start_time = time.time()

        while self.global_step < self.max_steps:
            self.epoch += 1

            for state_hist, action_chunk in self.loader:
                if self.global_step >= self.max_steps:
                    break

                state_hist = state_hist.to(self.device)
                action_chunk = action_chunk.to(self.device)

                # Forward + loss
                loss = self.model.compute_loss(state_hist, action_chunk)

                # Backward
                self.optimizer.zero_grad()
                loss.backward()
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.grad_clip
                    )
                self.optimizer.step()
                self.scheduler.step()

                # Logging
                running_loss += loss.item()
                self.global_step += 1

                if self.global_step % log_interval == 0:
                    avg_loss = running_loss / log_interval
                    elapsed = time.time() - start_time
                    steps_per_sec = self.global_step / elapsed
                    eta_hours = (self.max_steps - self.global_step) / steps_per_sec / 3600

                    lr = self.scheduler.get_last_lr()[0]
                    print(
                        f"Step {self.global_step:>7d}/{self.max_steps} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"LR: {lr:.2e} | "
                        f"Steps/s: {steps_per_sec:.1f} | "
                        f"ETA: {eta_hours:.1f}h"
                    )

                    if self.use_wandb:
                        import wandb
                        wandb.log({
                            "loss": avg_loss,
                            "lr": lr,
                            "steps_per_sec": steps_per_sec,
                            "epoch": self.epoch,
                        }, step=self.global_step)

                    running_loss = 0.0

                # Eval
                if self.global_step % self.eval_every == 0:
                    self.evaluate()

                # Save checkpoint
                if self.global_step % self.save_every == 0:
                    self.save_checkpoint()

        # Final save
        self.save_checkpoint(final=True)
        print(f"\nTraining complete! {self.global_step} steps in {(time.time()-start_time)/3600:.1f} hours")

    @torch.no_grad()
    def evaluate(self):
        """Quick evaluation: sample some action chunks and check stats."""
        self.model.eval()

        # Grab a batch
        state_hist, real_actions = next(iter(self.loader))
        state_hist = state_hist[:16].to(self.device)
        real_actions = real_actions[:16].to(self.device)

        # Sample from model
        sampled = self.model.sample(state_hist)

        # Compare stats
        real_flat = real_actions.reshape(-1, 8)
        samp_flat = sampled.reshape(-1, 8)

        metrics = {
            "eval/action_mean_diff": (samp_flat.mean(0) - real_flat.mean(0)).abs().mean().item(),
            "eval/action_std_ratio": (samp_flat.std(0) / (real_flat.std(0) + 1e-8)).mean().item(),
            "eval/continuous_mse": ((samp_flat[:, :5] - real_flat[:, :5]) ** 2).mean().item(),
            "eval/binary_accuracy": ((samp_flat[:, 5:] > 0.5) == (real_flat[:, 5:] > 0.5)).float().mean().item(),
        }

        print(f"  [Eval] mean_diff={metrics['eval/action_mean_diff']:.4f} "
              f"continuous_mse={metrics['eval/continuous_mse']:.4f} "
              f"binary_acc={metrics['eval/binary_accuracy']:.2%}")

        if self.use_wandb:
            import wandb
            wandb.log(metrics, step=self.global_step)

        self.model.train()

    def save_checkpoint(self, final: bool = False):
        name = "final" if final else f"step_{self.global_step}"
        path = self.output_dir / f"nova_pretrained_{name}.pt"
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "epoch": self.epoch,
        }, path)
        print(f"  Checkpoint saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="NOVA supervised pre-training")
    parser.add_argument("--data-dir", type=Path, default=Path("data/labeled"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/pretrain"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    pretrain_config = config.get("pretrain", {})
    policy_config = config.get("policy", {})
    data_config = config.get("data", {})

    # CLI overrides
    if args.batch_size:
        pretrain_config["batch_size"] = args.batch_size
    if args.max_steps:
        pretrain_config["max_steps"] = args.max_steps
    if args.learning_rate:
        pretrain_config["learning_rate"] = args.learning_rate

    # Build model
    full_config = {**policy_config, "data": data_config}
    model = build_nova_policy(full_config)
    print(f"Built NOVA policy: {model.param_count():,} params")

    # Load dataset
    dataset = ReplayDataset(args.data_dir)

    # Train
    trainer = Trainer(model, dataset, pretrain_config, args.output_dir)
    trainer.train()


if __name__ == "__main__":
    main()
