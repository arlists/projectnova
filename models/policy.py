"""
The core NOVA model: Diffusion Policy with Action Chunking.

Why this architecture:
- Diffusion: generates DIVERSE actions from same state (creative, not repetitive)
- Action chunking (16 steps): predicts a sequence, fixing compounding errors
- Transformer encoder: attends to 32 frames of history for context
- ~20M params: tiny for modern ML, trains in hours on A100

Input:  32 frames of game state (32 × 35 = 1120 floats)
Output: 16 future actions (16 × 8 = 128 floats)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ─── Noise schedules ─────────────────────────────────────────────────

def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine noise schedule from 'Improved DDPM' paper."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 0.0001, 0.9999)


def linear_beta_schedule(timesteps: int) -> torch.Tensor:
    """Linear noise schedule."""
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)


# ─── Sinusoidal timestep embedding ───────────────────────────────────

class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


# ─── State Encoder ───────────────────────────────────────────────────

class StateEncoder(nn.Module):
    """
    Transformer encoder that processes a sequence of game states.

    Input:  (batch, history_frames, state_dim) — e.g. (B, 32, 35)
    Output: (batch, hidden_dim) — single encoded state representation
    """

    def __init__(
        self,
        state_dim: int = 35,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        max_seq_len: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.state_proj = nn.Linear(state_dim, hidden_dim)
        self.pos_embed = nn.Embedding(max_seq_len, hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        B, T, _ = states.shape
        positions = torch.arange(T, device=states.device)

        x = self.state_proj(states) + self.pos_embed(positions)
        x = self.encoder(x)
        x = self.norm(x)

        # Pool: use mean of all frame representations
        return x.mean(dim=1)  # (B, hidden_dim)


# ─── Denoising Network ──────────────────────────────────────────────

class DenoisingMLP(nn.Module):
    """
    Predicts noise to remove from noisy action chunks,
    conditioned on encoded state and diffusion timestep.

    Input:
        noisy_actions: (batch, chunk_size * action_dim)
        state_embed:   (batch, state_hidden_dim)
        timestep:      (batch,) diffusion timestep

    Output:
        predicted_noise: (batch, chunk_size * action_dim)
    """

    def __init__(
        self,
        action_dim: int = 128,  # chunk_size * per_action_dim = 16 * 8
        state_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 6,
        time_embed_dim: int = 128,
    ):
        super().__init__()
        self.time_embed = nn.Sequential(
            SinusoidalEmbedding(time_embed_dim),
            nn.Linear(time_embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.input_proj = nn.Linear(action_dim + state_dim, hidden_dim)

        layers = []
        for _ in range(num_layers):
            layers.append(ResidualBlock(hidden_dim))
        self.blocks = nn.Sequential(*layers)

        self.output_proj = nn.Linear(hidden_dim, action_dim)

    def forward(
        self,
        noisy_actions: torch.Tensor,
        state_embed: torch.Tensor,
        timestep: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_embed(timestep)
        x = torch.cat([noisy_actions, state_embed], dim=-1)
        x = self.input_proj(x)
        x = x + t_emb  # condition on timestep
        x = self.blocks(x)
        return self.output_proj(x)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


# ─── Full NOVA Diffusion Policy ─────────────────────────────────────

class NovaPolicy(nn.Module):
    """
    The complete NOVA diffusion policy.

    Training:
        1. Encode state history with transformer
        2. Add noise to real action chunks
        3. Predict the noise with denoising network
        4. Loss = MSE(predicted_noise, actual_noise)

    Inference:
        1. Encode state history
        2. Start with pure Gaussian noise
        3. Iteratively denoise for N steps
        4. Output: clean action chunk (16 future actions)
    """

    def __init__(
        self,
        state_dim: int = 35,
        action_dim: int = 8,
        chunk_size: int = 16,
        history_frames: int = 32,
        # State encoder
        encoder_hidden: int = 256,
        encoder_layers: int = 4,
        encoder_heads: int = 4,
        # Denoiser
        denoiser_hidden: int = 512,
        denoiser_layers: int = 6,
        # Diffusion
        train_denoise_steps: int = 1000,
        inference_denoise_steps: int = 20,
        noise_schedule: str = "cosine",
    ):
        super().__init__()
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.flat_action_dim = action_dim * chunk_size
        self.train_steps = train_denoise_steps
        self.inference_steps = inference_denoise_steps

        # State encoder
        self.state_encoder = StateEncoder(
            state_dim=state_dim,
            hidden_dim=encoder_hidden,
            num_layers=encoder_layers,
            num_heads=encoder_heads,
            max_seq_len=history_frames,
        )

        # Denoising network
        self.denoiser = DenoisingMLP(
            action_dim=self.flat_action_dim,
            state_dim=encoder_hidden,
            hidden_dim=denoiser_hidden,
            num_layers=denoiser_layers,
        )

        # Noise schedule
        if noise_schedule == "cosine":
            betas = cosine_beta_schedule(train_denoise_steps)
        else:
            betas = linear_beta_schedule(train_denoise_steps)

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

    def compute_loss(
        self,
        state_history: torch.Tensor,
        action_chunks: torch.Tensor,
    ) -> torch.Tensor:
        """
        Training loss: predict noise added to action chunks.

        state_history: (B, history_frames, state_dim)
        action_chunks: (B, chunk_size, action_dim)
        """
        B = state_history.shape[0]
        device = state_history.device

        # Flatten action chunks
        x_0 = action_chunks.reshape(B, -1)  # (B, flat_action_dim)

        # Encode state
        state_embed = self.state_encoder(state_history)  # (B, encoder_hidden)

        # Sample random timesteps
        t = torch.randint(0, self.train_steps, (B,), device=device)

        # Add noise
        noise = torch.randn_like(x_0)
        sqrt_alpha = self.sqrt_alphas_cumprod[t][:, None]
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t][:, None]
        x_t = sqrt_alpha * x_0 + sqrt_one_minus * noise

        # Predict noise
        predicted_noise = self.denoiser(x_t, state_embed, t)

        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def sample(
        self,
        state_history: torch.Tensor,
        num_steps: int = None,
    ) -> torch.Tensor:
        """
        Generate action chunks via iterative denoising.

        state_history: (B, history_frames, state_dim)
        returns: (B, chunk_size, action_dim)
        """
        if num_steps is None:
            num_steps = self.inference_steps

        B = state_history.shape[0]
        device = state_history.device

        # Encode state once
        state_embed = self.state_encoder(state_history)

        # Start from pure noise
        x = torch.randn(B, self.flat_action_dim, device=device)

        # DDPM sampling with stride (skip steps for fast inference)
        step_size = self.train_steps // num_steps
        timesteps = list(range(self.train_steps - 1, -1, -step_size))

        for t_val in timesteps:
            t = torch.full((B,), t_val, device=device, dtype=torch.long)
            predicted_noise = self.denoiser(x, state_embed, t)

            alpha = 1.0 - self.betas[t_val]
            alpha_cumprod = self.alphas_cumprod[t_val]
            beta = self.betas[t_val]

            # Predict x_0
            x_0_pred = (x - (1 - alpha_cumprod).sqrt() * predicted_noise) / alpha_cumprod.sqrt()

            # Clip to valid range
            x_0_pred = torch.clamp(x_0_pred, -1.0, 1.0)

            if t_val > 0:
                noise = torch.randn_like(x)
                sigma = self.posterior_variance[t_val].sqrt()
                x = (
                    self.sqrt_recip_alphas[t_val] * (x - beta / self.sqrt_one_minus_alphas_cumprod[t_val] * predicted_noise)
                    + sigma * noise
                )
            else:
                x = x_0_pred

        # Reshape to action chunks
        actions = x.reshape(B, self.chunk_size, self.action_dim)

        # Apply activations: tanh for continuous, sigmoid for binary
        actions[:, :, :5] = torch.tanh(actions[:, :, :5])
        actions[:, :, 5:] = (actions[:, :, 5:] > 0).float()

        return actions

    def get_action(self, state_history: torch.Tensor) -> torch.Tensor:
        """
        Convenience method for single-step action during gameplay.
        Returns only the first action from the chunk.
        """
        chunks = self.sample(state_history)
        return chunks[:, 0, :]  # (B, action_dim)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_nova_policy(config: dict = None) -> NovaPolicy:
    """Build NovaPolicy from config dict or defaults."""
    if config is None:
        config = {}

    enc = config.get("state_encoder", {})
    diff = config.get("diffusion", {})
    data = config.get("data", {})

    return NovaPolicy(
        state_dim=data.get("state_dim", 35),
        action_dim=data.get("action_dim", 8),
        chunk_size=data.get("chunk_size", 16),
        history_frames=data.get("history_frames", 32),
        encoder_hidden=enc.get("hidden_dim", 256),
        encoder_layers=enc.get("num_layers", 4),
        encoder_heads=enc.get("num_heads", 4),
        denoiser_hidden=diff.get("hidden_dim", 512),
        denoiser_layers=diff.get("num_layers", 6),
        train_denoise_steps=diff.get("train_denoise_steps", 1000),
        inference_denoise_steps=diff.get("denoise_steps", 20),
        noise_schedule=diff.get("noise_schedule", "cosine"),
    )


if __name__ == "__main__":
    # Quick test
    model = build_nova_policy()
    print(f"NOVA Policy — {model.param_count():,} parameters")

    # Test forward pass
    B = 4
    state_history = torch.randn(B, 32, 35)
    action_chunks = torch.randn(B, 16, 8)

    loss = model.compute_loss(state_history, action_chunks)
    print(f"Training loss: {loss.item():.4f}")

    sampled = model.sample(state_history)
    print(f"Sampled actions: {sampled.shape}")  # (4, 16, 8)

    single = model.get_action(state_history)
    print(f"Single action: {single.shape}")  # (4, 8)
