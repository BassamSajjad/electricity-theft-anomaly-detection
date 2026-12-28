"""Member 2: the two autoencoders. Both map (batch, window) -> (batch, window)."""
import torch
from torch import nn


class DenseAutoencoder(nn.Module):
    def __init__(self, window=28, hidden_dim=64, latent_dim=8, dropout=0.0):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(window, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim))
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, window))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class LSTMAutoencoder(nn.Module):
    """Reads the days one by one, squeezes them into a latent vector, then rebuilds them."""

    def __init__(self, window=28, hidden_dim=64, latent_dim=8, dropout=0.0):
        super().__init__()
        self.window = window
        self.enc = nn.LSTM(1, hidden_dim, batch_first=True)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.dec = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        _, (h, _) = self.enc(x.unsqueeze(-1))                    # h: (1, B, hidden)
        z = self.to_latent(h[-1])                                # (B, latent)
        seq, _ = self.dec(z.unsqueeze(1).repeat(1, self.window, 1))
        return self.out(self.drop(seq)).squeeze(-1)              # (B, window)


def build_model(params: dict, window: int) -> nn.Module:
    classes = {"dense": DenseAutoencoder, "lstm": LSTMAutoencoder}
    return classes[params["model"]](window, params["hidden_dim"],
                                    params["latent_dim"], params["dropout"])


def masked_mse(pred: torch.Tensor, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Reconstruction error per window (B,), ignoring missing days."""
    return (((pred - x) ** 2) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def save_model(path, model, params, window, scaler):
    torch.save({"state_dict": model.state_dict(), "params": params,
                "window": window, "scaler": scaler}, path)


def load_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["params"], ckpt["window"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
