"""Residual-quantized feature autoencoder used by the TIGER recommender.

This module knows nothing about MovieLens files or held-out interactions.  The
tokenizer is fitted only to the feature tensor supplied by the caller.
"""
from collections import Counter, defaultdict
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

Code = tuple[int, ...]


def residual_quantize(x: Tensor, codebooks: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize ``x[N,D]`` against successive residual codebooks ``[L,K,D]``.

    ``argmin`` returns the first index on a tie.  Direct squared differences
    avoid the cancellation that a norm/matrix-product distance formula can
    introduce for equal or nearly equal vectors.  Selected codebook vectors
    retain their gradients; the discrete nearest-neighbour indices do not.
    """
    if x.ndim != 2 or codebooks.ndim != 3 or x.shape[1] != codebooks.shape[2]:
        raise ValueError("expected x[N,D] and codebooks[L,K,D]")
    if codebooks.shape[1] == 0:
        raise ValueError("each codebook must contain at least one entry")
    residual = x
    quantized = torch.zeros_like(x)
    indices = []
    for book in codebooks:
        distances = (residual[:, None, :] - book[None, :, :]).square().sum(-1)
        index = distances.argmin(dim=1)
        selected = book[index]
        indices.append(index)
        quantized = quantized + selected
        residual = residual - selected
    codes = (torch.stack(indices, dim=1) if indices else
             torch.empty((len(x), 0), dtype=torch.long, device=x.device))
    return codes, quantized


def make_semantic_ids(item_codes: dict[int, Code]) -> dict[int, Code]:
    """Append the zero-based numeric-ID rank within each base-code group."""
    groups: dict[Code, list[int]] = defaultdict(list)
    for item, code in item_codes.items():
        groups[tuple(code)].append(item)
    result = {}
    for code, items in groups.items():
        for ordinal, item in enumerate(sorted(items)):
            result[item] = (*code, ordinal)
    return result


class RQVAE(nn.Module):
    """A small MLP autoencoder with trainable residual vector quantization."""

    def __init__(self, feature_dim: int, latent_dim: int, levels: int, entries: int):
        super().__init__()
        if min(feature_dim, latent_dim, levels, entries) < 1:
            raise ValueError("feature_dim, latent_dim, levels and entries must be positive")
        hidden = max(64, 2 * latent_dim)
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.GELU(), nn.Linear(hidden, latent_dim),
        )
        self.codebooks = nn.Parameter(torch.empty(levels, entries, latent_dim))
        nn.init.normal_(self.codebooks, std=0.02)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.GELU(), nn.Linear(hidden, feature_dim),
        )
        self.commitment_weight = 0.25

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return reconstruction, base codes, and scalar quantization loss.

        Reconstruction uses a straight-through estimator: its gradient reaches
        the encoder and decoder, not the codebooks.  Each codebook is fitted to
        a detached residual; commitment trains the encoder toward a detached
        selected vector.  Earlier codebooks are detached when constructing a
        later residual so that later levels cannot move earlier centroids.
        """
        latent = self.encoder(features)
        codes, quantized = residual_quantize(latent, self.codebooks)
        residual = latent
        losses = []
        for level in range(self.codebooks.shape[0]):
            selected = self.codebooks[level][codes[:, level]]
            book_loss = F.mse_loss(selected, residual.detach())
            commitment_loss = F.mse_loss(residual, selected.detach())
            losses.append(book_loss + self.commitment_weight * commitment_loss)
            residual = residual - selected.detach()
        quantization_loss = torch.stack(losses).mean()
        straight_through = latent + (quantized - latent).detach()
        return self.decoder(straight_through), codes, quantization_loss


@torch.no_grad()
def _kmeans(points: Tensor, entries: int, generator: torch.Generator,
            iterations: int = 25) -> Tensor:
    """Deterministic seeded k-means++, including small/constant catalogues."""
    count = len(points)
    first = int(torch.randint(count, (), generator=generator))
    centers = [points[first].clone()]
    nearest = (points - centers[0]).square().sum(-1)
    for index in range(1, entries):
        if float(nearest.sum()) > 0:
            chosen = int(torch.multinomial(nearest, 1, generator=generator))
        else:
            chosen = index % count
        centers.append(points[chosen].clone())
        nearest = torch.minimum(nearest, (points - centers[-1]).square().sum(-1))
    centroids = torch.stack(centers)
    for _ in range(iterations):
        distances = (points[:, None] - centroids[None]).square().sum(-1)
        labels = distances.argmin(-1)
        frequencies = torch.bincount(labels, minlength=entries)
        updated = torch.zeros_like(centroids)
        updated.index_add_(0, labels, points)
        updated /= frequencies.clamp_min(1)[:, None]
        # If a cluster is empty, move it to a poorly reconstructed point.
        missing = (frequencies == 0).nonzero(as_tuple=True)[0]
        if len(missing):
            errors = distances.gather(1, labels[:, None]).squeeze(1)
            hardest = torch.argsort(errors, descending=True, stable=True)
            updated[missing] = points[hardest[torch.arange(len(missing)) % count]]
        if torch.equal(centroids, updated):
            break
        centroids = updated
    return centroids


@torch.no_grad()
def _initialize_codebooks(model: RQVAE, features: Tensor, seed: int) -> None:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    residual = model.encoder(features)
    for level in range(model.codebooks.shape[0]):
        centroids = _kmeans(residual, model.codebooks.shape[1], generator)
        model.codebooks[level].copy_(centroids)
        labels = (residual[:, None] - centroids[None]).square().sum(-1).argmin(-1)
        residual = residual - centroids[labels]


@torch.no_grad()
def tokenizer_diagnostics(model: RQVAE, features: Tensor,
                          codes: Tensor | None = None) -> dict[str, Any]:
    """Measure usage and collision fraction *before* adding an ordinal token."""
    reconstruction, observed_codes, quantization_loss = model(features)
    codes = observed_codes if codes is None else codes
    frequencies = Counter(map(tuple, codes.tolist()))
    count = len(codes)
    collided = sum(size for size in frequencies.values() if size > 1)
    return {
        "levels": int(model.codebooks.shape[0]),
        "entries": int(model.codebooks.shape[1]),
        "used_entries": [int(codes[:, level].unique().numel())
                         for level in range(codes.shape[1])],
        "catalog_size": count,
        "unique_base_codes": len(frequencies),
        "collision_fraction": collided / count if count else 0.0,
        "colliding_items": collided,
        "largest_collision_group": max(frequencies.values(), default=0),
        "reconstruction_mse": float(F.mse_loss(reconstruction, features)),
        "quantization_loss": float(quantization_loss),
    }


def train_tokenizer(features: Tensor, *, seed: int = 42, latent_dim: int = 32,
                    levels: int = 2, entries: int = 16, epochs: int = 100,
                    warmup_epochs: int = 40, learning_rate: float = 0.001
                    ) -> tuple[RQVAE, Tensor, dict[str, Any]]:
    """Fit an RQ-VAE on a caller-supplied catalogue feature matrix on CPU.

    Full-batch training is inexpensive for MovieLens 100K's small catalogue.
    First, an ordinary autoencoder learns useful distances.  Residual k-means++
    initializes both dictionaries; joint RQ-VAE training then minimizes feature
    reconstruction plus codebook and commitment losses.  ``epochs`` counts
    joint RQ-VAE epochs; the separate warmup count is recorded in diagnostics.
    A forked RNG makes this helper repeatable without changing its caller's RNG.
    """
    features = features.detach().to(device="cpu", dtype=torch.float32)
    if features.ndim != 2 or min(features.shape) == 0:
        raise ValueError("features must be a nonempty [items, features] matrix")
    if not bool(torch.isfinite(features).all()):
        raise ValueError("features must be finite")
    if epochs < 0 or warmup_epochs < 0:
        raise ValueError("epoch counts must be nonnegative")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = RQVAE(features.shape[1], latent_dim, levels, entries).cpu()
        optimizer = torch.optim.AdamW(
            [*model.encoder.parameters(), *model.decoder.parameters()],
            lr=3 * learning_rate, weight_decay=1e-5,
        )
        model.train()
        warmup_history = []
        for _ in range(warmup_epochs):
            optimizer.zero_grad(set_to_none=True)
            reconstruction = model.decoder(model.encoder(features))
            loss = F.mse_loss(reconstruction, features)
            loss.backward()
            optimizer.step()
            warmup_history.append(float(loss.detach()))
        _initialize_codebooks(model, features, seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                      weight_decay=1e-5)
        loss_history = []
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            reconstruction, _, quantization_loss = model(features)
            reconstruction_loss = F.mse_loss(reconstruction, features)
            loss = reconstruction_loss + quantization_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            loss_history.append({
                "reconstruction": float(reconstruction_loss.detach()),
                "quantization": float(quantization_loss.detach()),
                "total": float(loss.detach()),
            })
        model.eval()
        with torch.no_grad():
            codes, _ = residual_quantize(model.encoder(features), model.codebooks)
            diagnostics = tokenizer_diagnostics(model, features, codes)
        diagnostics.update({
            "seed": seed,
            "latent_dim": latent_dim,
            "warmup_epochs": warmup_epochs,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "warmup_learning_rate": 3 * learning_rate,
            "commitment_weight": model.commitment_weight,
            "warmup_loss_history": warmup_history,
            "loss_history": loss_history,
        })
    return model, codes, diagnostics
