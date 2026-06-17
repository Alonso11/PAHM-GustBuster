"""Contract tests for the Stage 2 VAE representation."""

from __future__ import annotations

import torch

from pahm_model.stage2.vae_model import WindVAE


def _vae() -> WindVAE:
    torch.manual_seed(0)
    return WindVAE(input_dim=5, hidden_dims=(8, 4), latent_dim=2, beta=0.5)


def test_vae_forward_encode_reconstruct_and_loss_shapes():
    model = _vae()
    x_in = torch.randn(6, 5)

    x_hat, mu, log_var = model(x_in)
    loss, metrics = model.compute_loss(x_in, x_hat, mu, log_var)
    z_mu = model.encode_mean(x_in)
    reconstructed = model.reconstruct(x_in)

    assert x_hat.shape == x_in.shape
    assert mu.shape == (6, 2)
    assert log_var.shape == (6, 2)
    assert z_mu.shape == (6, 2)
    assert reconstructed.shape == x_in.shape
    assert loss.ndim == 0
    assert set(metrics) == {"recon_loss", "kl_loss", "elbo"}


def test_vae_eval_reparameterize_is_deterministic_mean():
    model = _vae()
    model.eval()
    mu = torch.randn(3, 2)
    log_var = torch.randn(3, 2)

    z_sample = model.reparameterize(mu, log_var)

    assert torch.allclose(z_sample, mu)


def test_vae_sample_seed_override_is_reproducible():
    model = _vae()
    device = torch.device("cpu")

    samples_a = model.sample(4, device=device, random_state=123)
    samples_b = model.sample(4, device=device, random_state=123)

    assert samples_a.shape == (4, 5)
    assert torch.allclose(samples_a, samples_b)


def test_vae_save_and_load_round_trip(tmp_path):
    model = _vae()
    path = model.save(tmp_path / "vae.pt")

    loaded = WindVAE.load(path, torch.device("cpu"))

    assert loaded.input_dim == model.input_dim
    assert loaded.hidden_dims == model.hidden_dims
    assert loaded.latent_dim == model.latent_dim
    assert loaded.beta == model.beta
    assert not loaded.training
