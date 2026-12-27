"""Explore forward diffusion and the KL regularizer of a Gaussian VAE."""
import numpy as np


def linear_beta_schedule(steps=100, beta_start=1e-4, beta_end=0.02):
    if steps < 1 or not 0 < beta_start <= beta_end < 1:
        raise ValueError('invalid diffusion schedule')
    betas = np.linspace(beta_start, beta_end, steps)
    return betas, np.cumprod(1 - betas)


def q_sample(x0, time_index, alpha_bars, noise):
    """Sample x_t = sqrt(alpha_bar_t) x0 + sqrt(1-alpha_bar_t) epsilon."""
    x0, noise = np.asarray(x0), np.asarray(noise)
    if x0.shape != noise.shape or not 0 <= time_index < len(alpha_bars):
        raise ValueError('invalid sample shape or timestep')
    a = alpha_bars[int(time_index)]
    return np.sqrt(a) * x0 + np.sqrt(1 - a) * noise


def gaussian_kl(mean, log_variance):
    """KL(N(mean, variance) || N(0,I)), summed over latent dimensions."""
    mean, lv = np.asarray(mean), np.asarray(log_variance)
    return 0.5 * np.sum(np.exp(lv) + mean**2 - 1 - lv, axis=-1)


if __name__ == '__main__':
    rng = np.random.default_rng(1); clean = np.array([-1., 0., 1.]); noise = rng.normal(size=clean.shape)
    _, alpha_bars = linear_beta_schedule()
    for t in [0, 49, 99]:
        print(f't={t:02}:', np.round(q_sample(clean, t, alpha_bars, noise), 3))
