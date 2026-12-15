"""Sim-to-Real Hardware-in-the-Loop (HIL) stress profiles and observation perturbations.

Evaluates closed-loop deployment resilience without requiring a physically attached robot arm:
  1. Control-loop observation/actuation delay (delta in {0, 1, 2} control steps).
  2. Visual camera perturbations (photometric brightness/contrast drift, Gaussian sensor noise,
     and +-3px camera-mount vibration jitter).
  3. Proprioceptive encoder noise + actuator execution noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Sim2RealStressConfig:
    name: str
    obs_delay_steps: int = 0
    img_noise_std: float = 0.0
    brightness_jitter: float = 0.0
    cam_jitter_px: int = 0
    state_noise_px: float = 0.0
    action_noise_px: float = 0.0


STRESS_PROFILES: list[Sim2RealStressConfig] = [
    Sim2RealStressConfig(name="clean_nominal"),
    Sim2RealStressConfig(name="delay_1step", obs_delay_steps=1),
    Sim2RealStressConfig(name="delay_2step", obs_delay_steps=2),
    Sim2RealStressConfig(
        name="visual_sensor_noise",
        img_noise_std=0.04,
        brightness_jitter=0.12,
        cam_jitter_px=3,
    ),
    Sim2RealStressConfig(
        name="combined_hil_stress",
        obs_delay_steps=1,
        img_noise_std=0.03,
        brightness_jitter=0.08,
        cam_jitter_px=2,
        state_noise_px=3.0,
        action_noise_px=3.0,
    ),
]


def _perturb_image(raw_hwc: np.ndarray, cfg: Sim2RealStressConfig, rng: np.random.Generator) -> np.ndarray:
    img = raw_hwc.astype(np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    if cfg.cam_jitter_px > 0:
        dy = int(rng.integers(-cfg.cam_jitter_px, cfg.cam_jitter_px + 1))
        dx = int(rng.integers(-cfg.cam_jitter_px, cfg.cam_jitter_px + 1))
        img = np.roll(np.roll(img, dy, axis=0), dx, axis=1)
    if cfg.brightness_jitter > 0.0:
        gain = float(1.0 + rng.uniform(-cfg.brightness_jitter, cfg.brightness_jitter))
        bias = float(rng.uniform(-cfg.brightness_jitter * 0.5, cfg.brightness_jitter * 0.5))
        img = img * gain + bias
    if cfg.img_noise_std > 0.0:
        img = img + rng.normal(0.0, cfg.img_noise_std, size=img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0)


def perturb_image(raw_hwc: np.ndarray, cfg: Sim2RealStressConfig, rng: np.random.Generator) -> np.ndarray:
    """Public alias for applying photometric/sensor perturbations to a HWC RGB image."""
    return _perturb_image(raw_hwc, cfg, rng)
