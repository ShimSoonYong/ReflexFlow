"""CoFlow-Infer: Zero-Retraining Batched Overlap-Coherent Flow/Diffusion Inference.

Works natively with `CoFlowPolicy` and as a zero-retraining drop-in wrapper for
pretrained Hugging Face LeRobot `DiffusionPolicy` and `SmolVLAPolicy`.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class CoFlowInferConfig:
    num_candidates: int = 8
    h_nom: int = 8
    h_min: int = 4
    h_max: int = 8
    overlap_weight: float = 1.0
    overlap_gamma: float = 0.85
    jerk_weight: float = 0.05
    consensus_weight: float = 0.05
    blend_steps: int = 1
    adaptive_horizon: bool = True
    mode_dispersion_thresh: float = 0.08
    drift_innovation_thresh: float = 0.12
    # Item 3: Dispersion-Adaptive CoFlow-Infer (DA-CoFlow-Infer)
    dispersion_adaptive: bool = False
    disp_gate_center: float = 0.025
    disp_gate_slope: float = 100.0
    # Real-Time Chunking (RTC, Black et al. 2025) soft-masked prefix-guidance baseline
    use_rtc: bool = False
    rtc_guidance_weight: float = 0.8
    rtc_soft_decay: float = 0.75
    # Optional policy-specific ODE/DDIM settings
    num_steps: int | None = None
    solver: str | None = None
    # Mode-preserving Trust-Region Coherent Action Blending (CoFlow-Zip v4 / POTR-inspired)
    trust_region_radius: float = 0.0
    trust_region_temp: float = 0.05


def select_coherent_chunk(
    candidates: torch.Tensor,
    prev_overlap: torch.Tensor | None,
    cfg: CoFlowInferConfig,
) -> tuple[torch.Tensor, int, dict[str, float]]:
    """Score N candidate action chunks (N, H, A) and return the selected chunk + horizon + diagnostics.

    Returns:
        chosen_chunk: (H, A) tensor (with optional boundary prefix blending applied)
        exec_horizon: integer number of steps h_t to execute from chosen_chunk
        diag: dict of coherence/smoothness/dispersion telemetry
    """
    n_cand, horizon, _ = candidates.shape
    h_eval = min(cfg.h_max, horizon)

    # 1. Kinematic smoothness (2nd-order finite-difference jerk energy)
    if h_eval >= 3:
        accel = candidates[:, 2:h_eval, :] - 2.0 * candidates[:, 1 : h_eval - 1, :] + candidates[:, : h_eval - 2, :]
        e_jerk = accel.pow(2).mean(dim=(1, 2))  # (N,)
    else:
        e_jerk = torch.zeros(n_cand, device=candidates.device, dtype=candidates.dtype)

    # 2. Candidate consensus / dispersion around mean trajectory
    mean_cand = candidates[:, :h_eval, :].mean(dim=0, keepdim=True)  # (1, h_eval, A)
    e_med = (candidates[:, :h_eval, :] - mean_cand).pow(2).mean(dim=(1, 2))  # (N,)
    dispersion = float(torch.sqrt(e_med.mean().clamp_min(1e-12)).item())

    # Dispersion-adaptive smooth sigmoid gating (DA-CoFlow-Infer)
    if cfg.dispersion_adaptive and n_cand > 1:
        z = max(-20.0, min(20.0, cfg.disp_gate_slope * (dispersion - cfg.disp_gate_center)))
        gate = float(1.0 / (1.0 + np.exp(-z)))
        w_cons_eff = cfg.consensus_weight * gate
        w_ov_eff = cfg.overlap_weight * (0.35 + 0.65 * gate)
    else:
        gate = 1.0
        w_cons_eff = cfg.consensus_weight
        w_ov_eff = cfg.overlap_weight

    # 3. Overlap consistency against unexecuted tail from previous chunk
    has_overlap = prev_overlap is not None and prev_overlap.shape[0] > 0
    if has_overlap and prev_overlap is not None:
        l_ov = min(prev_overlap.shape[0], horizon)
        weights = torch.pow(
            torch.tensor(cfg.overlap_gamma, device=candidates.device, dtype=candidates.dtype),
            torch.arange(l_ov, device=candidates.device, dtype=candidates.dtype),
        )
        weights = weights / weights.sum().clamp_min(1e-8)
        diff_sq = (candidates[:, :l_ov, :] - prev_overlap[None, :l_ov, :]).pow(2).mean(dim=-1)  # (N, l_ov)
        e_ov = (diff_sq * weights[None, :]).sum(dim=-1)  # (N,)
        total_energy = (
            w_ov_eff * e_ov
            + cfg.jerk_weight * e_jerk
            + w_cons_eff * e_med
        )
    else:
        e_ov = torch.zeros(n_cand, device=candidates.device, dtype=candidates.dtype)
        # First chunk of episode: select closest to consensus + lowest jerk (gated if DA enabled)
        first_w_cons = w_cons_eff if cfg.dispersion_adaptive else max(cfg.consensus_weight, 0.25)
        total_energy = first_w_cons * e_med + cfg.jerk_weight * e_jerk

    best_idx = int(torch.argmin(total_energy).item())
    tr_members = 1.0
    if cfg.trust_region_radius > 0.0 and n_cand > 1:
        # Mode-preserving local trust-region Boltzmann blending: averages ONLY candidates
        # within RMS radius `trust_region_radius` of `candidates[best_idx]`, provably avoiding
        # cross-mode interpolation while cutting intra-mode sampling variance at goal lock.
        dist_rms = torch.sqrt(
            (candidates[:, :h_eval, :] - candidates[best_idx : best_idx + 1, :h_eval, :])
            .pow(2)
            .mean(dim=(1, 2))
            .clamp_min(1e-12)
        )
        in_tr = dist_rms <= float(cfg.trust_region_radius)
        in_tr[best_idx] = True
        tr_members = float(in_tr.sum().item())
        e_shift = total_energy - total_energy[best_idx]
        logits = -e_shift / max(1e-5, float(cfg.trust_region_temp))
        logits = logits.masked_fill(~in_tr, float("-inf"))
        w_tr = torch.softmax(logits, dim=0).view(n_cand, 1, 1)
        chosen = (w_tr * candidates).sum(dim=0)
    else:
        chosen = candidates[best_idx].clone()
    ov_rms = float(torch.sqrt(e_ov[best_idx].clamp_min(1e-12)).item()) if has_overlap else 0.0
    jerk_rms = float(torch.sqrt(e_jerk[best_idx].clamp_min(1e-12)).item())

    # 4. Optional smooth linear boundary prefix blending over first `blend_steps`
    if has_overlap and prev_overlap is not None and cfg.blend_steps > 0:
        b_steps = min(cfg.blend_steps, prev_overlap.shape[0], horizon)
        for k in range(b_steps):
            alpha = float(k + 1) / float(b_steps + 1)
            chosen[k] = (1.0 - alpha) * prev_overlap[k] + alpha * chosen[k]

    # 5. Uncertainty-adaptive execution horizon gating
    if cfg.adaptive_horizon and n_cand > 1:
        if dispersion >= cfg.mode_dispersion_thresh:
            exec_h = cfg.h_max  # multimodal regime: commit to overlap-coherent mode
        elif has_overlap and ov_rms >= cfg.drift_innovation_thresh:
            exec_h = cfg.h_min  # unexpected visual/contact shift: replan sooner
        else:
            exec_h = cfg.h_nom
    else:
        exec_h = cfg.h_nom
    exec_h = max(1, min(exec_h, horizon))

    return chosen, exec_h, {
        "best_idx": float(best_idx),
        "overlap_rms": ov_rms,
        "jerk_rms": jerk_rms,
        "dispersion": dispersion,
        "exec_horizon": float(exec_h),
        "disp_gate": gate,
        "tr_members": tr_members,
    }


def _expand_past_key_values(past_key_values: Any, n_repeat: int) -> Any:
    """Safely expand a Transformers Cache / DynamicCache / tuple KV-cache along batch dim 0."""
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "layers"):
        # Transformers v5 DynamicCache: deep-copy lightweight container and repeat layer tensors
        cache_copy = copy.copy(past_key_values)
        new_layers = []
        for layer in past_key_values.layers:
            l_copy = copy.copy(layer)
            if hasattr(l_copy, "keys") and l_copy.keys is not None:
                l_copy.keys = l_copy.keys.repeat(n_repeat, 1, 1, 1).contiguous()
            if hasattr(l_copy, "values") and l_copy.values is not None:
                l_copy.values = l_copy.values.repeat(n_repeat, 1, 1, 1).contiguous()
            new_layers.append(l_copy)
        cache_copy.layers = new_layers
        return cache_copy
    if hasattr(past_key_values, "key_cache"):
        cache_copy = copy.copy(past_key_values)
        cache_copy.key_cache = [k.repeat(n_repeat, 1, 1, 1).contiguous() for k in past_key_values.key_cache]
        cache_copy.value_cache = [v.repeat(n_repeat, 1, 1, 1).contiguous() for v in past_key_values.value_cache]
        return cache_copy
    return tuple(
        tuple(t.repeat(n_repeat, 1, 1, 1).contiguous() for t in layer_kv)
        for layer_kv in past_key_values
    )


class CoFlowWrapper:
    """Unified runtime controller implementing CoFlow-Infer for CoFlowPolicy, DiffusionPolicy, and SmolVLAPolicy."""

    def __init__(self, policy: Any, infer_cfg: CoFlowInferConfig) -> None:
        self.policy = policy
        self.cfg = infer_cfg
        self._action_queue: deque[torch.Tensor] = deque()
        self._prev_overlap: torch.Tensor | None = None
        self._obs_img_queue: deque[torch.Tensor] = deque()
        self._obs_state_queue: deque[torch.Tensor] = deque()
        self._diag_history: list[dict[str, float]] = []

        cls_name = type(policy).__name__
        if cls_name == "CoFlowPolicy":
            self.backend = "coflow"
        elif cls_name == "DiffusionPolicy":
            self.backend = "diffusion"
        elif cls_name == "SmolVLAPolicy":
            self.backend = "smolvla"
        else:
            raise ValueError(f"Unsupported policy class for CoFlowWrapper: {cls_name}")

    def reset(self) -> None:
        self._action_queue.clear()
        self._prev_overlap = None
        self._obs_img_queue.clear()
        self._obs_state_queue.clear()
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def diagnostics_summary(self) -> dict[str, float]:
        if not self._diag_history:
            return {}
        keys = ("overlap_rms", "jerk_rms", "dispersion", "exec_horizon")
        return {
            f"mean_{k}": float(np.mean([d[k] for d in self._diag_history]))
            for k in keys
        }

    def clear_diagnostics(self) -> None:
        self._diag_history.clear()

    @torch.inference_mode()
    def _sample_coflow_candidates(
        self, img: torch.Tensor, state: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        # img: (1, 3, H, W) in [0, 1], state: (1, S)
        n_obs = self.policy.config.n_obs_steps
        if len(self._obs_img_queue) == 0:
            for _ in range(n_obs):
                self._obs_img_queue.append(img)
                self._obs_state_queue.append(state)
        else:
            self._obs_img_queue.popleft()
            self._obs_img_queue.append(img)
            self._obs_state_queue.popleft()
            self._obs_state_queue.append(state)

        imgs_seq = torch.stack(list(self._obs_img_queue), dim=1)  # (1, T_obs, 3, H, W)
        states_seq = torch.stack(list(self._obs_state_queue), dim=1)  # (1, T_obs, S)
        return self.policy.sample_candidates(
            imgs_seq,
            states_seq,
            num_candidates=self.cfg.num_candidates,
            num_steps=self.cfg.num_steps,
            solver=self.cfg.solver,
            generator=generator,
        )

    @torch.inference_mode()
    def _sample_diffusion_candidates(
        self, batch: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Run ResNet-18 conditioning ONCE, then sample N UNet trajectories in parallel."""
        from lerobot.policies.utils import populate_queues
        from lerobot.utils.constants import ACTION, OBS_IMAGES

        pol = self.policy
        obs_batch = {k: v for k, v in batch.items() if k != ACTION}
        if pol.config.image_features:
            obs_batch = dict(obs_batch)
            obs_batch[OBS_IMAGES] = torch.stack(
                [obs_batch[key] for key in pol.config.image_features], dim=-4
            )
        pol._queues = populate_queues(pol._queues, obs_batch)

        if len(self._action_queue) > 0:
            return torch.empty(0)

        # Stack queued obs history: (1, n_obs_steps, ...)
        stacked = {k: torch.stack(list(pol._queues[k]), dim=1) for k in obs_batch if k in pol._queues}
        cond_single = pol.diffusion._prepare_global_conditioning(stacked)  # (1, global_cond_dim)
        n_cand = self.cfg.num_candidates
        cond_batch = cond_single.expand(n_cand, -1).contiguous()
        samples = pol.diffusion.conditional_sample(batch_size=n_cand, global_cond=cond_batch)  # (N, H, A)

        # Slice starting from current timestep (n_obs_steps - 1), matching DiffusionModel.generate_actions
        start = pol.config.n_obs_steps - 1
        return samples[:, start:, :]  # (N, H - start, A)

    @torch.inference_mode()
    def _sample_smolvla_candidates(
        self, batch: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Run SmolVLM2 prefix KV-cache ONCE, broadcast across N, and integrate K ODE steps in parallel."""
        from lerobot.policies.smolvla.modeling_smolvla import (
            euler_integrate,
            make_att_2d_masks,
        )
        from lerobot.policies.utils import populate_queues
        from lerobot.utils.constants import (
            ACTION,
            OBS_LANGUAGE_ATTENTION_MASK,
            OBS_LANGUAGE_TOKENS,
        )

        pol = self.policy
        prepared = pol._prepare_batch(batch)
        pol._queues = populate_queues(pol._queues, prepared, exclude_keys=[ACTION])

        if len(self._action_queue) > 0:
            return torch.empty(0)

        images, img_masks = pol.prepare_images(prepared)
        state = pol.prepare_state(prepared)
        lang_tokens = prepared[OBS_LANGUAGE_TOKENS]
        lang_masks = prepared[OBS_LANGUAGE_ATTENTION_MASK]

        model = pol.model
        device = state.device
        n_cand = self.cfg.num_candidates

        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute heavy VLM prefix KV-cache ONLY ONCE (batch_size=1)
        _, past_key_values = model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=model.config.use_cache,
        )

        # Broadcast KV-cache and prefix masks across N candidate action experts
        kv_expanded = _expand_past_key_values(past_key_values, n_cand)
        pad_expanded = prefix_pad_masks.repeat(n_cand, 1)

        actions_shape = (n_cand, model.config.chunk_size, model.config.max_action_dim)
        noise = model.sample_noise(actions_shape, device)
        num_steps = self.cfg.num_steps or model.config.num_steps

        actions_full = euler_integrate(
            lambda input_x_t, current_timestep: model.denoise_step(
                x_t=input_x_t,
                prefix_pad_masks=pad_expanded,
                past_key_values=kv_expanded,
                timestep=current_timestep,
            ),
            noise,
            num_steps,
        )
        action_dim = pol.config.action_feature.shape[0]
        return actions_full[:, :, :action_dim]  # (N, chunk_size, action_dim)

    @torch.inference_mode()
    @torch.inference_mode()
    def _sample_coflow_rtc(
        self, imgs_seq: torch.Tensor, states_seq: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Real-Time Chunking (Black et al., 2025) soft-masked prefix-inpainting guidance on CoFlowPolicy."""
        pol = self.policy
        device = imgs_seq.device
        steps = self.cfg.num_steps or pol.config.num_ode_steps
        solver = self.cfg.solver or pol.config.ode_solver

        cond = pol.encode_observations(imgs_seq, states_seq, training=False)  # (1, C, D)
        x = torch.randn((1, pol.config.horizon, pol.config.action_dim), device=device, dtype=cond.dtype, generator=generator)
        prev_ov = self._prev_overlap
        has_ov = prev_ov is not None and prev_ov.shape[0] > 0
        if has_ov and prev_ov is not None:
            l_ov = min(prev_ov.shape[0], pol.config.horizon)
            mask = torch.zeros((1, pol.config.horizon, 1), device=device, dtype=cond.dtype)
            decay = torch.pow(
                torch.tensor(self.cfg.rtc_soft_decay, device=device, dtype=cond.dtype),
                torch.arange(l_ov, device=device, dtype=cond.dtype),
            )
            mask[0, :l_ov, 0] = decay
            target_pad = torch.zeros_like(x)
            target_pad[0, :l_ov, :] = prev_ov[:l_ov].to(device=device, dtype=cond.dtype)

        dt = 1.0 / float(steps)
        for i in range(steps):
            t_val = i * dt
            t_cur = torch.full((1,), t_val, device=device, dtype=cond.dtype)
            v = pol.predict_velocity(x, t_cur, cond)
            if has_ov:
                x1_hat = x + (1.0 - t_val) * v
                corr = self.cfg.rtc_guidance_weight * mask * (target_pad - x1_hat) / max(1.0 - t_val, 0.2)
                v = v + corr.clamp(-2.0, 2.0)
            if solver == "midpoint":
                t_mid_val = (i + 0.5) * dt
                t_mid = torch.full((1,), t_mid_val, device=device, dtype=cond.dtype)
                x_mid = x + 0.5 * dt * v
                v2 = pol.predict_velocity(x_mid, t_mid, cond)
                if has_ov:
                    x1_hat2 = x_mid + (1.0 - t_mid_val) * v2
                    corr2 = self.cfg.rtc_guidance_weight * mask * (target_pad - x1_hat2) / max(1.0 - t_mid_val, 0.2)
                    v2 = v2 + corr2.clamp(-2.0, 2.0)
                x = x + dt * v2
            else:
                x = x + dt * v
        return pol.unnormalize_action(x.to(torch.float32))

    @torch.inference_mode()
    def _sample_smolvla_rtc(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Real-Time Chunking (Black et al., 2025) prefix-guidance integrated into SmolVLA flow expert."""
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
        from lerobot.policies.utils import populate_queues
        from lerobot.utils.constants import (
            ACTION,
            OBS_LANGUAGE_ATTENTION_MASK,
            OBS_LANGUAGE_TOKENS,
        )

        pol = self.policy
        prepared = pol._prepare_batch(batch)
        pol._queues = populate_queues(pol._queues, prepared, exclude_keys=[ACTION])
        if len(self._action_queue) > 0:
            return torch.empty(0)

        model = pol.model
        images, img_masks = pol.prepare_images(prepared)
        state = pol.prepare_state(prepared)
        lang_tokens = prepared[OBS_LANGUAGE_TOKENS]
        lang_masks = prepared[OBS_LANGUAGE_ATTENTION_MASK]
        device = state.device

        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, state=state
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=model.config.use_cache,
        )

        num_steps = self.cfg.num_steps or model.config.num_steps
        dt = -1.0 / float(num_steps)  # SmolVLA flows from t=1 (noise) -> t=0 (data)
        x_t = model.sample_noise((1, model.config.chunk_size, model.config.max_action_dim), device)
        orig_dim = pol.config.action_feature.shape[0]
        prev_ov = self._prev_overlap
        has_ov = prev_ov is not None and prev_ov.shape[0] > 0
        if has_ov and prev_ov is not None:
            l_ov = min(prev_ov.shape[0], model.config.chunk_size)
            mask = torch.zeros((1, model.config.chunk_size, 1), device=device, dtype=x_t.dtype)
            decay = torch.pow(
                torch.tensor(self.cfg.rtc_soft_decay, device=device, dtype=x_t.dtype),
                torch.arange(l_ov, device=device, dtype=x_t.dtype),
            )
            mask[0, :l_ov, 0] = decay
            target_pad = torch.zeros_like(x_t)
            target_pad[0, :l_ov, :orig_dim] = prev_ov[:l_ov].to(device=device, dtype=x_t.dtype)

        time_val = 1.0
        for _ in range(num_steps):
            t_vec = torch.full((1,), time_val, dtype=torch.float32, device=device)
            v_t = model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=t_vec,
            )
            if has_ov:
                x0_hat = x_t - time_val * v_t
                corr = -self.cfg.rtc_guidance_weight * mask * (target_pad - x0_hat) / max(time_val, 0.25)
                v_t = v_t + corr.clamp(-2.0, 2.0)
            x_t = x_t + dt * v_t
            time_val += dt
        return x_t[:, :, :orig_dim]

    def select_action(
        self,
        obs: Any,
        *,
        state: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Select a single action (1, A) using CoFlow-Infer overlap-coherent chunking."""
        if self.backend == "coflow":
            # Keep observation queues synchronized on every step.
            assert state is not None
            n_obs = self.policy.config.n_obs_steps
            if len(self._obs_img_queue) == 0:
                for _ in range(n_obs):
                    self._obs_img_queue.append(obs)
                    self._obs_state_queue.append(state)
            else:
                self._obs_img_queue.popleft()
                self._obs_img_queue.append(obs)
                self._obs_state_queue.popleft()
                self._obs_state_queue.append(state)

            if len(self._action_queue) == 0:
                imgs_seq = torch.stack(list(self._obs_img_queue), dim=1)
                states_seq = torch.stack(list(self._obs_state_queue), dim=1)
                if self.cfg.use_rtc:
                    candidates_raw = self._sample_coflow_rtc(imgs_seq, states_seq, generator=generator)
                else:
                    candidates_raw = self.policy.sample_candidates(
                        imgs_seq,
                        states_seq,
                        num_candidates=self.cfg.num_candidates,
                        num_steps=self.cfg.num_steps,
                        solver=self.cfg.solver,
                        generator=generator,
                    )
                # Score coherence and smoothness in dimensionless normalized [-1, 1] action space
                candidates_norm = self.policy.normalize_action(candidates_raw)
                chosen_norm, exec_h, diag = select_coherent_chunk(
                    candidates_norm, self._prev_overlap, self.cfg
                )
                self._diag_history.append(diag)
                chosen = self.policy.unnormalize_action(chosen_norm)
                for k in range(exec_h):
                    self._action_queue.append(chosen[k : k + 1])
                self._prev_overlap = (
                    chosen_norm[exec_h:].detach().clone()
                    if exec_h < chosen_norm.shape[0]
                    else None
                )
            return self._action_queue.popleft()

        if self.backend == "diffusion":
            candidates = self._sample_diffusion_candidates(obs)
            if len(self._action_queue) == 0:
                chosen, exec_h, diag = select_coherent_chunk(candidates, self._prev_overlap, self.cfg)
                self._diag_history.append(diag)
                for k in range(exec_h):
                    self._action_queue.append(chosen[k : k + 1])
                self._prev_overlap = chosen[exec_h:].detach().clone() if exec_h < chosen.shape[0] else None
            return self._action_queue.popleft()

        if self.backend == "smolvla":
            candidates = (
                self._sample_smolvla_rtc(obs)
                if self.cfg.use_rtc
                else self._sample_smolvla_candidates(obs)
            )
            if len(self._action_queue) == 0:
                chosen, exec_h, diag = select_coherent_chunk(candidates, self._prev_overlap, self.cfg)
                self._diag_history.append(diag)
                for k in range(exec_h):
                    self._action_queue.append(chosen[k : k + 1])
                self._prev_overlap = chosen[exec_h:].detach().clone() if exec_h < chosen.shape[0] else None
            return self._action_queue.popleft()

        raise RuntimeError(f"Unknown backend: {self.backend}")
