"""Stage 2 Belief Student-Teacher, Gated Belief Decoder, Distillation, & ONNX Export (Miki et al. 2022).

Strictly matches Miki et al. 2022 Fig. 7C, Fig. 7D, SM S3, and SM S6:
- Student obs (301): proprio (93, Go2 LowState only, NO base_lin_vel) + noisy height scans (208).
- Teacher obs (354): proprio (93) + clean height scans (208) + privileged (53, incl. base_lin_vel & friction).
- Shared per-foot encoder g_e (52 -> [80, 60] -> 24, initialized from Teacher!).
- 2-layer GRU (189 -> 64) producing intermediate belief b'_t.
- Attention gate alpha = sigmoid(g_a(b'_t)) in R^96 (Miki Fig. 7C).
- Belief state b_t = g_b(b'_t) + pad(l_t^e * alpha, 24) in R^120.
- Policy head MLP ([proprio 93, belief 120] = 213 -> [256, 160, 128] -> 12, initialized from Teacher!).
- Gated Belief Decoder (Miki Fig. 7D):
    recon_h = dec_extero_out(b'_t) + noisy_scan * sigmoid(dec_extero_gate(b'_t))
    recon_p = dec_priv(b'_t)
- Loss: L_bc + 0.5 * (L_re_extero + L_re_priv), trained via DAgger + TBPTT (10 steps).
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn
from torch.distributions import Normal

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlDistillationStudentTeacherCfg,
)
from rsl_rl.algorithms import Distillation
from rsl_rl.networks import EmpiricalNormalization, MLP

from .perceptive_actor_critic import (
    FOOT_LATENT_DIM,
    NUM_FEET,
    PRIV_DIM,
    PRIV_LATENT_DIM,
    PROPRIO_DIM,
    SCAN_DIM,
    SCAN_PER_FOOT,
    TEACHER_OBS_DIM,
    PerceptiveEncoderNet,
)

STUDENT_OBS_DIM = PROPRIO_DIM + SCAN_DIM  # 301
EXTERO_LATENT_DIM = NUM_FEET * FOOT_LATENT_DIM  # 96
BELIEF_DIM = EXTERO_LATENT_DIM + PRIV_LATENT_DIM  # 120
GRU_HIDDEN = 64
GRU_LAYERS = 2


class WildBeliefStudentTeacher(nn.Module):
    """Miki 2022 Belief Encoder/Decoder Student + Frozen Privileged Teacher."""

    is_recurrent = True

    def __init__(
        self,
        obs,
        obs_groups,
        num_actions: int,
        student_obs_normalization: bool = True,
        teacher_obs_normalization: bool = True,
        student_hidden_dims: list[int] = [256, 160, 128],
        teacher_hidden_dims: list[int] = [256, 160, 128],
        activation: str = "lrelu",
        init_noise_std: float = 0.1,
        noise_std_type: str = "scalar",
        **kwargs,
    ):
        super().__init__()
        self.obs_groups = obs_groups
        self.loaded_teacher = False

        num_student_obs = sum(obs[g].shape[-1] for g in obs_groups["policy"])
        num_teacher_obs = sum(obs[g].shape[-1] for g in obs_groups["teacher"])
        if num_teacher_obs != num_student_obs + PRIV_DIM:
            raise ValueError(f"Expected teacher_obs ({num_teacher_obs}) == student_obs ({num_student_obs}) + PRIV_DIM ({PRIV_DIM})")
        proprio_dim = num_student_obs - SCAN_DIM
        if proprio_dim <= 0:
            raise ValueError(f"Invalid student obs dim {num_student_obs}")
        self.proprio_dim = proprio_dim
        self.student_obs_dim = num_student_obs
        self.teacher_obs_dim = num_teacher_obs

        # Normalizers
        self.student_obs_normalization = student_obs_normalization
        self.student_obs_normalizer = (
            EmpiricalNormalization(self.student_obs_dim) if student_obs_normalization else nn.Identity()
        )
        self.teacher_obs_normalization = teacher_obs_normalization
        self.teacher_obs_normalizer = (
            EmpiricalNormalization(self.teacher_obs_dim) if teacher_obs_normalization else nn.Identity()
        )

        # --- Student Belief Encoder (Miki Fig. 7C) ---
        self.foot_encoder = MLP(SCAN_PER_FOOT, FOOT_LATENT_DIM, [80, 60], activation)
        self.gru = nn.GRU(self.proprio_dim + EXTERO_LATENT_DIM, GRU_HIDDEN, num_layers=GRU_LAYERS, batch_first=True)
        # Attention gate alpha = sigmoid(g_a(b'_t))
        self.g_a = MLP(GRU_HIDDEN, EXTERO_LATENT_DIM, [64, 64], activation)
        # Belief projection g_b(b'_t) -> 120
        self.g_b = MLP(GRU_HIDDEN, BELIEF_DIM, [64, 64], activation)
        # Main policy head ([proprio, belief 120] -> num_actions)
        self.policy_head = MLP(self.proprio_dim + BELIEF_DIM, num_actions, student_hidden_dims, activation)

        # --- Gated Belief Decoder (Miki Fig. 7D, training & introspection only) ---
        self.dec_extero_gate = MLP(GRU_HIDDEN, SCAN_DIM, [64, 64], activation)
        self.dec_extero_out = MLP(GRU_HIDDEN, SCAN_DIM, [128, 128], activation)
        self.dec_priv = MLP(GRU_HIDDEN, PRIV_DIM, [64, 64], activation)

        # --- Frozen Teacher ---
        self.teacher_actor = PerceptiveEncoderNet(num_actions, teacher_hidden_dims, activation, proprio_dim=self.proprio_dim)
        for p in self.teacher_actor.parameters():
            p.requires_grad_(False)
        for p in self.teacher_obs_normalizer.parameters():
            p.requires_grad_(False)

        # Action noise (used during DAgger rollout)
        self.noise_std_type = noise_std_type
        if noise_std_type == "scalar":
            self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        else:
            self.log_std = nn.Parameter(torch.log(init_noise_std * torch.ones(num_actions)))
        self.distribution = None
        Normal.set_default_validate_args(False)

        self.hidden: torch.Tensor | None = None
        self._frozen_student_norm: bool = False

    def get_student_obs(self, obs) -> torch.Tensor:
        return torch.cat([obs[g] for g in self.obs_groups["policy"]], dim=-1)

    def get_teacher_obs(self, obs) -> torch.Tensor:
        return torch.cat([obs[g] for g in self.obs_groups["teacher"]], dim=-1)

    def _init_hidden(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(GRU_LAYERS, batch, GRU_HIDDEN, device=device)

    def _student_forward(self, obs):
        raw_x = self.get_student_obs(obs).clone()
        raw_scans = raw_x[:, self.proprio_dim:self.student_obs_dim]
        x = self.student_obs_normalizer(raw_x)

        batch = x.shape[0]
        proprio = x[:, :self.proprio_dim]
        scans = x[:, self.proprio_dim:self.student_obs_dim].reshape(batch * NUM_FEET, SCAN_PER_FOOT)
        l_e = self.foot_encoder(scans).reshape(batch, EXTERO_LATENT_DIM)

        if self.hidden is None or self.hidden.shape[1] != batch:
            self.hidden = self._init_hidden(batch, x.device)
        gru_in = torch.cat([proprio, l_e], dim=-1).unsqueeze(1)
        gru_out, self.hidden = self.gru(gru_in, self.hidden)
        b_prime = gru_out[:, -1]

        # Fig. 7C: alpha = sigmoid(g_a(b'_t)), b_t = g_b(b'_t) + pad(l_e * alpha)
        alpha = torch.sigmoid(self.g_a(b_prime))
        gated_e = l_e * alpha
        pad = torch.zeros(batch, PRIV_LATENT_DIM, device=x.device, dtype=x.dtype)
        belief = self.g_b(b_prime) + torch.cat([gated_e, pad], dim=-1)

        mean = self.policy_head(torch.cat([proprio, belief], dim=-1))

        # Fig. 7D: gated skip connection on raw noisy height scan for reconstruction
        dec_alpha = torch.sigmoid(self.dec_extero_gate(b_prime))
        recon_h = self.dec_extero_out(b_prime) + raw_scans * dec_alpha
        recon_p = self.dec_priv(b_prime)
        return mean, recon_h, recon_p, belief

    def forward_student(self, obs):
        return self._student_forward(obs)

    # --- Distribution & Action API ---
    def update_distribution(self, mean: torch.Tensor):
        if self.noise_std_type == "scalar":
            std = torch.clamp(self.std, 0.01, 0.5).expand_as(mean)
        else:
            std = torch.exp(self.log_std).clamp(0.01, 0.5).expand_as(mean)
        self.distribution = Normal(mean, std)

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def act(self, obs):
        mean, _, _, _ = self._student_forward(obs)
        self.update_distribution(mean)
        return self.distribution.sample()

    def act_inference(self, obs):
        mean, _, _, _ = self._student_forward(obs)
        return mean

    def evaluate(self, obs):
        teacher_obs = self.teacher_obs_normalizer(self.get_teacher_obs(obs))
        with torch.no_grad():
            return self.teacher_actor(teacher_obs)

    # --- Recurrent state management ---
    def reset(self, dones=None, hidden_states=None):
        if hidden_states is not None:
            self.hidden = hidden_states.clone()
        elif dones is not None and self.hidden is not None:
            mask = (~dones.bool()).view(1, -1, 1)
            self.hidden = self.hidden * mask

    def detach_hidden_states(self, dones=None):
        if self.hidden is None:
            return
        self.hidden = self.hidden.detach().clone()
        if dones is not None:
            mask = (~dones.bool()).view(1, -1, 1)
            self.hidden = self.hidden * mask

    def get_hidden_states(self):
        return self.hidden

    def update_normalization(self, obs):
        if self.student_obs_normalization and not self._frozen_student_norm:
            self.student_obs_normalizer.update(self.get_student_obs(obs))

    # --- Teacher loading & weight initialization (Miki 2022) ---
    def load_teacher(self, path: str, init_student_from_teacher: bool = True):
        data = torch.load(path, map_location="cpu", weights_only=False)
        state = data.get("model_state_dict", data)
        actor_state = {k[len("actor.") :]: v for k, v in state.items() if k.startswith("actor.")}
        norm_state = {
            k[len("actor_obs_normalizer.") :]: v
            for k, v in state.items()
            if k.startswith("actor_obs_normalizer.")
        }
        self.teacher_actor.load_state_dict(actor_state, strict=True)
        if norm_state and self.teacher_obs_normalization:
            self.teacher_obs_normalizer.load_state_dict(norm_state)

        # Initialize Student's shared foot_encoder, policy_head, and student normalizer (first 301 dims)
        # directly from Teacher as in Miki 2022!
        if init_student_from_teacher:
            self.foot_encoder.load_state_dict(self.teacher_actor.foot_encoder.state_dict())
            self.policy_head.load_state_dict(self.teacher_actor.head.state_dict())
            if norm_state and self.student_obs_normalization:
                with torch.no_grad():
                    self.student_obs_normalizer._mean.copy_(
                        self.teacher_obs_normalizer._mean[:, :self.student_obs_dim]
                    )
                    self.student_obs_normalizer._var.copy_(
                        self.teacher_obs_normalizer._var[:, :self.student_obs_dim]
                    )
                    self.student_obs_normalizer._std.copy_(
                        self.teacher_obs_normalizer._std[:, :self.student_obs_dim]
                    )
                    self.student_obs_normalizer.count.copy_(self.teacher_obs_normalizer.count)
                self._frozen_student_norm = True
                for p in self.student_obs_normalizer.parameters():
                    p.requires_grad_(False)
                self.student_obs_normalizer.eval()
            print("Initialized student foot_encoder, policy_head, and FROZEN obs normalizer from teacher!")

        self.teacher_actor.eval()
        self.teacher_obs_normalizer.eval()
        self.loaded_teacher = True
        print(f"Teacher loaded from {path}")

    def student_parameters(self):
        for name, p in self.named_parameters():
            if not name.startswith("teacher_actor") and not name.startswith("teacher_obs_normalizer"):
                yield p

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher_actor.eval()
        self.teacher_obs_normalizer.eval()
        if self._frozen_student_norm and self.student_obs_normalization:
            self.student_obs_normalizer.eval()
        return self


class WildStudentDeployWrapper(nn.Module):
    """Self-contained ONNX/JIT deployment wrapper with obs normalizer baked in.

    Inputs:
      obs:    (1, 301) float32  [proprio 93 | height_scans 208]
      h_in:   (2, 1, 64) float32 GRU hidden state
    Outputs:
      action: (1, 12) float32
      h_out:  (2, 1, 64) float32 next GRU hidden state
    """

    def __init__(self, model: WildBeliefStudentTeacher):
        super().__init__()
        self.proprio_dim = model.proprio_dim
        self.student_obs_dim = model.student_obs_dim
        self.normalizer = model.student_obs_normalizer
        self.foot_encoder = model.foot_encoder
        self.gru = model.gru
        self.g_a = model.g_a
        self.g_b = model.g_b
        self.policy_head = model.policy_head

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.normalizer(obs)
        batch = x.shape[0]
        proprio = x[:, :self.proprio_dim]
        scans = x[:, self.proprio_dim:self.student_obs_dim].reshape(batch * NUM_FEET, SCAN_PER_FOOT)
        l_e = self.foot_encoder(scans).reshape(batch, EXTERO_LATENT_DIM)

        gru_out, h_out = self.gru(torch.cat([proprio, l_e], dim=-1).unsqueeze(1), h_in)
        b_prime = gru_out[:, -1]

        alpha = torch.sigmoid(self.g_a(b_prime))
        gated_e = l_e * alpha
        pad = torch.zeros(batch, PRIV_LATENT_DIM, device=x.device, dtype=x.dtype)
        belief = self.g_b(b_prime) + torch.cat([gated_e, pad], dim=-1)
        action = self.policy_head(torch.cat([proprio, belief], dim=-1))
        return action, h_out


def export_wild_student_onnx(model: WildBeliefStudentTeacher, export_dir: str, filename: str = "student_policy.onnx"):
    """Export the belief student policy (with normalizer + GRU state I/O) to ONNX."""
    os.makedirs(export_dir, exist_ok=True)
    wrapper = WildStudentDeployWrapper(model).to("cpu").eval()
    dummy_obs = torch.zeros(1, model.student_obs_dim, dtype=torch.float32)
    dummy_h = torch.zeros(GRU_LAYERS, 1, GRU_HIDDEN, dtype=torch.float32)
    out_path = os.path.join(export_dir, filename)
    torch.onnx.export(
        wrapper,
        (dummy_obs, dummy_h),
        out_path,
        input_names=["obs", "h_in"],
        output_names=["action", "h_out"],
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Exported student ONNX to {out_path}")
    return out_path


class WildBeliefDistillation(Distillation):
    """Miki 2022 distillation: L = L_bc + 0.5 * (L_re_extero + L_re_priv) with TBPTT."""

    def update(self):
        self.num_updates += 1
        mean_bc = 0.0
        mean_re_h = 0.0
        mean_re_p = 0.0
        loss = 0.0
        cnt = 0

        for _ in range(self.num_learning_epochs):
            self.policy.reset(hidden_states=self.last_hidden_states)
            self.policy.detach_hidden_states()
            for obs, _, privileged_actions, dones in self.storage.generator():
                actions, recon_h, recon_p, _ = self.policy.forward_student(obs)

                teacher_obs = self.policy.get_teacher_obs(obs)
                p_dim = self.policy.proprio_dim
                clean_h = teacher_obs[:, p_dim : p_dim + SCAN_DIM].detach().clone()
                priv = teacher_obs[:, p_dim + SCAN_DIM : self.policy.teacher_obs_dim].detach().clone()

                bc_loss = self.loss_fn(actions, privileged_actions.clone())
                re_h_loss = self.loss_fn(recon_h, clean_h)
                re_p_loss = self.loss_fn(recon_p, priv)

                loss = loss + bc_loss + 0.5 * (re_h_loss + re_p_loss)
                mean_bc += bc_loss.item()
                mean_re_h += re_h_loss.item()
                mean_re_p += re_p_loss.item()
                cnt += 1

                if cnt % self.gradient_length == 0:
                    self.optimizer.zero_grad()
                    loss.backward()
                    if self.is_multi_gpu:
                        self.reduce_parameters()
                    if self.max_grad_norm:
                        nn.utils.clip_grad_norm_(list(self.policy.student_parameters()), self.max_grad_norm)
                    self.optimizer.step()
                    self.policy.detach_hidden_states()
                    loss = 0.0

                self.policy.reset(dones.view(-1))
                self.policy.detach_hidden_states(dones.view(-1))

        # Flush any remaining partial TBPTT chunk
        if isinstance(loss, torch.Tensor):
            self.optimizer.zero_grad()
            loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            if self.max_grad_norm:
                nn.utils.clip_grad_norm_(list(self.policy.student_parameters()), self.max_grad_norm)
            self.optimizer.step()
            self.policy.detach_hidden_states()

        self.storage.clear()
        self.last_hidden_states = self.policy.get_hidden_states()
        self.policy.detach_hidden_states()

        denom = max(cnt, 1)
        return {
            "behavior": mean_bc / denom,
            "recon_height": mean_re_h / denom,
            "recon_priv": mean_re_p / denom,
        }


# Register into rsl_rl.runners.distillation_runner eval namespace
import rsl_rl.runners.distillation_runner as _rsl_distill_runner  # noqa: E402

_rsl_distill_runner.WildBeliefStudentTeacher = WildBeliefStudentTeacher
_rsl_distill_runner.WildBeliefDistillation = WildBeliefDistillation


@configclass
class PerceptiveStudentDistillRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 400
    max_iterations = 400
    save_interval = 25
    experiment_name = "go2_perceptive_student"
    obs_groups = {"policy": ["policy"], "teacher": ["teacher"]}

    policy = RslRlDistillationStudentTeacherCfg(
        class_name="WildBeliefStudentTeacher",
        init_noise_std=0.05,
        student_obs_normalization=True,
        teacher_obs_normalization=True,
        student_hidden_dims=[256, 160, 128],
        teacher_hidden_dims=[256, 160, 128],
        activation="lrelu",
    )

    algorithm = RslRlDistillationAlgorithmCfg(
        class_name="WildBeliefDistillation",
        num_learning_epochs=2,
        learning_rate=5.0e-4,
        gradient_length=25,
        max_grad_norm=1.0,
        loss_type="mse",
    )
