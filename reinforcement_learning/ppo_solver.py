from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Torch thread configuration
#
# On Windows, scientific Python stacks can sometimes load multiple OpenMP
# runtimes (NumPy MKL + torch), which may crash at shutdown.
#
# We default torch intra/inter-op threads to 1 unless overridden, which also
# improves reproducibility and avoids oversubscription.
# -----------------------------------------------------------------------------

def _configure_torch_threads() -> None:
    try:
        n_intra = int(os.environ.get("NURSE_TORCH_NUM_THREADS", "1"))
        n_inter = int(os.environ.get("NURSE_TORCH_NUM_INTEROP_THREADS", str(n_intra)))
        # These must be called before torch's thread pools are heavily used.
        torch.set_num_threads(max(1, n_intra))
        torch.set_num_interop_threads(max(1, n_inter))
    except Exception:
        # Best-effort only.
        pass


_configure_torch_threads()

from nurse_rostering.evaluator import (
    COVER_OVER_MULT,
    COVER_UNDER_MULT,
    P_DAYS_OFF_VIOLATED,
    P_FORBIDDEN_SUCCESSION,
    PREFERENCE_MULT,
    evaluate,
)
from nurse_rostering.instance import NurseRosteringInstance
from nurse_rostering.neat_interface import BuilderCache, compute_state_features


Action = int  # index in action list


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name, None)
    if v is None:
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "y", "on")


def _cosine_anneal(start: float, end: float, frac: float) -> float:
    frac = float(min(max(frac, 0.0), 1.0))
    return float(end) + 0.5 * (float(start) - float(end)) * (1.0 + math.cos(math.pi * frac))


@dataclass
class PPOConfig:
    # --- training budget ---
    total_timesteps: int = 200_000
    n_envs: int = 8
    rollout_steps: int = 2048  # collected across all envs (so per-env is rollout_steps/n_envs)
    update_epochs: int = 10
    minibatch_size: int = 256

    # --- PPO hyperparams ---
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.20
    vf_coef: float = 0.50
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    learning_rate: float = 3e-4

    # --- exploration schedule (entropy coefficient anneal) ---
    ent_schedule: str = "constant"  # constant|cosine
    ent_start: float = 0.01
    ent_end: float = 0.001

    # --- masking (v1) ---
    masking_enabled: bool = True
    mask_planned_off: bool = True
    mask_forbidden_successions: bool = True

    # --- misc ---
    seed: int = 0
    device: str = "cpu"
    hidden_sizes: Tuple[int, int] = (128, 128)


class NurseRosteringEnv:
    """A lightweight sequential environment that reuses your decoder/build logic.

    - Decision order: day-by-day, nurse-by-nurse.
    - Observation: compute_state_features(..., cache=BuilderCache)
    - Action space: ["Off"] + shift_ids
    - Reward: exact decomposition so episode return == -evaluate(schedule)
      We assign step rewards for:
        * coverage (at end-of-day)
        * preferences (immediate)
        * planned days off violated (immediate)
        * forbidden successions (immediate; depends on previous day)
      and at terminal we add the remaining penalty components so that
        sum(rewards) == -total_penalty
    """

    def __init__(
        self,
        inst: NurseRosteringInstance,
        *,
        seed: int = 0,
        masking_enabled: bool = True,
        mask_planned_off: bool = True,
        mask_forbidden_successions: bool = True,
    ):
        self.inst = inst
        self.nurse_ids = list(inst.nurse_ids)
        self.N = len(self.nurse_ids)
        self.H = int(inst.horizon)
        self.shift_ids = list(inst.shifts.keys())
        self.actions: List[str] = ["Off"] + self.shift_ids
        self.A = len(self.actions)

        self.masking_enabled = masking_enabled
        self.mask_planned_off = mask_planned_off
        self.mask_forbidden_successions = mask_forbidden_successions

        # If runner set env vars for masking, respect them.
        if os.environ.get("NURSE_DECODER_MASKING") is not None:
            self.masking_enabled = _env_bool("NURSE_DECODER_MASKING", self.masking_enabled)
        if os.environ.get("NURSE_MASK_PLANNED_OFF") is not None:
            self.mask_planned_off = _env_bool("NURSE_MASK_PLANNED_OFF", self.mask_planned_off)
        if os.environ.get("NURSE_MASK_FORBIDDEN_SUCCESSIONS") is not None:
            self.mask_forbidden_successions = _env_bool(
                "NURSE_MASK_FORBIDDEN_SUCCESSIONS", self.mask_forbidden_successions
            )

        # Planned off days map (evaluator uses inst.days_off)
        self.planned_off: List[set[int]] = []
        days_off_map = getattr(inst, "days_off", {}) or {}
        for nid in self.nurse_ids:
            v = days_off_map.get(nid, set())
            self.planned_off.append(set(v) if isinstance(v, (set, list, tuple)) else set())

        # Fast preference lookup tables
        id_to_idx = {nid: i for i, nid in enumerate(self.nurse_ids)}
        self.on_req: Dict[Tuple[int, int], List[Tuple[str, int]]] = {}
        self.off_req: Dict[Tuple[int, int], List[Tuple[str, int]]] = {}

        for req in getattr(inst, "shift_on_requests", []) or []:
            ni = id_to_idx.get(req.nurse, None)
            if ni is None:
                continue
            self.on_req.setdefault((ni, int(req.day)), []).append((str(req.shift), int(req.weight)))

        for req in getattr(inst, "shift_off_requests", []) or []:
            ni = id_to_idx.get(req.nurse, None)
            if ni is None:
                continue
            self.off_req.setdefault((ni, int(req.day)), []).append((str(req.shift), int(req.weight)))

        self.rng = random.Random(int(seed))
        self._seed = int(seed)

        # Mutable episode state
        self.schedule: List[List[str]] = []
        self.cache: BuilderCache
        self.day: int
        self.nurse_idx: int
        self.done: bool

        self.accounted_penalty: int

        self.reset()

    @property
    def obs_dim(self) -> int:
        # compute_state_features returns 69 as per your interface
        return 69

    def reset(self) -> Tuple[np.ndarray, np.ndarray]:
        self.rng = random.Random(self._seed)

        self.schedule = [["Off" for _ in range(self.H)] for _ in range(self.N)]
        self.cache = BuilderCache.init_from_instance(self.inst)
        self.day = 0
        self.nurse_idx = 0
        self.done = False
        self.accounted_penalty = 0

        self.cache.reset_day_prefix()

        obs = self._get_obs()
        mask = self._get_action_mask()
        return obs, mask

    def _get_obs(self) -> np.ndarray:
        feats = compute_state_features(self.schedule, self.inst, self.nurse_idx, self.day, cache=self.cache)
        arr = np.asarray(feats, dtype=np.float32)
        if arr.shape[0] != self.obs_dim:
            # safety (shouldn't happen)
            if arr.shape[0] > self.obs_dim:
                arr = arr[: self.obs_dim]
            else:
                arr = np.pad(arr, (0, self.obs_dim - arr.shape[0]), mode="constant")
        return arr

    def _get_action_mask(self) -> np.ndarray:
        # Always allow Off.
        allowed = np.ones((self.A,), dtype=np.bool_)
        allowed[0] = True

        if not self.masking_enabled:
            return allowed

        if self.mask_planned_off and (self.day in self.planned_off[self.nurse_idx]):
            allowed[1:] = False

        if self.mask_forbidden_successions and self.day > 0:
            yday = self.schedule[self.nurse_idx][self.day - 1]
            if yday != "Off" and yday in self.inst.shifts:
                forbidden_next = getattr(self.inst.shifts[yday], "forbidden_next", []) or []
                forbidden_set = set(map(str, forbidden_next))
                for ai in range(1, self.A):
                    if self.actions[ai] in forbidden_set:
                        allowed[ai] = False

        # Safety: if everything but Off is masked, Off remains.
        if not allowed.any():
            allowed[:] = False
            allowed[0] = True
        return allowed

    def step(self, action: Action) -> Tuple[np.ndarray, float, bool, Dict[str, Any], np.ndarray]:
        if self.done:
            raise RuntimeError("step() called on a finished episode; call reset().")

        # clamp action index
        a = int(action)
        if a < 0:
            a = 0
        if a >= self.A:
            a = self.A - 1
        act = self.actions[a]

        # Apply action
        self.schedule[self.nurse_idx][self.day] = act

        # --- immediate penalties (exact) ---
        r = 0.0

        # Planned days off violated
        if self.day in self.planned_off[self.nurse_idx] and act != "Off":
            self.accounted_penalty += int(P_DAYS_OFF_VIOLATED)
            r -= float(P_DAYS_OFF_VIOLATED)

        # Forbidden successions (depends on previous day)
        if self.day > 0:
            yday = self.schedule[self.nurse_idx][self.day - 1]
            if yday != "Off" and act != "Off" and yday in self.inst.shifts:
                forbidden_next = getattr(self.inst.shifts[yday], "forbidden_next", []) or []
                if act in set(map(str, forbidden_next)):
                    self.accounted_penalty += int(P_FORBIDDEN_SUCCESSION)
                    r -= float(P_FORBIDDEN_SUCCESSION)

        # Preferences: SHIFT_ON and SHIFT_OFF requests
        key = (self.nurse_idx, self.day)
        if key in self.on_req:
            for need_shift, w in self.on_req[key]:
                if act != need_shift:
                    pen = int(w) * int(PREFERENCE_MULT)
                    self.accounted_penalty += pen
                    r -= float(pen)
        if key in self.off_req:
            for forbid_shift, w in self.off_req[key]:
                if act == forbid_shift:
                    pen = int(w) * int(PREFERENCE_MULT)
                    self.accounted_penalty += pen
                    r -= float(pen)

        # --- update incremental cache (for features) ---
        yday_act = self.schedule[self.nurse_idx][self.day - 1] if self.day > 0 else "Off"
        # cache needs min/max consecutive work
        staff_member = self.inst.staff[self.nurse_ids[self.nurse_idx]]
        min_consec_work = int(getattr(staff_member, "min_consec_shifts", 0) or 0)
        max_consec_work = int(getattr(staff_member, "max_consec_shifts", 0) or 0)

        self.cache.update_after_assignment(
            self.inst,
            nurse_idx=self.nurse_idx,
            day=self.day,
            act=act,
            min_consec_work=min_consec_work,
            max_consec_work=max_consec_work,
            planned_set_for_nurse=self.planned_off[self.nurse_idx],
            yday=yday_act,
        )

        # --- advance pointer (day-by-day, nurse-by-nurse) ---
        end_of_day = (self.nurse_idx == self.N - 1)
        if end_of_day:
            # Coverage reward for this completed day (exact)
            cover_pen = self._coverage_penalty_for_day(self.day)
            if cover_pen != 0:
                self.accounted_penalty += int(cover_pen)
                r -= float(cover_pen)

            # before moving to next day, refresh min-minutes reachability flags
            self.cache.refresh_min_minutes_impossible(day_next=self.day + 1)

            self.day += 1
            self.nurse_idx = 0
            if self.day < self.H:
                self.cache.reset_day_prefix()
        else:
            self.nurse_idx += 1

        # --- terminal ---
        if self.day >= self.H:
            self.done = True
            total, breakdown = evaluate(self.schedule, self.inst, return_breakdown=True)
            remaining = int(total) - int(self.accounted_penalty)
            if remaining != 0:
                r -= float(remaining)
            info = {
                "total_penalty": int(total),
                "breakdown": breakdown,
                "accounted": int(self.accounted_penalty),
                "remaining": int(remaining),
            }
            obs = np.zeros((self.obs_dim,), dtype=np.float32)
            mask = np.ones((self.A,), dtype=np.bool_)
            return obs, float(r), True, info, mask

        obs = self._get_obs()
        mask = self._get_action_mask()
        info: Dict[str, Any] = {}
        return obs, float(r), False, info, mask

    def _coverage_penalty_for_day(self, day: int) -> int:
        pen = 0
        for sid in self.shift_ids:
            assigned = 0
            for n in range(self.N):
                if self.schedule[n][day] == sid:
                    assigned += 1

            cover_req = self.inst.cover.get((day, sid), None)
            if cover_req is None:
                continue
            req = int(cover_req.required)
            if assigned < req:
                missing = req - assigned
                pen += missing * int(cover_req.under_penalty) * int(COVER_UNDER_MULT)
            elif assigned > req:
                extra = assigned - req
                pen += extra * int(cover_req.over_penalty) * int(COVER_OVER_MULT)
        return int(pen)


class MaskedActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: Tuple[int, int] = (128, 128)):
        super().__init__()
        h1, h2 = hidden_sizes
        self.fc1 = nn.Linear(obs_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.pi = nn.Linear(h2, act_dim)
        self.v = nn.Linear(h2, 1)

        # Orthogonal init tends to help PPO stability
        for m in [self.fc1, self.fc2, self.pi, self.v]:
            nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
            nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.pi.weight, gain=0.01)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.tanh(self.fc1(obs))
        x = F.tanh(self.fc2(x))
        logits = self.pi(x)
        value = self.v(x).squeeze(-1)
        return logits, value


def _masked_categorical(logits: torch.Tensor, mask: torch.Tensor) -> torch.distributions.Categorical:
    # mask: bool tensor, True means allowed
    very_neg = torch.tensor(-1e9, device=logits.device, dtype=logits.dtype)
    masked_logits = torch.where(mask, logits, very_neg)
    return torch.distributions.Categorical(logits=masked_logits)


class PPOSolver:
    """PPO baseline that reuses your sequential schedule builder, features, and evaluator."""

    def __init__(
        self,
        inst: NurseRosteringInstance,
        *,
        config: Optional[PPOConfig] = None,
    ):
        self.inst = inst
        self.cfg = config or PPOConfig()

        # Respect masking env vars if present
        if os.environ.get("NURSE_DECODER_MASKING") is not None:
            self.cfg.masking_enabled = _env_bool("NURSE_DECODER_MASKING", self.cfg.masking_enabled)
        if os.environ.get("NURSE_MASK_PLANNED_OFF") is not None:
            self.cfg.mask_planned_off = _env_bool("NURSE_MASK_PLANNED_OFF", self.cfg.mask_planned_off)
        if os.environ.get("NURSE_MASK_FORBIDDEN_SUCCESSIONS") is not None:
            self.cfg.mask_forbidden_successions = _env_bool(
                "NURSE_MASK_FORBIDDEN_SUCCESSIONS", self.cfg.mask_forbidden_successions
            )

        self.device = torch.device(self.cfg.device)
        self.envs: List[NurseRosteringEnv] = []
        for i in range(int(self.cfg.n_envs)):
            self.envs.append(
                NurseRosteringEnv(
                    inst,
                    seed=int(self.cfg.seed) + 1000 * i,
                    masking_enabled=bool(self.cfg.masking_enabled),
                    mask_planned_off=bool(self.cfg.mask_planned_off),
                    mask_forbidden_successions=bool(self.cfg.mask_forbidden_successions),
                )
            )

        obs_dim = self.envs[0].obs_dim
        act_dim = self.envs[0].A
        self.model = MaskedActorCritic(obs_dim, act_dim, hidden_sizes=self.cfg.hidden_sizes).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=float(self.cfg.learning_rate))

        # Best seen
        self.best_penalty: float = float("inf")
        self.best_schedule: List[List[str]] = [["Off" for _ in range(inst.horizon)] for _ in inst.nurse_ids]
        self.best_breakdown: Dict[str, int] = {}

        # seeds
        random.seed(int(self.cfg.seed))
        np.random.seed(int(self.cfg.seed))
        torch.manual_seed(int(self.cfg.seed))

    def train(self, verbose: bool = True) -> Tuple[List[List[str]], float, Dict[str, int]]:
        cfg = self.cfg
        n_envs = int(cfg.n_envs)
        rollout_steps = int(cfg.rollout_steps)
        if rollout_steps < n_envs:
            rollout_steps = n_envs

        # Per-env current state
        obs = np.zeros((n_envs, self.envs[0].obs_dim), dtype=np.float32)
        masks = np.zeros((n_envs, self.envs[0].A), dtype=np.bool_)
        for i, env in enumerate(self.envs):
            o, m = env.reset()
            obs[i] = o
            masks[i] = m

        steps_collected = 0
        updates = 0
        t0 = time.perf_counter()

        # rollout storage
        obs_buf = np.zeros((rollout_steps, n_envs, self.envs[0].obs_dim), dtype=np.float32)
        mask_buf = np.zeros((rollout_steps, n_envs, self.envs[0].A), dtype=np.bool_)
        act_buf = np.zeros((rollout_steps, n_envs), dtype=np.int64)
        logp_buf = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        rew_buf = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        done_buf = np.zeros((rollout_steps, n_envs), dtype=np.float32)
        val_buf = np.zeros((rollout_steps, n_envs), dtype=np.float32)

        while steps_collected < int(cfg.total_timesteps):
            # entropy schedule
            frac = steps_collected / max(int(cfg.total_timesteps) - 1, 1)
            if cfg.ent_schedule == "constant":
                ent_coef = float(cfg.ent_start)
            else:
                ent_coef = _cosine_anneal(float(cfg.ent_start), float(cfg.ent_end), frac)

            # --- collect rollout ---
            used_T = 0
            for t in range(rollout_steps):
                obs_buf[t] = obs
                mask_buf[t] = masks

                obs_t = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
                mask_t = torch.as_tensor(masks, device=self.device, dtype=torch.bool)

                with torch.no_grad():
                    logits, values = self.model(obs_t)
                    dist = _masked_categorical(logits, mask_t)
                    actions = dist.sample()
                    logp = dist.log_prob(actions)

                act = actions.cpu().numpy().astype(np.int64)
                obs_next = np.zeros_like(obs)
                masks_next = np.zeros_like(masks)
                rews = np.zeros((n_envs,), dtype=np.float32)
                dones = np.zeros((n_envs,), dtype=np.float32)

                for i, env in enumerate(self.envs):
                    o2, r, d, info, m2 = env.step(int(act[i]))
                    obs_next[i] = o2
                    masks_next[i] = m2
                    rews[i] = float(r)
                    dones[i] = 1.0 if d else 0.0

                    if d:
                        total_pen = float(info.get("total_penalty", 0.0))
                        if total_pen < self.best_penalty:
                            self.best_penalty = total_pen
                            self.best_schedule = [row[:] for row in env.schedule]
                            self.best_breakdown = dict(info.get("breakdown", {}) or {})

                        # reset env
                        o_reset, m_reset = env.reset()
                        obs_next[i] = o_reset
                        masks_next[i] = m_reset

                obs = obs_next
                masks = masks_next

                act_buf[t] = act
                logp_buf[t] = logp.cpu().numpy().astype(np.float32)
                rew_buf[t] = rews
                done_buf[t] = dones
                val_buf[t] = values.cpu().numpy().astype(np.float32)

                steps_collected += n_envs
                used_T = t + 1
                if steps_collected >= int(cfg.total_timesteps):
                    break

            # bootstrap values
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
                _, last_values = self.model(obs_t)
                last_values = last_values.cpu().numpy().astype(np.float32)

            # --- compute GAE advantages/returns (only over used_T steps) ---
            if used_T <= 0:
                break

            adv = np.zeros_like(rew_buf[:used_T])
            lastgaelam = np.zeros((n_envs,), dtype=np.float32)
            for t in reversed(range(used_T)):
                if t == used_T - 1:
                    nextnonterminal = 1.0 - done_buf[t]
                    nextvalues = last_values
                else:
                    nextnonterminal = 1.0 - done_buf[t + 1]
                    nextvalues = val_buf[t + 1]
                delta = rew_buf[t] + float(cfg.gamma) * nextvalues * nextnonterminal - val_buf[t]
                lastgaelam = delta + float(cfg.gamma) * float(cfg.gae_lambda) * nextnonterminal * lastgaelam
                adv[t] = lastgaelam
            returns = adv + val_buf[:used_T]

            # flatten
            b_obs = obs_buf[:used_T].reshape(-1, obs_buf.shape[-1])
            b_mask = mask_buf[:used_T].reshape(-1, mask_buf.shape[-1])
            b_act = act_buf[:used_T].reshape(-1)
            b_logp = logp_buf[:used_T].reshape(-1)
            b_adv = adv.reshape(-1)
            b_ret = returns.reshape(-1)
            b_val = val_buf[:used_T].reshape(-1)

            # normalize advantages
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            # --- PPO updates ---
            batch_size = b_obs.shape[0]
            mb = int(cfg.minibatch_size)
            if mb <= 0:
                mb = 256
            mb = min(mb, batch_size)

            idxs = np.arange(batch_size)
            for _ in range(int(cfg.update_epochs)):
                np.random.shuffle(idxs)
                for start in range(0, batch_size, mb):
                    end = start + mb
                    mb_idx = idxs[start:end]

                    obs_t = torch.as_tensor(b_obs[mb_idx], device=self.device, dtype=torch.float32)
                    mask_t = torch.as_tensor(b_mask[mb_idx], device=self.device, dtype=torch.bool)
                    act_t = torch.as_tensor(b_act[mb_idx], device=self.device, dtype=torch.int64)
                    old_logp_t = torch.as_tensor(b_logp[mb_idx], device=self.device, dtype=torch.float32)
                    adv_t = torch.as_tensor(b_adv[mb_idx], device=self.device, dtype=torch.float32)
                    ret_t = torch.as_tensor(b_ret[mb_idx], device=self.device, dtype=torch.float32)
                    old_val_t = torch.as_tensor(b_val[mb_idx], device=self.device, dtype=torch.float32)

                    logits, values = self.model(obs_t)
                    dist = _masked_categorical(logits, mask_t)
                    logp = dist.log_prob(act_t)
                    entropy = dist.entropy().mean()

                    ratio = torch.exp(logp - old_logp_t)
                    surr1 = ratio * adv_t
                    surr2 = torch.clamp(ratio, 1.0 - float(cfg.clip_range), 1.0 + float(cfg.clip_range)) * adv_t
                    policy_loss = -torch.min(surr1, surr2).mean()

                    # value clip
                    vpred = values
                    vpred_clipped = old_val_t + torch.clamp(
                        vpred - old_val_t, -float(cfg.clip_range), float(cfg.clip_range)
                    )
                    vf_loss1 = (vpred - ret_t) ** 2
                    vf_loss2 = (vpred_clipped - ret_t) ** 2
                    value_loss = 0.5 * torch.max(vf_loss1, vf_loss2).mean()

                    loss = policy_loss + float(cfg.vf_coef) * value_loss - float(ent_coef) * entropy

                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), float(cfg.max_grad_norm))
                    self.opt.step()

            updates += 1

            if verbose and updates % 10 == 0:
                dt = time.perf_counter() - t0
                print(
                    f"[PPO] steps={steps_collected} updates={updates} best_penalty={self.best_penalty:.1f} "
                    f"ent_coef={ent_coef:.5f} time={dt:.1f}s"
                )

        # Final evaluate (best schedule already tracked)
        if self.best_penalty == float("inf"):
            total, breakdown = evaluate(self.envs[0].schedule, self.inst, return_breakdown=True)
            self.best_penalty = float(total)
            self.best_schedule = [row[:] for row in self.envs[0].schedule]
            self.best_breakdown = dict(breakdown)

        # ------------------------------------------------------------------
        # IMPORTANT (project convention): report FINAL policy quality
        #
        # For comparability with GA/EDA/ES/etc, we return the penalty produced
        # by the *final* trained policy, rather than the best-ever episode seen
        # during training.
        #
        # We use a deterministic (argmax) greedy decode under the same masking
        # rules to obtain a single final schedule.
        # ------------------------------------------------------------------

        final_sch, final_pen, final_breakdown = self.greedy_decode()

        if verbose:
            print(f"[PPO] FINAL greedy penalty = {final_pen:.1f}")

        return [row[:] for row in final_sch], float(final_pen), dict(final_breakdown)

    def greedy_decode(self) -> Tuple[List[List[str]], float, Dict[str, int]]:
        """Build one schedule using argmax actions (masked) from the trained policy."""
        env = NurseRosteringEnv(
            self.inst,
            seed=int(self.cfg.seed) + 99999,
            masking_enabled=bool(self.cfg.masking_enabled),
            mask_planned_off=bool(self.cfg.mask_planned_off),
            mask_forbidden_successions=bool(self.cfg.mask_forbidden_successions),
        )
        obs, mask = env.reset()
        done = False
        while not done:
            obs_t = torch.as_tensor(obs[None, :], device=self.device, dtype=torch.float32)
            mask_t = torch.as_tensor(mask[None, :], device=self.device, dtype=torch.bool)
            with torch.no_grad():
                logits, _ = self.model(obs_t)
                dist = _masked_categorical(logits, mask_t)
                act = torch.argmax(dist.probs, dim=-1).item()
            obs, r, done, info, mask = env.step(int(act))
        total = float(info.get("total_penalty", 0.0))
        breakdown = dict(info.get("breakdown", {}) or {})
        return [row[:] for row in env.schedule], total, breakdown
