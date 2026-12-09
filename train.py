"""Starter PPO self-play trainer for 8x8 Standard Chess on PyTorch."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.env import (
    STATUS_BLACK_WIN,
    STATUS_WHITE_WIN,
    BatchEnv,
)
from model import PolicyNet, count_params, get_device, save_weights

MAX_TRAIN_SECONDS = float(os.environ.get("CHESS_AR_INNER_SECONDS", "180"))
assert MAX_TRAIN_SECONDS > 0, f"Invalid CHESS_AR_INNER_SECONDS={MAX_TRAIN_SECONDS}"
PIECE_MAT_WEIGHTS = np.array([1.0, 3.0, 3.0, 5.0, 9.0, 0.0], dtype=np.float32)


class ValueNet(nn.Module):
    """Training-time critic (not part of the evaluated 1-fwd PolicyNet)."""

    def __init__(self, in_channels: int = 19, channels: int = 48):
        super().__init__()
        self.c1 = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)
        self.c2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(channels, 64)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.permute(0, 3, 1, 2).contiguous()
        h = F.relu(self.c1(h))
        h = F.relu(self.c2(h))
        h = h.mean(dim=(2, 3))
        h = F.relu(self.fc1(h))
        return self.fc2(h).squeeze(-1)


def _obs_material_balance(obs_batch: np.ndarray) -> np.ndarray:
    """Material balance (in pawns) from each game's side-to-move perspective."""
    own = obs_batch[:, :, :, :6].sum(axis=(1, 2))
    opp = obs_batch[:, :, :, 6:12].sum(axis=(1, 2))
    return (own - opp) @ PIECE_MAT_WEIGHTS


def _device_label(device: torch.device) -> str:
    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        return f"{device} ({torch.cuda.get_device_name(idx)})"
    return str(device)


def _git_meta(repo_root: Path, run_dir: Path, device: torch.device) -> dict:
    has_git = shutil.which("git") is not None and (repo_root / ".git").exists()

    def run_git(*args: str) -> str:
        if not has_git:
            return ""
        res = subprocess.run(
            ["git", *args], cwd=repo_root, capture_output=True, text=True, check=False
        )
        return res.stdout.strip() if res.returncode == 0 else ""

    sha = run_git("rev-parse", "HEAD")
    branch = run_git("rev-parse", "--abbrev-ref", "HEAD")
    status = run_git("status", "--porcelain")
    dirty = bool(status)
    if dirty and has_git:
        diff_res = subprocess.run(
            ["git", "diff", "HEAD"], cwd=repo_root, capture_output=True, text=True, check=False
        )
        (run_dir / "workspace.patch").write_text(diff_res.stdout)
    return {
        "git_sha": sha,
        "model_sha256": hashlib.sha256((repo_root / "model.py").read_bytes()).hexdigest(),
        "git_branch": branch,
        "dirty": dirty,
        "device": _device_label(device),
        "train_seconds_cap": MAX_TRAIN_SECONDS,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def _make_run_dir(base: Path, tag: str) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    candidate = base / f"{stamp}_{tag}"
    idx = 1
    while candidate.exists():
        candidate = base / f"{stamp}_{tag}_{idx}"
        idx += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PolicyNet on 8x8 Standard Chess")
    parser.add_argument("--config", type=str, default="config.json")
    parser.add_argument("--seconds", type=float, default=None)
    parser.add_argument("--run-dir", type=str, default=None)
    parser.add_argument("--tag", type=str, default=None)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    cfg = json.loads(Path(args.config).read_text())
    if args.seconds is not None:
        cfg["train_seconds"] = float(args.seconds)
    assert 0.0 < float(cfg["train_seconds"]) <= MAX_TRAIN_SECONDS, (
        f"train_seconds={cfg['train_seconds']} exceeds hard cap {MAX_TRAIN_SECONDS}s"
    )
    if args.tag is not None:
        cfg["tag"] = args.tag

    device = get_device()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
    run_dir = Path(args.run_dir) if args.run_dir else _make_run_dir(repo_root / "runs", cfg["tag"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (run_dir / "git_meta.json").write_text(
        json.dumps(_git_meta(repo_root, run_dir, device), indent=2) + "\n"
    )
    shutil.copy2(repo_root / "model.py", run_dir / "model.py")

    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)

    policy = PolicyNet(channels=int(cfg["channels"]), num_blocks=int(cfg["num_blocks"])).to(device)
    critic = ValueNet(channels=48).to(device)
    param_count = count_params(policy)
    print(f"run_dir={run_dir} device={_device_label(device)} policy_params={param_count:,}")

    opt_p = torch.optim.Adam(policy.parameters(), lr=float(cfg["lr"]))
    opt_v = torch.optim.Adam(critic.parameters(), lr=float(cfg["lr"]) * 2.0)

    def sample_step(obs_t: torch.Tensor, mask_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            logits = policy(obs_t)
            masked = logits.masked_fill(~mask_t, -1e9)
            log_probs = F.log_softmax(masked, dim=-1)
            act = torch.distributions.Categorical(logits=masked).sample()
            logp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
            val = critic(obs_t)
            return act, logp, val

    B = int(cfg["batch_size"])
    env = BatchEnv(batch_size=B, max_ply=int(cfg["max_ply"]), seed=seed)

    # Stagger initial plies across slots so episodes complete continuously
    stagger_slots = np.arange(B) % 48
    for w in range(48):
        _, done_w, _ = env.step(env.random_actions())
        reset_mask = (done_w != 0) | (stagger_slots == w)
        if np.any(reset_mask):
            env.reset(reset_mask.astype(np.uint8))

    # Per-slot game mode: self-play vs random opponent (randomly assign learner seat)
    sp_ratio = float(cfg["self_play_ratio"])
    is_selfplay = rng.random(B) < sp_ratio
    learner_seat = rng.integers(0, 2, size=B, dtype=np.int8)
    slot_traj: list[list[tuple[np.ndarray, np.ndarray, int, float, float, int, float]]] = [[] for _ in range(B)]

    train_seconds = float(cfg["train_seconds"])
    t0 = time.monotonic()

    def time_expired() -> bool:
        return time.monotonic() - t0 >= train_seconds

    metrics_f = (run_dir / "metrics.jsonl").open("w")

    step_idx = 0
    total_episodes = 0
    total_moves = 0
    wins_vs_rand = 0
    games_vs_rand = 0

    ppo_clip = float(cfg["ppo_clip"])
    ent_coef = float(cfg["ent_coef"])
    vf_coef = float(cfg["vf_coef"])

    try:
        while not time_expired():
            buf_obs, buf_mask, buf_act, buf_logp, buf_val, buf_ret = [], [], [], [], [], []
            ep_plies = []
            ep_outcomes = {"w": 0, "b": 0, "d": 0}

            policy.eval()
            critic.eval()
            while len(buf_obs) < int(cfg["min_transitions"]) and not time_expired():
                obs_np, mask_np, stm_np, _ = env.observe()
                need_learner = is_selfplay | (stm_np == learner_seat)
                need_rand = ~need_learner

                exec_act = np.zeros((B,), dtype=np.int32)
                if np.any(need_learner):
                    l_idx = np.flatnonzero(need_learner)
                    obs_t = torch.from_numpy(obs_np[l_idx]).to(device)
                    mask_t = torch.from_numpy(mask_np[l_idx].astype(bool)).to(device)
                    act_t, logp_t, val_t = sample_step(obs_t, mask_t)

                    act_l = act_t.cpu().numpy().astype(np.int32)
                    logp_l = logp_t.cpu().numpy().astype(np.float32)
                    val_l = val_t.cpu().numpy().astype(np.float32)
                    mat_l = _obs_material_balance(obs_np[l_idx])

                    for pos, i in enumerate(l_idx):
                        exec_act[i] = int(act_l[pos])
                        stm_i = int(stm_np[i])
                        mat_white = float(mat_l[pos]) if stm_i == 0 else -float(mat_l[pos])
                        slot_traj[i].append(
                            (
                                obs_np[i].copy(),
                                mask_np[i].copy(),
                                int(act_l[pos]),
                                float(logp_l[pos]),
                                float(val_l[pos]),
                                stm_i,
                                mat_white,
                            )
                        )

                if np.any(need_rand):
                    rand_act = env.random_actions()
                    exec_act = np.where(need_rand, rand_act, exec_act)

                _, done_np, status_np = env.step(exec_act)
                total_moves += B

                if np.any(done_np):
                    gamma = float(cfg["gamma"])
                    draw_pen = float(cfg["draw_penalty"])
                    mat_shaping = float(cfg.get("mat_shaping", 0.015))
                    for i in np.flatnonzero(done_np):
                        st = int(status_np[i])
                        if st == STATUS_WHITE_WIN:
                            z_white = 1.0
                            ep_outcomes["w"] += 1
                        elif st == STATUS_BLACK_WIN:
                            z_white = -1.0
                            ep_outcomes["b"] += 1
                        else:
                            z_white = 0.0
                            ep_outcomes["d"] += 1

                        traj = slot_traj[i]
                        ep_plies.append(len(traj))
                        if not is_selfplay[i]:
                            games_vs_rand += 1
                            z_learner = z_white if learner_seat[i] == 0 else -z_white
                            if z_learner > 0.5:
                                wins_vs_rand += 1

                        # Backfill discounted terminal returns + potential-based material delta shaping
                        n_t = len(traj)
                        shape_returns = [0.0] * n_t
                        if mat_shaping != 0.0 and n_t >= 2:
                            ret_shape_w = 0.0
                            for k in range(n_t - 2, -1, -1):
                                dmat_w = traj[k + 1][6] - traj[k][6]
                                ret_shape_w = mat_shaping * dmat_w + gamma * ret_shape_w
                                stm_k = traj[k][5]
                                shape_returns[k] = ret_shape_w if stm_k == 0 else -ret_shape_w

                        for k, (o_k, m_k, a_k, lp_k, v_k, stm_k, _) in enumerate(traj):
                            if st in (STATUS_WHITE_WIN, STATUS_BLACK_WIN):
                                z_k = z_white if stm_k == 0 else -z_white
                            else:
                                z_k = -draw_pen
                            ret_k = z_k * (gamma ** (n_t - 1 - k)) + shape_returns[k]
                            buf_obs.append(o_k)
                            buf_mask.append(m_k)
                            buf_act.append(a_k)
                            buf_logp.append(lp_k)
                            buf_val.append(v_k)
                            buf_ret.append(ret_k)

                        slot_traj[i].clear()
                        total_episodes += 1
                        is_selfplay[i] = bool(rng.random() < sp_ratio)
                        learner_seat[i] = int(rng.integers(0, 2))

                    env.reset(done_np)

            if time_expired() or len(buf_obs) < 256:
                break

            obs_arr = np.asarray(buf_obs, dtype=np.float32)
            mask_arr = np.asarray(buf_mask, dtype=bool)
            act_arr = np.asarray(buf_act, dtype=np.int64)
            logp_arr = np.asarray(buf_logp, dtype=np.float32)
            val_arr = np.asarray(buf_val, dtype=np.float32)
            ret_arr = np.asarray(buf_ret, dtype=np.float32)

            adv_arr = ret_arr - val_arr
            adv_std = float(np.std(adv_arr))
            if adv_std > 1e-6:
                adv_arr = (adv_arr - float(np.mean(adv_arr))) / (adv_std + 1e-8)

            obs_dev = torch.from_numpy(obs_arr).to(device)
            mask_dev = torch.from_numpy(mask_arr).to(device)
            act_dev = torch.from_numpy(act_arr).to(device)
            logp_dev = torch.from_numpy(logp_arr).to(device)
            adv_dev = torch.from_numpy(adv_arr).to(device)
            ret_dev = torch.from_numpy(ret_arr).to(device)

            n_samples = obs_arr.shape[0]
            mb_size = min(int(cfg["minibatch_size"]), n_samples)
            losses, entropies, vlosses = [], [], []

            policy.train()
            critic.train()
            for _ in range(int(cfg["ppo_epochs"])):
                if time_expired():
                    break
                perm = torch.from_numpy(rng.permutation(n_samples)).to(device)
                for start in range(0, n_samples - mb_size + 1, mb_size):
                    if time_expired():
                        break
                    idx = perm[start : start + mb_size]
                    o_mb = obs_dev[idx]
                    m_mb = mask_dev[idx]
                    a_mb = act_dev[idx]
                    lp_mb = logp_dev[idx]
                    adv_mb = adv_dev[idx]
                    ret_mb = ret_dev[idx]

                    logits = policy(o_mb)
                    masked = logits.masked_fill(~m_mb, -1e9)
                    log_probs = F.log_softmax(masked, dim=-1)
                    probs = log_probs.exp()
                    new_logp = log_probs.gather(-1, a_mb.unsqueeze(-1)).squeeze(-1)
                    ratio = torch.exp(new_logp - lp_mb)
                    clip_r = torch.clamp(ratio, 1.0 - ppo_clip, 1.0 + ppo_clip)
                    surr = -torch.minimum(ratio * adv_mb, clip_r * adv_mb).mean()
                    entropy = -(probs * torch.where(m_mb, log_probs, torch.zeros_like(log_probs))).sum(dim=-1).mean()
                    loss_p = surr - ent_coef * entropy

                    opt_p.zero_grad(set_to_none=True)
                    loss_p.backward()
                    opt_p.step()

                    pred = critic(o_mb)
                    loss_v = vf_coef * F.mse_loss(pred, ret_mb)
                    opt_v.zero_grad(set_to_none=True)
                    loss_v.backward()
                    opt_v.step()

                    lp_val = float(loss_p.item())
                    lv_val = float(loss_v.item())
                    ent_val = float(entropy.item())
                    assert math.isfinite(lp_val), "Non-finite policy loss"
                    assert math.isfinite(lv_val), "Non-finite value loss"
                    losses.append(lp_val)
                    entropies.append(ent_val)
                    vlosses.append(lv_val)

            if not losses:
                break

            step_idx += 1
            wall_s = time.monotonic() - t0
            rand_wr = (wins_vs_rand / games_vs_rand) if games_vs_rand > 0 else 0.0
            rec = {
                "step": step_idx,
                "wall_s": round(wall_s, 2),
                "transitions": n_samples,
                "episodes": total_episodes,
                "moves_per_s": round(total_moves / max(wall_s, 1e-6), 1),
                "policy_loss": round(float(np.mean(losses)), 4),
                "value_loss": round(float(np.mean(vlosses)), 4),
                "entropy": round(float(np.mean(entropies)), 4),
                "avg_learner_plies": round(float(np.mean(ep_plies)) if ep_plies else 0.0, 1),
                "rand_winrate_cum": round(rand_wr, 3),
                "outcomes": ep_outcomes,
            }
            metrics_f.write(json.dumps(rec) + "\n")
            metrics_f.flush()
            print(
                f"step={step_idx:03d} t={wall_s:5.1f}s ep={total_episodes:5d} "
                f"ploss={rec['policy_loss']:+.4f} vloss={rec['value_loss']:.4f} "
                f"ent={rec['entropy']:.3f} rand_wr={rand_wr:.3f} mps={rec['moves_per_s']:.0f}"
            )
    finally:
        metrics_f.close()
        env.close()

    weights_path = run_dir / "weights.safetensors"
    save_weights(policy, str(weights_path))
    print(f"Saved weights -> {weights_path}")


if __name__ == "__main__":
    main()
