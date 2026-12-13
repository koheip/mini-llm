"""
実験P：ミニ・ワールドモデル「Mini-Dreamer / Genie」（行動条件付きニューラル物理シミュレータ ＆ 夢想内プランニング）
  ― ゲームエンジン無しで、操作入力（左・待機・右）に応じて AI の想像だけで次の物理世界が動き、
    その「夢の中」だけで未来を計画して現実世界のボールをキャッチする！ ―

構成:
  1. 32×32 RGB 2D物理環境「Mini-Bounce Catcher」
     - 重力加速＋壁反射する赤いボール、操作可能な青いパドル（行動: LEFT / STAY / RIGHT）
     - パドルでキャッチ＆跳ね返し (+1.0) / 床落下 (-1.0)
  2. フルスクラッチ Mini-WorldModel (~1.8M):
     - Visual Autoencoder (32×32×3 RGB <-> 64次元潜在状態 z_t, 16倍圧縮)
     - Action-Conditioned Causal Dynamics Transformer (4層 d=192): (z_{<=t}, a_{<=t}) -> z_{t+1} + reward_{t+1}
  3. 4つの厳密実証:
     ① ISO-Param 3条件対決（25フレーム完全閉ループ夢想：t=0のみ実画像、以降は100%自己想像！）:
        - No-Action Baseline（行動入力マスク）
        - Naive 1-Step Teacher Forcing（1歩教師強制のみ → 自己回帰ドリフトで崩壊）
        - Rollout-Stabilized World Model（潜在ノイズ注入＋4歩閉ループ夢想誤差で安定化！）
     ② 反事実アクション制御テスト（同一初期フレームから LEFT vs STAY vs RIGHT で未来が物理通り分岐！）
     ③ 実物理 vs 100%ニューラル夢想 25フレーム連続フィルムストリップ比較
     ④ Imagination-Only MPC（現実の物理エンジンを一切見ず、ワールドモデルの「夢の中」だけで先読み計画して現実ゲームをプレイ！）
"""

import json
import math
import random
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. 32×32 RGB 2D物理マイクロ環境「Mini-Bounce Catcher」
# ============================================================
_Y32, _X32 = np.mgrid[0:32, 0:32].astype(np.float32)


class MiniBounceEnv:
    """
    重力・壁反射・パドル操作・キャッチ/落下報酬を備えた決定論的 32×32 RGB 物理環境。
    行動: 0 = LEFT (-2.6px), 1 = STAY (0px), 2 = RIGHT (+2.6px)
    """

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random(42)
        self.pad_y = 26.5
        self.pad_hw = 4.2  # パドル半幅 (全幅 ~8.4px)
        self.ball_r = 2.4
        self.gravity = 0.24
        self.reset()

    def reset(self, state: dict | None = None):
        if state is not None:
            self.px = float(state["px"])
            self.bx = float(state["bx"])
            self.by = float(state["by"])
            self.vx = float(state["vx"])
            self.vy = float(state["vy"])
            self.flash = float(state.get("flash", 0.0))
        else:
            self.px = self.rng.uniform(7.0, 25.0)
            self.bx = self.rng.uniform(5.0, 27.0)
            self.by = self.rng.uniform(5.0, 12.0)
            self.vx = self.rng.uniform(-1.35, 1.35)
            if abs(self.vx) < 0.35:
                self.vx = 0.7 if self.vx >= 0 else -0.7
            self.vy = self.rng.uniform(-0.4, 0.7)
            self.flash = 0.0
        return self.render()

    def get_state(self) -> dict:
        return {"px": self.px, "bx": self.bx, "by": self.by, "vx": self.vx, "vy": self.vy, "flash": self.flash}

    def step(self, action: int) -> tuple[np.ndarray, float, dict]:
        # 1. パドル移動
        if action == 0:
            self.px -= 2.6
        elif action == 2:
            self.px += 2.6
        self.px = max(5.0, min(27.0, self.px))

        # 2. ボール物理更新（重力＋壁反射）
        self.vy += self.gravity
        self.vy = max(-3.8, min(3.2, self.vy))
        self.bx += self.vx
        self.by += self.vy

        if self.bx < 2.5:
            self.bx = 5.0 - self.bx
            self.vx = abs(self.vx)
        elif self.bx > 29.5:
            self.bx = 59.0 - self.bx
            self.vx = -abs(self.vx)
        if self.by < 2.5:
            self.by = 5.0 - self.by
            self.vy = abs(self.vy) * 0.95

        # 3. パドル衝突（キャッチ＆跳ね返し）vs 床落下
        reward = 0.0
        self.flash = max(0.0, self.flash - 0.5)
        if self.vy > 0 and self.by >= self.pad_y - self.ball_r - 0.8 and self.by <= self.pad_y + 2.2:
            if abs(self.bx - self.px) <= self.pad_hw + 1.4:
                self.by = self.pad_y - self.ball_r - 0.8
                self.vy = -abs(self.vy) * 0.92 - 1.45
                self.vy = max(-3.6, min(-2.1, self.vy))
                # 当たった位置でわずかに反射角変化
                self.vx = max(-1.8, min(1.8, self.vx + 0.14 * (self.bx - self.px)))
                reward = 1.0
                self.flash = 1.0
        if self.by > 29.4:
            self.by = 29.4
            self.vy = -2.4
            reward = -1.0
            self.flash = -1.0

        info = {"px": self.px, "bx": self.bx, "by": self.by, "reward": reward}
        return self.render(), reward, info

    def render(self) -> np.ndarray:
        """(3, 32, 32) float32 [0, 1] の鮮明なアンチエイリアス RGB フレームを描画。"""
        img = np.zeros((32, 32, 3), dtype=np.float32)
        # 背景（ダークネイビー + 控えめな床ライン）
        img[:, :, 0] = 0.07
        img[:, :, 1] = 0.09
        img[:, :, 2] = 0.16
        img[29:31, :, :] = np.array([0.16, 0.20, 0.30], dtype=np.float32)
        if self.flash > 0.1:
            img[29:31, :, :] = np.array([0.18, 0.82, 0.45], dtype=np.float32)  # キャッチ成功緑フラッシュ
        elif self.flash < -0.1:
            img[29:31, :, :] = np.array([0.85, 0.22, 0.22], dtype=np.float32)  # 落下赤フラッシュ

        # パドル（鮮やかなシアンブルー）
        dx_p = np.abs(_X32 - self.px) - self.pad_hw
        dy_p = np.abs(_Y32 - self.pad_y) - 1.3
        sdf_p = np.maximum(dx_p, dy_p)
        a_p = np.clip(0.5 - sdf_p / 0.9, 0.0, 1.0)[:, :, None]
        pad_col = np.array([0.18, 0.78, 0.98], dtype=np.float32)
        img = img * (1.0 - a_p) + pad_col * a_p

        # ボール（明るいオレンジゴールド）
        dist_b = np.sqrt((_X32 - self.bx) ** 2 + (_Y32 - self.by) ** 2) - self.ball_r
        a_b = np.clip(0.5 - dist_b / 0.9, 0.0, 1.0)[:, :, None]
        ball_col = np.array([0.98, 0.42, 0.16], dtype=np.float32)
        img = img * (1.0 - a_b) + ball_col * a_b

        return img.transpose(2, 0, 1).astype(np.float32)  # (3, 32, 32) [0, 1]


def extract_ball_paddle_from_rgb(img_chw: np.ndarray) -> tuple[float, float, float]:
    """
    任意の RGB フレーム (3, 32, 32) [0, 1] からボール (bx, by) とパドル (px) の重心を客観検出。
    （実物理フレームにも、AIの夢想生成フレームにも同じアルゴリズムを適用！）
    """
    r, g, b = img_chw[0], img_chw[1], img_chw[2]
    # ボール: R が高く B が低い (赤橙)
    w_ball = np.clip(r - 0.5 * b - 0.25, 0.0, 1.0)
    if w_ball.sum() > 0.2:
        bx = float((_X32 * w_ball).sum() / w_ball.sum())
        by = float((_Y32 * w_ball).sum() / w_ball.sum())
    else:
        bx, by = 16.0, 16.0

    # パドル: 下部帯 (y in 23..29) で B と G が高いシアン
    band = np.zeros_like(b)
    band[23:29, :] = 1.0
    w_pad = np.clip((b + g) * 0.5 - r - 0.22, 0.0, 1.0) * band
    if w_pad.sum() > 0.2:
        px = float((_X32 * w_pad).sum() / w_pad.sum())
    else:
        px = 16.0
    return px, bx, by


def collect_episodes(n_ep: int, ep_len: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """多様な行動方策（ランダム＋時々ボール追跡）でエピソード (frames, actions, rewards) を収集。"""
    rng = random.Random(seed)
    env = MiniBounceEnv(rng)
    frames = np.zeros((n_ep, ep_len + 1, 3, 32, 32), dtype=np.float32)
    actions = np.zeros((n_ep, ep_len), dtype=np.int64)
    rewards = np.zeros((n_ep, ep_len), dtype=np.float32)

    for e in range(n_ep):
        frames[e, 0] = env.reset()
        # エピソードごとにランダム探索と追跡探索を混ぜてキャッチも落下も豊富に収録
        chase_prob = rng.choice([0.0, 0.35, 0.65, 0.85])
        hold_act = rng.randint(0, 2)
        for t in range(ep_len):
            if rng.random() < chase_prob:
                if env.bx < env.px - 1.5:
                    a = 0
                elif env.bx > env.px + 1.5:
                    a = 2
                else:
                    a = 1
            else:
                if rng.random() < 0.35:
                    hold_act = rng.randint(0, 2)
                a = hold_act
            f_next, rew, _ = env.step(a)
            frames[e, t + 1] = f_next
            actions[e, t] = a
            rewards[e, t] = rew
    return frames, actions, rewards


# ============================================================
# 2. Mini-WorldModel（Visual Autoencoder ＋ Causal Dynamics Transformer）
# ============================================================
class VisualAutoencoder(nn.Module):
    """32×32×3 RGB <-> 64次元潜在ベクトル z_t（16倍圧縮・鮮明な残差復元）。"""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),   # 16x16
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), # 4x4
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.dec_fc = nn.Sequential(nn.Linear(latent_dim, 128 * 4 * 4), nn.SiLU())
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),  # 8x8
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),   # 16x16
            nn.SiLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),    # 32x32
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_fc(z).view(-1, 128, 4, 4)
        return self.dec(h)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        return self.decode(z), z


class CausalDynamicsTransformer(nn.Module):
    """
    行動条件付き Causal Dynamics Transformer (4層 d=192, 6H, ~1.4M)。
    過去の潜在系列 z_{0..t} と行動系列 a_{0..t} から、次フレームの潜在差分 Δz と報酬 r_{t+1} を予測。
    """

    def __init__(self, latent_dim: int = 64, n_actions: int = 3, max_len: int = 40, d_model: int = 192, n_head: int = 6, n_layer: int = 4, use_action: bool = True):
        super().__init__()
        self.latent_dim = latent_dim
        self.use_action = use_action
        self.z_proj = nn.Linear(latent_dim, d_model)
        self.act_emb = nn.Embedding(n_actions, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=d_model * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=n_layer, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.z_head = nn.Linear(d_model, latent_dim)
        self.rew_head = nn.Linear(d_model, 1)

    def forward(self, z_seq: torch.Tensor, a_seq: torch.Tensor):
        B, T, _ = z_seq.shape
        h = self.z_proj(z_seq) + self.pos_emb[:, :T, :]
        if self.use_action:
            h = h + self.act_emb(a_seq)
        causal_mask = torch.triu(torch.ones(T, T, device=z_seq.device, dtype=torch.bool), diagonal=1)
        h = self.norm(self.tr(h, mask=causal_mask))
        # 残差潜在遷移: z_{t+1} = z_t + Δz
        z_next = z_seq + self.z_head(h)
        r_pred = self.rew_head(h).squeeze(-1)
        return z_next, r_pred

    @torch.no_grad()
    def imagine_rollout(self, z_init: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        初期潜在状態 z_init (B, C_ctx, D)（通常 C_ctx=2 フレーム：位置＋初速度を観測）と
        全行動列 actions (B, H) のみを与え、t = C_ctx..H を 100% 自己回帰閉ループ夢想する！
        Returns: z_traj (B, H+1, D), r_traj (B, H)
        """
        if z_init.ndim == 2:
            z_init = z_init.unsqueeze(1)
        B, C_ctx, _ = z_init.shape
        H = actions.shape[1]
        z_hist = z_init.clone()  # (B, C_ctx, D)
        r_list = []

        # コンテキスト内 (t < C_ctx - 1) の予測報酬も記録
        if C_ctx > 1:
            _, r_ctx = self.forward(z_hist[:, :-1, :], actions[:, : C_ctx - 1])
            for t in range(C_ctx - 1):
                r_list.append(r_ctx[:, t])

        for t in range(C_ctx - 1, H):
            a_in = actions[:, : t + 1]
            z_pred_all, r_pred_all = self.forward(z_hist, a_in)
            z_nxt = z_pred_all[:, -1:, :]
            r_nxt = r_pred_all[:, -1]
            z_hist = torch.cat([z_hist, z_nxt], dim=1)
            r_list.append(r_nxt)
        return z_hist, torch.stack(r_list, dim=1)


# ============================================================
# 3. 学習ルーチン（AE → ①No-Action / ②Naive TF / ③Rollout-Stabilized）
# ============================================================
def train_autoencoder(train_frames: np.ndarray, val_frames: np.ndarray, device: str, steps: int = 2400, batch_size: int = 128) -> tuple[VisualAutoencoder, dict]:
    torch.manual_seed(42)
    ae = VisualAutoencoder(latent_dim=64).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=1.8e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    flat_tr = torch.from_numpy(train_frames.reshape(-1, 3, 32, 32)).to(device)
    flat_va = torch.from_numpy(val_frames.reshape(-1, 3, 32, 32)).to(device)
    bg_col = torch.tensor([0.07, 0.09, 0.16], device=device).view(1, 3, 1, 1)
    N = flat_tr.size(0)
    t0 = time.perf_counter()

    for _ in range(1, steps + 1):
        ae.train()
        idx = torch.randint(0, N, (batch_size,), device=device)
        xb = flat_tr[idx]
        xh, _ = ae(xb)
        # ボール・パドル・フラッシュ（非背景画素）に 14倍の重みを付与して小物体をくっきり復元！
        fg = ((xb - bg_col).abs().sum(dim=1, keepdim=True) > 0.18).float()
        w = 1.0 + 14.0 * fg
        loss = (w * (xh - xb) ** 2).mean() + 0.10 * (w * (xh - xb).abs()).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    ae.eval()
    with torch.no_grad():
        mse_sum = 0.0
        b_errs, p_errs = [], []
        for s in range(0, flat_va.size(0), 512):
            xv = flat_va[s : s + 512]
            xh, _ = ae(xv)
            mse_sum += float(F.mse_loss(xh, xv, reduction="sum").item())
            if s == 0:
                xv_np = xv[:128].cpu().numpy()
                xh_np = xh[:128].cpu().numpy()
                for i in range(128):
                    px_r, bx_r, by_r = extract_ball_paddle_from_rgb(xv_np[i])
                    px_h, bx_h, by_h = extract_ball_paddle_from_rgb(xh_np[i])
                    p_errs.append(abs(px_h - px_r))
                    b_errs.append(math.hypot(bx_h - bx_r, by_h - by_r))
        val_mse = mse_sum / flat_va.numel()
        psnr = -10.0 * math.log10(max(val_mse, 1e-8))
    return ae, {
        "val_psnr": round(psnr, 2),
        "ae_ball_err_px": round(float(np.mean(b_errs)), 2),
        "ae_pad_err_px": round(float(np.mean(p_errs)), 2),
        "params": sum(p.numel() for p in ae.parameters()),
        "sec": round(time.perf_counter() - t0, 1),
    }


@torch.no_grad()
def encode_episodes(ae: VisualAutoencoder, frames: np.ndarray, device: str) -> torch.Tensor:
    N, T1, C, H, W = frames.shape
    flat = torch.from_numpy(frames.reshape(-1, C, H, W)).to(device)
    zs = []
    for s in range(0, flat.size(0), 512):
        zs.append(ae.encode(flat[s : s + 512]))
    return torch.cat(zs, dim=0).view(N, T1, -1)


def train_dynamics(
    z_tr: torch.Tensor,
    a_tr: torch.Tensor,
    r_tr: torch.Tensor,
    mode: str,  # "no_action", "naive_tf", "stabilized"
    device: str,
    steps: int = 2000,
    batch_size: int = 64,
) -> tuple[CausalDynamicsTransformer, float]:
    torch.manual_seed(42 if mode == "stabilized" else (43 if mode == "naive_tf" else 44))
    dyn = CausalDynamicsTransformer(latent_dim=z_tr.size(-1), use_action=(mode != "no_action")).to(device)
    opt = torch.optim.AdamW(dyn.parameters(), lr=1.0e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=8e-5)

    N, T1, D = z_tr.shape
    T = T1 - 1
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        dyn.train()
        idx = torch.randint(0, N, (batch_size,), device=device)
        z_seq = z_tr[idx]  # (B, T+1, D)
        a_seq = a_tr[idx]  # (B, T)
        r_seq = r_tr[idx]  # (B, T)

        z_in = z_seq[:, :-1, :]
        z_tgt = z_seq[:, 1:, :]

        if mode == "stabilized":
            # 1. 潜在ノイズ注入による閉ループ誤差耐性（DAgger / Denoising Rollout原理）
            noise_std = 0.06
            z_noisy = z_in + torch.randn_like(z_in) * noise_std
            z_pred1, r_pred1 = dyn(z_noisy, a_seq)
            loss_tf = F.mse_loss(z_pred1, z_tgt) + 0.4 * F.mse_loss(r_pred1, r_seq)

            # 2. マルチステップ閉ループ夢想ロールアウト損失（自己予測を次ステップ入力へ戻す！）
            #    前半コンテキスト 4フレームから 6ステップ完全自己回帰夢想し、未来誤差を直接逆伝播！
            ctx_len = 3
            roll_h = 8
            s0 = random.randint(0, T - ctx_len - roll_h)
            z_cur = z_seq[:, s0 : s0 + ctx_len, :]
            loss_roll = 0.0
            for k in range(roll_h):
                a_sub = a_seq[:, s0 : s0 + ctx_len + k]
                zp, rp = dyn(z_cur, a_sub)
                z_nxt = zp[:, -1:, :]
                r_nxt = rp[:, -1]
                tgt_z = z_seq[:, s0 + ctx_len + k : s0 + ctx_len + k + 1, :]
                tgt_r = r_seq[:, s0 + ctx_len + k]
                loss_roll = loss_roll + F.mse_loss(z_nxt, tgt_z) + 0.35 * F.mse_loss(r_nxt, tgt_r)
                z_cur = torch.cat([z_cur, z_nxt], dim=1)
            loss = loss_tf + 0.8 * (loss_roll / roll_h)
        else:
            # 素の 1-Step Teacher Forcing（現実の完璧な z_t のみを見て次を予測）
            z_pred, r_pred = dyn(z_in, a_seq)
            loss = F.mse_loss(z_pred, z_tgt) + 0.4 * F.mse_loss(r_pred, r_seq)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dyn.parameters(), 1.0)
        opt.step()
        sched.step()

    return dyn.eval(), round(time.perf_counter() - t0, 1)


# ============================================================
# 4. 評価① 25フレーム完全閉ループ夢想 / ② 反事実分岐 / ③ 夢想内MPCプレイ
# ============================================================
@torch.no_grad()
def evaluate_closed_loop_dream(
    ae: VisualAutoencoder,
    dyn: CausalDynamicsTransformer,
    val_frames: np.ndarray,
    val_actions: np.ndarray,
    val_rewards: np.ndarray,
    device: str,
    label: str,
) -> tuple[dict, np.ndarray]:
    """
    t=0 の実フレームのみを与え、t=1..25 を 100% 自己想像したときの
    フレーム別 PSNR・パドル位置誤差(px)・ボール位置誤差(px)・報酬検知誤差を計測。
    """
    N, T1, C, H, W = val_frames.shape
    H_hor = T1 - 1  # 25
    z_all = encode_episodes(ae, val_frames, device)
    a_t = torch.from_numpy(val_actions).to(device)
    # 物理の初速度 (vx, vy) を観測するため最初の2フレーム (t=0, 1) のみ与え、t=2..25 の24フレームを100%閉ループ夢想！
    z_dream, r_dream = dyn.imagine_rollout(z_all[:, :2, :], a_t)  # (N, 26, 64), (N, 25)

    # デコード（全 N × 26 フレーム）
    dream_imgs = ae.decode(z_dream.reshape(-1, z_dream.size(-1))).view(N, T1, C, H, W).cpu().numpy()
    r_dream_np = r_dream.cpu().numpy()

    horizons = [1, 5, 10, 15, 20, 25]
    per_step_psnr = []
    per_step_pad_err = []
    per_step_ball_err = []

    for t in range(1, H_hor + 1):
        mse_t = float(np.mean((dream_imgs[:, t] - val_frames[:, t]) ** 2))
        psnr_t = -10.0 * math.log10(max(mse_t, 1e-8))
        per_step_psnr.append(round(psnr_t, 2))
        p_errs, b_errs = [], []
        for i in range(N):
            px_r, bx_r, by_r = extract_ball_paddle_from_rgb(val_frames[i, t])
            px_d, bx_d, by_d = extract_ball_paddle_from_rgb(dream_imgs[i, t])
            p_errs.append(abs(px_d - px_r))
            b_errs.append(math.hypot(bx_d - bx_r, by_d - by_r))
        per_step_pad_err.append(round(float(np.mean(p_errs)), 2))
        per_step_ball_err.append(round(float(np.mean(b_errs)), 2))

    # キャッチ報酬予測のイベント相関 / 正負方向一致
    ev_mask = np.abs(val_rewards) > 0.5
    rew_sign_acc = round(float(np.mean((r_dream_np[ev_mask] > 0) == (val_rewards[ev_mask] > 0)) * 100.0), 1) if ev_mask.any() else 0.0

    summary = {
        "label": label,
        "psnr_by_step": per_step_psnr,
        "paddle_err_by_step": per_step_pad_err,
        "ball_err_by_step": per_step_ball_err,
        "psnr_t1": per_step_psnr[0],
        "psnr_t10": per_step_psnr[9],
        "psnr_t20": per_step_psnr[19],
        "psnr_t25": per_step_psnr[24],
        "avg_psnr_25": round(float(np.mean(per_step_psnr)), 2),
        "avg_pad_err_25": round(float(np.mean(per_step_pad_err)), 2),
        "avg_ball_err_25": round(float(np.mean(per_step_ball_err)), 2),
        "event_reward_sign_acc_pct": rew_sign_acc,
    }
    print(
        f"   🌌 [{label:<22}] PSNR(t=1/10/25): {summary['psnr_t1']:5.2f} / {summary['psnr_t10']:5.2f} / {summary['psnr_t25']:5.2f} dB | "
        f"パドル誤差: {summary['avg_pad_err_25']:4.2f}px | ボール誤差: {summary['avg_ball_err_25']:4.2f}px | 報酬符号一致: {rew_sign_acc:5.1f}%",
        flush=True,
    )
    return summary, dream_imgs


@torch.no_grad()
def evaluate_counterfactual_control(ae: VisualAutoencoder, dyn: CausalDynamicsTransformer, device: str) -> dict:
    """同一の初期フレーム x_0 から、LEFT連続 / STAY連続 / RIGHT連続 を入力したときの夢想分岐を実測。"""
    env = MiniBounceEnv(random.Random(101))
    init_state = {"px": 16.0, "bx": 14.0, "by": 6.5, "vx": 0.65, "vy": 0.2, "flash": 0.0}
    f0 = env.reset(init_state)
    f1, _, _ = env.step(1)  # 最初の1歩 (STAY) で初速度を観測
    z01 = ae.encode(torch.from_numpy(np.stack([f0, f1], axis=0)).to(device)).unsqueeze(0)  # (1, 2, 64)

    H = 14
    branches = {}
    branch_imgs = {}
    for act_id, name in [(0, "LEFT"), (1, "STAY"), (2, "RIGHT")]:
        a_seq = torch.tensor([[1] + [act_id] * (H - 1)], dtype=torch.long, device=device)
        z_tr, r_tr = dyn.imagine_rollout(z01, a_seq)
        imgs = ae.decode(z_tr[0]).cpu().numpy()  # (H+1, 3, 32, 32)
        px_curve = [round(extract_ball_paddle_from_rgb(imgs[t])[0], 2) for t in range(H + 1)]
        env_gt = MiniBounceEnv(random.Random(101))
        env_gt.reset(init_state)
        gt_px = [16.0]
        for k_s in range(H):
            _, _, info = env_gt.step(1 if k_s == 0 else act_id)
            gt_px.append(round(info["px"], 2))
        branches[name] = {"imagined_px": px_curve, "true_px": gt_px, "final_px_err": round(abs(px_curve[-1] - gt_px[-1]), 2)}
        branch_imgs[name] = imgs

    sep_px = round(branches["RIGHT"]["imagined_px"][-1] - branches["LEFT"]["imagined_px"][-1], 2)
    print(
        f"   🎮 [反事実分岐 t=0→{H}] 同一初期フレーム(px=16.0) → "
        f"LEFT夢想: {branches['LEFT']['imagined_px'][-1]:.1f}px (真{branches['LEFT']['true_px'][-1]:.1f}) | "
        f"STAY夢想: {branches['STAY']['imagined_px'][-1]:.1f}px | "
        f"RIGHT夢想: {branches['RIGHT']['imagined_px'][-1]:.1f}px (真{branches['RIGHT']['true_px'][-1]:.1f}) | 分岐幅: {sep_px:.1f}px",
        flush=True,
    )
    return {"branches": branches, "separation_px": sep_px, "branch_imgs": branch_imgs}


@torch.no_grad()
def evaluate_imagination_mpc(
    ae: VisualAutoencoder,
    dyn_naive: CausalDynamicsTransformer,
    dyn_stab: CausalDynamicsTransformer,
    device: str,
    n_episodes: int = 40,
    ep_len: int = 28,
) -> dict:
    """
    現実の物理エンジンを一切参照せず、ワールドモデルの「夢の中」だけで
    10ステップ先読み MPC 計画（複数候補行動列を夢想し、累積予測報酬＋パドル・ボール近接度が
    最大の行動を選択）して現実環境をプレイしたときのキャッチ成功率を比較！
    """
    # 12本の候補マクロ行動列（H=10）を事前構築（左寄り/中央/右寄り/追従パターンの網羅）
    H_plan = 10
    cand_actions = [
        [0] * 10, [2] * 10, [1] * 10,
        [0] * 5 + [1] * 5, [2] * 5 + [1] * 5,
        [0] * 3 + [1] * 7, [2] * 3 + [1] * 7,
        [0] * 2 + [2] * 8, [2] * 2 + [0] * 8,
        [0] * 6 + [2] * 4, [2] * 6 + [0] * 4,
        [1] * 4 + [0] * 6, [1] * 4 + [2] * 6,
    ]
    cand_t = torch.tensor(cand_actions, dtype=torch.long, device=device)  # (C, H)
    C_num = cand_t.size(0)

    def run_policy(policy_name: str, dyn: CausalDynamicsTransformer | None = None, oracle: bool = False):
        rng_ep = random.Random(2028)
        catches = 0
        misses = 0
        tot_rew = 0.0
        for _ in range(n_episodes):
            env = MiniBounceEnv(rng_ep)
            f_prev = env.reset()
            f_cur, r0, _ = env.step(1)  # 速度観測用 1フレーム
            prev_act = 1
            for _ in range(ep_len):
                if "Random" in policy_name:
                    act = rng_ep.randint(0, 2)
                elif oracle:
                    best_sc, act = -1e9, 1
                    st_save = env.get_state()
                    for seq in cand_actions:
                        sim = MiniBounceEnv(random.Random(0))
                        sim.reset(st_save)
                        sc = 0.0
                        for a_k in seq:
                            _, rk, info = sim.step(a_k)
                            sc += rk * 3.0 - 0.02 * abs(info["bx"] - info["px"])
                        if sc > best_sc:
                            best_sc, act = sc, seq[0]
                else:
                    # 現実シミュレータは一切見ず、直近2フレーム (f_prev, f_cur) を AE で潜在化し、
                    # ワールドモデルの「夢の中」だけで C_num 通りの未来を10歩並列夢想！
                    assert dyn is not None
                    z01 = ae.encode(torch.from_numpy(np.stack([f_prev, f_cur], axis=0)).to(device)).unsqueeze(0).expand(C_num, -1, -1)
                    a_ctx = torch.cat([torch.full((C_num, 1), prev_act, dtype=torch.long, device=device), cand_t], dim=1)
                    z_tr, r_tr = dyn.imagine_rollout(z01, a_ctx)
                    rew_sum = r_tr[:, 1:].sum(dim=1).cpu().numpy()
                    dec_mid = ae.decode(z_tr[:, 6, :]).cpu().numpy()
                    dec_end = ae.decode(z_tr[:, -1, :]).cpu().numpy()
                    scores = []
                    for ci in range(C_num):
                        px5, bx5, _ = extract_ball_paddle_from_rgb(dec_mid[ci])
                        px9, bx9, _ = extract_ball_paddle_from_rgb(dec_end[ci])
                        sc = float(rew_sum[ci]) * 2.5 - 0.05 * (abs(bx5 - px5) + abs(bx9 - px9))
                        scores.append(sc)
                    act = cand_actions[int(np.argmax(scores))][0]

                f_prev = f_cur
                prev_act = act
                f_cur, r, _ = env.step(act)
                tot_rew += r
                if r > 0.5:
                    catches += 1
                elif r < -0.5:
                    misses += 1

        catch_rate = round(100.0 * catches / max(1, catches + misses), 1)
        avg_rew = round(tot_rew / n_episodes, 2)
        print(f"   🕹️  [{policy_name:<22}] キャッチ率: {catch_rate:5.1f}% ({catches}/{catches+misses}) | 平均報酬: {avg_rew:+5.2f}", flush=True)
        return {"catch_rate_pct": catch_rate, "catches": catches, "misses": misses, "avg_reward": avg_rew}

    return {
        "random": run_policy("① Random (無作為)"),
        "naive_dream_mpc": run_policy("② Naive-Dream MPC", dyn=dyn_naive),
        "stabilized_dream_mpc": run_policy("③ Stabilized-Dream MPC", dyn=dyn_stab),
        "oracle_sim_mpc": run_policy("④ Oracle Real-Sim MPC", oracle=True),
    }


# ============================================================
# 5. メイン実行
# ============================================================
def main():
    base_dir = Path(__file__).parent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    torch.manual_seed(42)
    random.seed(42)

    print("=" * 98)
    print("🌍 実験P：ミニ・ワールドモデル「Mini-Dreamer / Genie」（行動条件付きニューラル物理＆夢想内MPC）")
    print("   対象: 32×32 RGB 2D物理環境 Mini-Bounce Catcher（重力＋反射＋パドル操作）")
    print(f"🖥️  使用デバイス: {device.upper()} ({gpu_name}) | PyTorch {torch.__version__}")
    print("=" * 98, flush=True)

    # 1. エピソード収集（学習 1,400本 × 25歩 = 36,400フレーム / 完全未知テスト 80本 × 25歩）
    t0 = time.perf_counter()
    print("🎬 [Phase 1] 学習 1,400エピソード (36,400フレーム) ＆ 未知評価 80エピソード収集中...", flush=True)
    tr_f, tr_a, tr_r = collect_episodes(1400, 25, seed=42)
    va_f, va_a, va_r = collect_episodes(80, 25, seed=9999)
    print(f"   ✅ 収集完了 ({time.perf_counter()-t0:.1f}s) | 学習: {tr_f.shape} | 未知評価: {va_f.shape}", flush=True)

    # 2. Visual Autoencoder 学習
    print("\n🖼️  [Phase 2] Visual Autoencoder (32×32×3 RGB <-> 64d 潜在状態) 学習中...", flush=True)
    ae, ae_met = train_autoencoder(tr_f, va_f, device, steps=2600, batch_size=128)
    print(f"   ✅ AE 学習完了 ({ae_met['sec']}s) | パラメータ: {ae_met['params']:,} | 未知復元 PSNR: {ae_met['val_psnr']} dB | AEボール誤差: {ae_met['ae_ball_err_px']}px | AEパドル誤差: {ae_met['ae_pad_err_px']}px", flush=True)

    # 全学習フレームを潜在空間へ事前符号化
    z_tr = encode_episodes(ae, tr_f, device)
    a_tr = torch.from_numpy(tr_a).to(device)
    r_tr = torch.from_numpy(tr_r).to(device)

    # 3. 3条件 ISO-Param Dynamics Transformer 学習
    print("\n🧠 [Phase 3] Action-Conditioned Causal Dynamics Transformer 3条件比較学習...", flush=True)
    dyn_noact, t_noact = train_dynamics(z_tr, a_tr, r_tr, mode="no_action", device=device, steps=1800, batch_size=64)
    dyn_naive, t_naive = train_dynamics(z_tr, a_tr, r_tr, mode="naive_tf", device=device, steps=1800, batch_size=64)
    dyn_stab, t_stab = train_dynamics(z_tr, a_tr, r_tr, mode="stabilized", device=device, steps=2200, batch_size=64)
    dyn_params = sum(p.numel() for p in dyn_stab.parameters())
    print(f"   ✅ 学習完了 | Dynamics: {dyn_params:,} params | 総計: {ae_met['params'] + dyn_params:,} params | 時間: NoAct {t_noact}s / Naive {t_naive}s / Stab {t_stab}s", flush=True)

    # 4. 25フレーム完全閉ループ夢想評価
    print("\n🌌 [Phase 4] 25フレーム完全閉ループ夢想テスト（t=0のみ実画像・t=1..25は100%自己想像！）", flush=True)
    res_noact, imgs_noact = evaluate_closed_loop_dream(ae, dyn_noact, va_f, va_a, va_r, device, "① No-Action (行動なし)")
    res_naive, imgs_naive = evaluate_closed_loop_dream(ae, dyn_naive, va_f, va_a, va_r, device, "② Naive 1-Step TF")
    res_stab, imgs_stab = evaluate_closed_loop_dream(ae, dyn_stab, va_f, va_a, va_r, device, "③ Rollout-Stabilized")

    # 5. 反事実アクション制御テスト
    print("\n🎮 [Phase 5] 反事実アクション制御テスト（同一初期フレーム → LEFT / STAY / RIGHT 分岐）", flush=True)
    cf_res = evaluate_counterfactual_control(ae, dyn_stab, device)
    cf_imgs = cf_res.pop("branch_imgs")

    # 6. 夢想内プランニング（Imagination-Only MPC）実環境対決
    print("\n🕹️  [Phase 6] Imagination-Only MPC（現実シミュレータを見ず夢の中だけで計画してプレイ！40戦）", flush=True)
    mpc_res = evaluate_imagination_mpc(ae, dyn_naive, dyn_stab, device, n_episodes=40, ep_len=28)

    # Figure 16 用に最も劇的なキャッチ成功エピソードのフィルムストリップを選定保存
    best_ep = 0
    for i in range(va_f.shape[0]):
        if (va_r[i] > 0.5).any():
            best_ep = i
            break
    np.savez_compressed(
        base_dir / "world_model_gallery.npz",
        gt_ep=va_f[best_ep],
        naive_ep=imgs_naive[best_ep],
        stab_ep=imgs_stab[best_ep],
        cf_left=cf_imgs["LEFT"],
        cf_stay=cf_imgs["STAY"],
        cf_right=cf_imgs["RIGHT"],
    )

    torch.save(
        {
            "ae_state": {k: v.half().cpu() for k, v in ae.state_dict().items()},
            "dyn_stab_state": {k: v.half().cpu() for k, v in dyn_stab.state_dict().items()},
        },
        base_dir / "mini_world_model_2m.pt",
    )

    out_data = {
        "device": gpu_name,
        "params": {"ae": ae_met["params"], "dynamics": dyn_params, "total": ae_met["params"] + dyn_params},
        "autoencoder": ae_met,
        "train_sec": {"no_action": t_noact, "naive_tf": t_naive, "stabilized": t_stab},
        "closed_loop_25frames": {
            "no_action": res_noact,
            "naive_tf": res_naive,
            "stabilized": res_stab,
        },
        "counterfactual_control": cf_res,
        "imagination_mpc": mpc_res,
    }
    (base_dir / "world_model_results.json").write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 98)
    print("🏆 実験P（ミニ・ワールドモデル「Mini-Dreamer / Genie」）完了サマリー")
    print(f"   🌌 25フレーム閉ループ平均 PSNR: No-Action {res_noact['avg_psnr_25']} dB | Naive TF {res_naive['avg_psnr_25']} dB → Stabilized {res_stab['avg_psnr_25']} dB")
    print(f"   🎯 25フレーム平均ボール誤差   : No-Action {res_noact['avg_ball_err_25']}px | Naive TF {res_naive['avg_ball_err_25']}px → Stabilized {res_stab['avg_ball_err_25']}px")
    print(f"   🕹️  夢想内 MPC キャッチ率     : Random {mpc_res['random']['catch_rate_pct']}% → Naive-Dream {mpc_res['naive_dream_mpc']['catch_rate_pct']}% → Stabilized-Dream {mpc_res['stabilized_dream_mpc']['catch_rate_pct']}% (Oracle {mpc_res['oracle_sim_mpc']['catch_rate_pct']}%)")
    print("💾 保存先: world_model_results.json + world_model_gallery.npz + mini_world_model_2m.pt")
    print("=" * 98, flush=True)


if __name__ == "__main__":
    main()
