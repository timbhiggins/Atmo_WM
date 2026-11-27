"""
phys_jepa_wb2.py
=================
Global physics-informed world model on the WeatherBench 2 compatibility grid.

Same architecture and five-term objective as the regional version, with
geometry taken from wb2_config so that the trained model consumes exactly
the representation every WB2 forecast model can also be expressed in.

Built for an unattended multi-day run:
  * checkpoints every epoch, including optimiser and scheduler state
  * --resume picks up from the last checkpoint
  * early stopping on held-out forecast loss
  * per-epoch loss history appended to JSON as it goes, not at the end

Usage:
    python phys_jepa_wb2.py --level_set core --refiner
    python phys_jepa_wb2.py --level_set core --refiner --resume
"""

import os, sys, json, time, copy, argparse, warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import wb2_config as C
from wb2_config import (
    GRID_LAT, GRID_LON, PATCH_LAT, PATCH_LON, N_PL, N_PW, N_SPATIAL,
    SEQ_LEN, CACHE_DIR, TRAIN_PERIOD, NORMAL_TEST,
)


def patchify(frame, n_ch):
    """(B, C, H, W) -> (B, N_SPATIAL, C*ph*pw)"""
    B = frame.shape[0]
    f = frame.view(B, n_ch, N_PL, PATCH_LAT, N_PW, PATCH_LON)
    f = f.permute(0, 2, 4, 1, 3, 5)
    return f.reshape(B, N_SPATIAL, n_ch * PATCH_LAT * PATCH_LON)


def unpatchify(patches, n_ch):
    B = patches.shape[0]
    p = patches.view(B, N_PL, N_PW, n_ch, PATCH_LAT, PATCH_LON)
    p = p.permute(0, 3, 1, 4, 2, 5)
    return p.reshape(B, n_ch, GRID_LAT, GRID_LON)


def patch_means(patches, n_ch):
    """Physical target q: per-patch mean of every channel. (B, N, C)"""
    B, N, _ = patches.shape
    return patches.view(B, N, n_ch, PATCH_LAT * PATCH_LON).mean(-1)


class YearConcat:
    """
    Read-only concatenation of per-year memory-mapped arrays.

    np.concatenate would materialise every year in RAM at once (~20 GB for
    the core set over 8 years, more with DataLoader workers forking). This
    keeps each year as an mmap and resolves indices on access, so resident
    memory stays near zero and the OS page cache does the work.
    """
    def __init__(self, paths):
        self.arrs = [np.load(p, mmap_mode="r") for p in paths]
        self.lens = [a.shape[0] for a in self.arrs]
        self.offs = np.cumsum([0] + self.lens)
        self.shape = (int(self.offs[-1]),) + self.arrs[0].shape[1:]
        self.dtype = self.arrs[0].dtype

    def __len__(self):
        return self.shape[0]

    def _locate(self, i):
        j = int(np.searchsorted(self.offs, i, side="right") - 1)
        return j, i - int(self.offs[j])

    def window(self, start, length):
        """Contiguous slice, stitched across a year boundary if needed."""
        j, k = self._locate(start)
        if k + length <= self.lens[j]:
            return np.asarray(self.arrs[j][k:k + length])
        out, need, cur, pos = [], length, j, k
        while need > 0 and cur < len(self.arrs):
            take = min(need, self.lens[cur] - pos)
            out.append(np.asarray(self.arrs[cur][pos:pos + take]))
            need -= take; cur += 1; pos = 0
        return np.concatenate(out, axis=0)

    def frame(self, i):
        j, k = self._locate(i)
        return np.asarray(self.arrs[j][k])


def load_years(years, level_set):
    """Memory-mapped concatenation plus in-memory month/hour arrays."""
    paths = []
    for y in years:
        p = f"{CACHE_DIR}/norm_{level_set}_{y}.npy"
        if not os.path.exists(p):
            legacy = f"{CACHE_DIR}/norm_{y}.npy"      
            if os.path.exists(legacy):
                p = legacy
            else:
                raise FileNotFoundError(
                    f"{p} missing -- run preprocess_wb2.py "
                    f"--level_set {level_set}")
        paths.append(p)
    data = YearConcat(paths)
    ms = np.concatenate([np.load(f"{CACHE_DIR}/months_{y}.npy") for y in years])
    hs = np.concatenate([np.load(f"{CACHE_DIR}/hours_{y}.npy")  for y in years])
    return data, ms, hs


class WindowDataset(Dataset):
    """Sliding windows over a YearConcat. Only the window is read per item."""
    def __init__(self, data, horizon=1, stride=2):
        self.data = data
        self.H = horizon
        last = len(data) - SEQ_LEN - horizon
        self.starts = list(range(0, max(last, 0), stride))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        win = self.data.window(s, SEQ_LEN).astype(np.float32)
        tgt = self.data.frame(s + SEQ_LEN - 1 + self.H).astype(np.float32)
        return torch.from_numpy(win), torch.from_numpy(tgt)


class SpatialEncoder(nn.Module):
    def __init__(self, patch_dim, d, heads, layers, dropout):
        super().__init__()
        self.embed = nn.Linear(patch_dim, d)
        self.pos = nn.Parameter(torch.randn(1, N_SPATIAL, d) * 0.02)
        lyr = nn.TransformerEncoderLayer(d, heads, d * 4, dropout,
                                         batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(lyr, layers)
        self.norm = nn.LayerNorm(d)

    def forward(self, p):
        h = self.norm(self.tr(self.embed(p) + self.pos))
        return h, h.mean(1)


class CausalTemporal(nn.Module):
    """
    Causal self-attention over the sequence of pooled frame vectors.

    Uses TransformerEncoder, NOT TransformerDecoder. An earlier version
    called nn.TransformerDecoder(h, h, tgt_mask=causal): that masks the
    SELF-attention but leaves the CROSS-attention to `memory` unmasked, and
    memory was the same tensor. Every position could therefore attend to
    every other position, future included -- the module was not causal at
    all despite the name and the mask.

    The encoder form has one attention block, which the mask fully governs,
    and drops ~791k redundant cross-attention parameters.
    """
    def __init__(self, d, heads, layers, seq_len, dropout):
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, seq_len, d) * 0.02)
        lyr = nn.TransformerEncoderLayer(d, heads, d * 4, dropout,
                                         batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(lyr, layers)
        self.norm = nn.LayerNorm(d)
        self.register_buffer(
            "mask", torch.triu(torch.ones(seq_len, seq_len), 1).bool())

    def forward(self, x):
        """
        x : (B, T, N, D) per-patch features, or (B, T, D) pooled.

        For the 4-D case each SPATIAL LOCATION gets its own length-T causal
        sequence, so a patch attends to itself at earlier times. This is the
        pathway the pooled version lacked entirely: mean-pooling 800 patches
        into one 256-vector before temporal attention leaves the temporal
        block reasoning over 8 global averages, from which nothing
        location-specific can ever be recovered.
        """
        if x.dim() == 4:
            B, T, N, D = x.shape
            h = x + self.pos[:, :T].unsqueeze(2)         
            h = h.permute(0, 2, 1, 3).reshape(B * N, T, D)
            h = self.tr(h, mask=self.mask[:T, :T])
            h = h.reshape(B, N, T, D).permute(0, 2, 1, 3)
            return self.norm(h)
        T = x.shape[1]
        h = x + self.pos[:, :T]
        return self.norm(self.tr(h, mask=self.mask[:T, :T]))


class FieldRefiner(nn.Module):
    """Zero-initialised residual CNN over the assembled field: starts as an
    exact identity, learns to heal patch seams."""
    def __init__(self, n_ch, width, layers):
        super().__init__()
        mods, cin = [], n_ch
        for _ in range(max(layers - 1, 1)):
            mods += [nn.Conv2d(cin, width, 3, padding=1,
                               padding_mode="circular"), nn.GELU()]
            cin = width
        last = nn.Conv2d(cin, n_ch, 3, padding=1, padding_mode="circular")
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        mods.append(last)
        self.net = nn.Sequential(*mods)

    def forward(self, f):
        return f + self.net(f)


class PhysJEPAGlobal(nn.Module):
    def __init__(self, n_ch, patch_dim, d=256, phy_dim=128,
                 sp_heads=4, sp_layers=2, tp_heads=4, tp_layers=3,
                 seq_len=SEQ_LEN, dropout=0.1,
                 use_refiner=True, refiner_width=64, refiner_layers=3,
                 seq_readout=True, mask_frames=True, mask_prob=0.5):
        super().__init__()
        self.n_ch, self.d, self.phy_dim = n_ch, d, phy_dim
        self.spatial  = SpatialEncoder(patch_dim, d, sp_heads, sp_layers, dropout)
        self.temporal = CausalTemporal(d, tp_heads, tp_layers, seq_len, dropout)
        self.latent_head = nn.Sequential(
            nn.Linear(d * 2, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.lnorm = nn.LayerNorm(d)
        self.predictor = nn.Sequential(
            nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        self.pnorm = nn.LayerNorm(d)
        self.decoder = nn.Sequential(
            nn.Linear(d, d * 2), nn.GELU(),
            nn.Linear(d * 2, d * 2), nn.GELU(),
            nn.Linear(d * 2, patch_dim))
        self.projector = nn.Sequential(
            nn.Linear(phy_dim, phy_dim), nn.GELU(), nn.Linear(phy_dim, n_ch))
        self.retro = nn.Sequential(
            nn.Linear(phy_dim, phy_dim), nn.GELU(), nn.Linear(phy_dim, n_ch))
        self.seq_readout = seq_readout
        self.ch_idx = None          
        self.refiner = (FieldRefiner(n_ch, refiner_width, refiner_layers)
                        if use_refiner else None)
        self.mask_spat = nn.Parameter(torch.randn(1, N_SPATIAL, d) * 0.02)
        self.mask_frames = mask_frames
        self.mask_prob = mask_prob
        self.target = copy.deepcopy(self.spatial)
        for p in self.target.parameters():
            p.requires_grad_(False)

    def split(self, z):
        return z[..., :self.phy_dim], z[..., self.phy_dim:]

    @torch.no_grad()
    def update_target(self, decay):
        for pt, pc in zip(self.target.parameters(), self.spatial.parameters()):
            pt.mul_(decay).add_(pc.detach(), alpha=1 - decay)

    def forward(self, win, tgt=None):
        B, T = win.shape[:2]
        p = patchify(win.reshape(B * T, *win.shape[2:]), self.n_ch)
        p = p.reshape(B, T, N_SPATIAL, -1)

        spatials = []
        for t in range(T):
            h, _ = self.spatial(p[:, t])
            spatials.append(h)                            

        mask_idx = None
        if (self.mask_frames and self.training and T >= 4
                and torch.rand(1).item() < self.mask_prob):
            mask_idx = int(torch.randint(1, T - 1, (1,)).item())
            spatials[mask_idx] = self.mask_spat.expand(B, -1, -1)

        sp = torch.stack(spatials, 1)                     
        tseq = self.temporal(sp)                          

        last = spatials[-1]
        ctx = tseq[:, -1]                                 
        z_t = self.lnorm(self.latent_head(torch.cat([last, ctx], -1)))
        z_hat = self.pnorm(z_t + self.predictor(z_t))

        z_seq = None
        if self.seq_readout:
            z_seq = self.lnorm(self.latent_head(torch.cat([sp, tseq], -1)))

        pred = self.decoder(z_hat)
        field = unpatchify(pred, self.n_ch)
        if self.refiner is not None:
            field = self.refiner(field)
            pred = patchify(field, self.n_ch)

        z_star = None
        if tgt is not None:
            with torch.no_grad():
                z_star, _ = self.target(patchify(tgt, self.n_ch))
        return {"z_t": z_t, "z_hat": z_hat, "z_star": z_star, "z_seq": z_seq,
                "pred": pred, "pred_field": field, "mask_idx": mask_idx}


def sigreg(z):
    """
    Zero-mean / identity-covariance penalty on the residual subspace.
    Computed in float32: a 128x128 covariance accumulated in float16
    loses too much precision to be a useful gradient signal.
    """
    with torch.cuda.amp.autocast(enabled=False):
        x = z.float().reshape(-1, z.shape[-1])
        mu = x.mean(0); xc = x - mu
        cov = (xc.T @ xc) / max(x.shape[0] - 1, 1)
        eye = torch.eye(cov.shape[0], device=cov.device, dtype=cov.dtype)
        return (mu ** 2).sum() + ((cov - eye) ** 2).sum()


def spectral(pred, tgt, eps=1e-10):
    """
    Log power-spectrum matching, zonal.

    Runs in float32 with autocast disabled: cuFFT only supports half
    precision when the signal length is a power of two, and the zonal
    length here is 240. Casting is cheap next to the transformer, and
    log-of-power is numerically happier in float32 anyway.
    """
    with torch.cuda.amp.autocast(enabled=False):
        pred = pred.float()
        tgt = tgt.float()
        W = pred.shape[-1]
        wx = torch.hann_window(W, periodic=True, device=pred.device,
                               dtype=pred.dtype)
        Pp = (torch.fft.rfft((pred - pred.mean(-1, keepdim=True)) * wx,
                             dim=-1).abs() ** 2).mean((0, 2))
        Pt = (torch.fft.rfft((tgt - tgt.mean(-1, keepdim=True)) * wx,
                             dim=-1).abs() ** 2).mean((0, 2))
        return ((torch.log(Pp + eps) - torch.log(Pt + eps)) ** 2).mean()


def advective_residual(T_now, T_next, u_next, v_next, kappa=1.0):
    """
    Non-dimensional residual of  dT/dt + u.grad(T) = 0, evaluated with the
    fields AT t+1 for the advective part.

    Why t+1 and not t: an earlier version used the last INPUT frame's winds
    and gradients for both the predicted and the true residual. Those terms
    are then identical and cancel exactly in the difference, leaving nothing
    but the temperature forecast error divided by dt^2 -- numerically zero,
    and the winds never entered at all.

    Using the t+1 fields means the PREDICTED winds appear in the predicted
    residual and the TRUE winds in the true one, so the term actually
    penalises inconsistency between a model's own winds and its own
    temperature tendency. That coupling is what no other term in this
    objective enforces.

    Units are normalised anomalies and gradients are per gridpoint, so dt is
    absorbed into kappa rather than carried explicitly -- the residuals are
    compared to each other, not driven to zero.
    """
    dTdt = T_next - T_now
    dTdx = (torch.roll(T_next, -1, -1) - torch.roll(T_next, 1, -1)) * 0.5
    dTdy = torch.zeros_like(T_next)
    dTdy[:, 1:-1] = (T_next[:, 2:] - T_next[:, :-2]) * 0.5
    return dTdt + kappa * (u_next * dTdx + v_next * dTdy)


def losses(model, win, tgt, w):
    out = model(win, tgt)
    tp = patchify(tgt, model.n_ch)
    q_t = patch_means(patchify(win[:, -1], model.n_ch), model.n_ch)
    q_h = patch_means(tp, model.n_ch)

    L_f = F.mse_loss(out["pred"], tp)

    pf = out["pred_field"]
    dxp = pf[..., 1:] - pf[..., :-1]; dyp = pf[..., 1:, :] - pf[..., :-1, :]
    dxt = tgt[..., 1:] - tgt[..., :-1]; dyt = tgt[..., 1:, :] - tgt[..., :-1, :]
    L_g = F.mse_loss(dxp, dxt) + F.mse_loss(dyp, dyt)
    L_sp = spectral(pf, tgt)

    L_j = F.mse_loss(out["z_hat"], out["z_star"].detach())
    zp, _ = model.split(out["z_t"])
    zh, zr = model.split(out["z_hat"])
    g_t, g_h = model.projector(zp), model.projector(zh)
    L_s = F.mse_loss(g_t, q_t) + F.mse_loss(g_h, q_h)
    L_d = F.mse_loss(g_h - g_t, q_h - q_t)
    L_r = sigreg(zr)

    L_seq = tp.new_zeros(())
    q_all = None
    if out.get("z_seq") is not None and w.get("seq", 0.0) > 0:
        Tn = win.shape[1]
        q_all = torch.stack(
            [patch_means(patchify(win[:, k], model.n_ch), model.n_ch)
             for k in range(Tn)], dim=1)                   
        zs_phy, _ = model.split(out["z_seq"][:, 1:])        
        L_seq = F.mse_loss(model.retro(zs_phy),
                           q_all[:, :-1] - q_all[:, 1:])

    L_mask = tp.new_zeros(())
    q_mask = None
    mi = out.get("mask_idx")
    if mi is not None and out.get("z_seq") is not None and w.get("mask", 0.0) > 0:
        q_mask = patch_means(patchify(win[:, mi], model.n_ch), model.n_ch)
        zm_phy, _ = model.split(out["z_seq"][:, mi])
        L_mask = F.mse_loss(model.projector(zm_phy), q_mask)

    L_retro = tp.new_zeros(())
    q_prev = q_t
    if w.get("retro", 0.0) > 0 and win.shape[1] >= 2:
        q_prev = patch_means(patchify(win[:, -2], model.n_ch), model.n_ch)
        L_retro = F.mse_loss(model.retro(zp), q_prev - q_t)

    L_adv = tp.new_zeros(())
    r_true = tp
    if w.get("adv", 0.0) > 0 and model.ch_idx is not None:
        iT, iu, iv = model.ch_idx
        T0 = win[:, -1, iT]
        r_pred = advective_residual(T0, pf[:, iT], pf[:, iu], pf[:, iv])
        r_true = advective_residual(T0, tgt[:, iT], tgt[:, iu], tgt[:, iv])
        L_adv = F.mse_loss(r_pred, r_true)

    def _ratio(loss, target):
        v = target.var()
        return float(loss / v) if float(v) > 1e-12 else float("nan")

    skill = {
        "state_r": _ratio(F.mse_loss(g_h, q_h), q_h),
        **({"mask_r": _ratio(L_mask, q_mask)} if q_mask is not None else {}),
        "dyn_r":   _ratio(L_d, q_h - q_t),
        "adv_r":   _ratio(L_adv, r_true) if w.get("adv", 0.0) > 0 else float("nan"),
    }
    if w.get("retro", 0.0) > 0 and win.shape[1] >= 2:
        skill["retro_r"] = _ratio(L_retro, q_prev - q_t)
    if out.get("z_seq") is not None and w.get("seq", 0.0) > 0:
        skill["seq_r"] = _ratio(L_seq, q_all[:, :-1] - q_all[:, 1:])

    total = (L_f + w["g"] * L_g + w["spec"] * L_sp + w["a"] * L_j
             + w["b"] * L_r + w["s"] * L_s + w["d"] * L_d
             + w.get("seq", 0.0) * L_seq + w.get("retro", 0.0) * L_retro
             + w.get("adv", 0.0) * L_adv + w.get("mask", 0.0) * L_mask)
    return total, {"total": float(total), "forecast": float(L_f),
                   "grad": float(L_g), "spec": float(L_sp), "jepa": float(L_j),
                   "state": float(L_s), "dyn": float(L_d), "sigreg": float(L_r),
                   "seq": float(L_seq), "retro": float(L_retro),
                   "adv": float(L_adv), "mask": float(L_mask), **skill}


def main(a):
    if not torch.cuda.is_available():
        print("=" * 70, flush=True)
        print("ERROR: CUDA not available. This model is far too large to train"
              " on CPU;", flush=True)
        print("attention tensors alone will exhaust host RAM.", flush=True)
        print(f"  torch      : {torch.__version__}", flush=True)
        print(f"  built with : {torch.version.cuda}", flush=True)
        print(f"  python     : {sys.executable}", flush=True)
        print("", flush=True)
        print("Most likely the wrong conda environment is active. Check that"
              " the job", flush=True)
        print("activates the env that has a CUDA build of torch, and that the"
              " node", flush=True)
        print("actually has a GPU allocated (--gres=gpu:...).", flush=True)
        print("Override with --allow_cpu only for a tiny smoke test.",
              flush=True)
        print("=" * 70, flush=True)
        if not a.allow_cpu:
            sys.exit(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        _ = torch.zeros(1, device="cuda"); torch.cuda.synchronize()
        print(f"GPU: {torch.cuda.get_device_name(0)}  "
              f"{torch.cuda.get_device_properties(0).total_memory/1e9:.0f} GB",
              flush=True)
        print(f"python: {sys.executable}", flush=True)

    n_ch = C.n_channels(a.level_set)
    pdim = C.patch_dim(a.level_set)
    print(C.summary(a.level_set), flush=True)

    yr_tr = list(range(int(TRAIN_PERIOD[0][:4]), int(TRAIN_PERIOD[1][:4]) + 1))
    yr_te = list(range(int(NORMAL_TEST[0][:4]),  int(NORMAL_TEST[1][:4]) + 1))
    print(f"loading train years {yr_tr}", flush=True)
    tr_data, _, _ = load_years(yr_tr, a.level_set)
    gb = np.prod(tr_data.shape) * 2 / 1e9
    print(f"  {tr_data.shape}  {gb:.1f} GB float16 (memory-mapped)", flush=True)
    print(f"loading val year {yr_te}", flush=True)
    va_data, _, _ = load_years(yr_te, a.level_set)

    tr_ds = WindowDataset(tr_data, a.horizon, a.stride)
    va_ds = WindowDataset(va_data, a.horizon, SEQ_LEN)
    dl_kw = dict(num_workers=a.workers, pin_memory=True)
    if a.workers > 0:
        dl_kw.update(persistent_workers=True, prefetch_factor=2,
                     timeout=a.dl_timeout)
        print(f"  NOTE: workers={a.workers} with an mmap cache on shared "
              f"storage can deadlock; use --workers 0 if an epoch stalls",
              flush=True)
    tr_dl = DataLoader(tr_ds, batch_size=a.batch_size, shuffle=True,
                       drop_last=True, **dl_kw)
    va_dl = DataLoader(va_ds, batch_size=a.batch_size, shuffle=False, **dl_kw)
    print(f"windows: {len(tr_ds)} train / {len(va_ds)} val", flush=True)

    model = PhysJEPAGlobal(n_ch, pdim, a.hidden_dim, a.phy_dim,
                           a.spatial_heads, a.spatial_layers,
                           a.temporal_heads, a.temporal_layers,
                           SEQ_LEN, 0.1, a.refiner,
                           a.refiner_width, a.refiner_layers,
                           a.seq_readout, a.mask_frames, a.mask_prob).to(dev)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters: {n_par:,}", flush=True)

    names = C.channel_names(a.level_set)
    if all(k in names for k in ("T850", "U850", "V850")):
        model.ch_idx = (names.index("T850"), names.index("U850"),
                        names.index("V850"))
    else:
        model.ch_idx = None
        if a.lambda_adv > 0:
            print("  no T850/U850/V850 -> advective term disabled", flush=True)

    if a.decoder_only:
        w = dict(g=0.0, spec=0.0, a=0.0, b=0.0, s=0.0, d=0.0,
                 seq=0.0, retro=0.0, adv=0.0, mask=0.0)
        model.mask_frames = False
        print("MODE: decoder-only ablation", flush=True)
    else:
        w = dict(g=a.lambda_g, spec=a.lambda_spec, a=a.alpha,
                 b=a.beta, s=a.lambda_s, d=a.lambda_d,
                 seq=a.lambda_seq, retro=a.lambda_retro, adv=a.lambda_adv,
                 mask=a.lambda_mask)
    print(f"weights: {w}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=a.amp)

    start_ep, best_val, since_best = 1, float("inf"), 0
    hist = []
    if a.resume and os.path.exists(a.ckpt):
        ck = torch.load(a.ckpt, map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sch.load_state_dict(ck["sch"]); start_ep = ck["epoch"] + 1
        best_val, since_best = ck["best_val"], ck["since_best"]
        hist = ck.get("hist", [])
        print(f"resumed from epoch {ck['epoch']} (best val {best_val:.5f})",
              flush=True)

    hdr = ["epoch", "total", "forecast", "grad", "spec", "jepa",
           "state", "dyn", "sigreg", "seq", "retro", "adv", "mask",
           "val_fc", "min"]
    print("  " + f"{'epoch':>8}" + "".join(f"{h:>9}" for h in hdr[1:13])
          + f"{'val_fc':>9}{'min':>7}", flush=True)

    for ep in range(start_ep, a.epochs + 1):
        t0 = time.time()
        model.train()
        acc = {k: 0.0 for k in hdr[1:13]}
        rat = {}
        n = 0
        t_batch = time.time()
        for bi, (win, tgt) in enumerate(tr_dl):
            if a.heartbeat and bi % a.heartbeat == 0:
                print(f"    ep{ep} batch {bi}/{len(tr_dl)} "
                      f"({time.time()-t_batch:.0f}s)", flush=True)
                t_batch = time.time()
            win = win.to(dev, non_blocking=True)
            tgt = tgt.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=a.amp):
                total, terms = losses(model, win, tgt, w)
            scaler.scale(total).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
            model.update_target(a.ema_decay)
            b = win.shape[0]
            for k in acc:
                acc[k] += terms[k] * b
            for k, v in terms.items():
                if k.endswith("_r") and np.isfinite(v):
                    rat[k] = rat.get(k, 0.0) + v * b
            n += b

        sch.step()
        model.eval()         
        vt, vn = 0.0, 0
        with torch.no_grad():
            for win, tgt in va_dl:
                win = win.to(dev, non_blocking=True)
                tgt = tgt.to(dev, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=a.amp):
                    _, t_ = losses(model, win, tgt, w)
                vt += t_["forecast"] * win.shape[0]; vn += win.shape[0]
        val = vt / max(vn, 1)

        row = {k: acc[k] / n for k in acc}
        row.update(epoch=ep, val_fc=val, min=(time.time() - t0) / 60)
        hist.append(row)
        print("  " + f"{ep:>8d}" +
              "".join(f"{row[k]:>9.5f}" for k in hdr[1:13]) +
              f"{val:>9.5f}{row['min']:>7.1f}", flush=True)

        if rat:
            print("             skill (MSE / variance of that term's own "
                  "target; ~1.0 = doing nothing): " +
                  "  ".join(f"{k[:-2]} {rat[k]/n:.3f}" for k in sorted(rat)),
                  flush=True)

        improved = val < best_val - a.min_delta
        if improved:
            best_val, since_best = val, 0
            torch.save({"model": model.state_dict(), "cfg": vars(a)},
                       a.ckpt.replace(".pt", "_best.pt"))
        else:
            since_best += 1

        tmp_ck = a.ckpt + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sch": sch.state_dict(), "epoch": ep,
                    "best_val": best_val, "since_best": since_best,
                    "hist": hist, "cfg": vars(a)}, tmp_ck)
        os.replace(tmp_ck, a.ckpt)
        with open(a.loss_log, "w") as f:
            json.dump(hist, f, indent=2)

        if since_best >= a.patience:
            print(f"early stop at epoch {ep} (best {best_val:.5f})", flush=True)
            break

    print(f"done. best val forecast {best_val:.5f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--level_set", default="core", choices=list(C.LEVEL_SETS))
    p.add_argument("--horizon",   type=int, default=1)
    p.add_argument("--stride",    type=int, default=2)
    p.add_argument("--hidden_dim",      type=int, default=256)
    p.add_argument("--phy_dim",         type=int, default=128)
    p.add_argument("--spatial_heads",   type=int, default=4)
    p.add_argument("--spatial_layers",  type=int, default=2)
    p.add_argument("--temporal_heads",  type=int, default=4)
    p.add_argument("--temporal_layers", type=int, default=3)
    p.add_argument("--refiner",        action="store_true", default=True)
    p.add_argument("--no_refiner",     dest="refiner", action="store_false")
    p.add_argument("--refiner_width",  type=int, default=64)
    p.add_argument("--refiner_layers", type=int, default=3)
    p.add_argument("--alpha",    type=float, default=1.0)
    p.add_argument("--beta",     type=float, default=0.01)
    p.add_argument("--lambda_s", type=float, default=1.0)
    p.add_argument("--lambda_d", type=float, default=1.0)
    p.add_argument("--lambda_g", type=float, default=1.0)
    p.add_argument("--lambda_spec", type=float, default=0.01)
    p.add_argument("--lambda_seq",   type=float, default=1.0,
                   help="state readout at every causal position")
    p.add_argument("--lambda_retro", type=float, default=0.5,
                   help="retrodiction; breaks time-reversal symmetry")
    p.add_argument("--lambda_mask",  type=float, default=1.0,
                   help="masked-frame reconstruction; the only term that "
                        "cannot be satisfied from local features")
    p.add_argument("--no_mask_frames", dest="mask_frames",
                   action="store_false", default=True)
    p.add_argument("--mask_prob", type=float, default=0.5,
                   help="fraction of batches with a frame withheld; the rest "
                        "give the forecast path clean gradients")
    p.add_argument("--lambda_adv",   type=float, default=0.1,
                   help="advective consistency between own winds and own "
                        "temperature tendency")
    p.add_argument("--no_seq_readout", dest="seq_readout",
                   action="store_false", default=True)
    p.add_argument("--decoder_only", action="store_true")
    p.add_argument("--ema_decay", type=float, default=0.996)
    p.add_argument("--epochs",     type=int,   default=200)
    p.add_argument("--patience",   type=int,   default=15)
    p.add_argument("--min_delta",  type=float, default=1e-5)
    p.add_argument("--lr",         type=float, default=5e-4)
    p.add_argument("--batch_size", type=int,   default=8)
    p.add_argument("--workers",    type=int,   default=0,
                   help="0 avoids worker deadlocks on mmap'd shared storage")
    p.add_argument("--dl_timeout", type=int,   default=600,
                   help="seconds before a stalled worker raises, if workers>0")
    p.add_argument("--heartbeat",  type=int,   default=0,
                   help="print progress every N batches (0 = off)")
    p.add_argument("--amp",        action="store_true", default=True)
    p.add_argument("--no_amp",     dest="amp", action="store_false")
    p.add_argument("--allow_cpu",  action="store_true",
                   help="permit CPU execution; only for a tiny smoke test")
    p.add_argument("--resume",     action="store_true")
    p.add_argument("--ckpt",       default="phys_jepa_wb2.pt")
    p.add_argument("--loss_log",   default="phys_jepa_wb2_loss.json")
    main(p.parse_args())