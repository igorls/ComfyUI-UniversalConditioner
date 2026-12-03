"""Shared Ridge math, FP32 regularized Cholesky solver, DiT-sensitivity weighting, low-rank SVD, and masked evaluation helpers."""

import math
import os
import time

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt


def evaluate_predictions(y_pred, y_true):
    """Return (mean_cosine, pooled_r2) on float32 tensors [N, D]."""
    p = y_pred.float()
    t = y_true.float()
    cos = torch.nn.functional.cosine_similarity(p, t, dim=-1).mean().item()
    ss_res = (t - p).pow(2).sum()
    ss_tot = (t - t.mean(dim=0, keepdim=True)).pow(2).sum().clamp(min=1e-6)
    r2 = 1.0 - (ss_res / ss_tot).item()
    return cos, r2


def eval_masked(y_pred, y_true, mask=None):
    """Return (cos, r2, rel_l2, norm_ratio) on float32 tensors."""
    if mask is not None:
        if not mask.any():
            return 0.0, 0.0, 0.0, 1.0
        y_pred = y_pred[mask]
        y_true = y_true[mask]
    cos, r2 = evaluate_predictions(y_pred, y_true)
    t_norm = y_true.norm(dim=-1).clamp(min=1e-6)
    p_norm = y_pred.norm(dim=-1)
    rel_l2 = ((y_pred - y_true).norm(dim=-1) / t_norm).mean().item()
    norm_ratio = (p_norm / t_norm).mean().item()
    return cos, r2, rel_l2, norm_ratio


def eval_std_r2(y_pred, y_true, m_out, s_out, mask=None):
    """Pooled R2 in standardized output space (immune to single-channel variance skew)."""
    if mask is not None:
        if not mask.any():
            return 0.0
        y_pred = y_pred[mask]
        y_true = y_true[mask]
    pn = (y_pred - m_out) / s_out
    yn = (y_true - m_out) / s_out
    num = (pn - yn).pow(2).sum()
    den = (yn - yn.mean(dim=0, keepdim=True)).pow(2).sum().clamp(min=1e-6)
    return 1.0 - (num / den).item()


def compute_gram(X_train, Y_train, device="cuda"):
    """Compute standardized (xtx, xty, mean_in, std_in, mean_out, std_out) using streaming GPU
    moments and row-tiled FP32->FP64 Gram accumulation (no full-matrix CPU float copy or 10 GiB temp)."""
    n_rows, d_in = X_train.shape
    d_out = Y_train.shape[1]
    chunk = 8192

    # Two-pass streaming FP64 mean/var on GPU: immune to cancellation and zero full-matrix CPU float copy
    sum_x = torch.zeros(d_in, dtype=torch.float64, device=device)
    sum_y = torch.zeros(d_out, dtype=torch.float64, device=device)
    for i in range(0, n_rows, chunk):
        sum_x.add_(X_train[i : i + chunk].to(device=device, dtype=torch.float32).sum(dim=0, dtype=torch.float64))
        sum_y.add_(Y_train[i : i + chunk].to(device=device, dtype=torch.float32).sum(dim=0, dtype=torch.float64))
    m_in = (sum_x / max(1, n_rows)).float()
    m_out = (sum_y / max(1, n_rows)).float()
    ss_x = torch.zeros(d_in, dtype=torch.float64, device=device)
    ss_y = torch.zeros(d_out, dtype=torch.float64, device=device)
    for i in range(0, n_rows, chunk):
        dx = X_train[i : i + chunk].to(device=device, dtype=torch.float32) - m_in
        dy = Y_train[i : i + chunk].to(device=device, dtype=torch.float32) - m_out
        ss_x.add_(dx.pow(2).sum(dim=0, dtype=torch.float64))
        ss_y.add_(dy.pow(2).sum(dim=0, dtype=torch.float64))
    denom = max(1, n_rows - 1)
    s_in = (ss_x / denom).sqrt().float().clamp(min=1e-6)
    s_out = (ss_y / denom).sqrt().float().clamp(min=1e-6)
    mean_in, std_in = m_in.cpu(), s_in.cpu()
    mean_out, std_out = m_out.cpu(), s_out.cpu()
    del sum_x, sum_y, ss_x, ss_y

    xtx = torch.zeros(d_in, d_in, dtype=torch.float64, device=device)
    xty = torch.zeros(d_in, d_out, dtype=torch.float64, device=device)
    row_tile = 8192
    for i in range(0, n_rows, chunk):
        xb = (X_train[i : i + chunk].to(device=device, dtype=torch.float32) - m_in) / s_in
        yb = (Y_train[i : i + chunk].to(device=device, dtype=torch.float32) - m_out) / s_out
        for r0 in range(0, d_in, row_tile):
            r1 = min(d_in, r0 + row_tile)
            xtx[r0:r1].add_((xb[:, r0:r1].T @ xb).double())
        xty.add_((xb.T @ yb).double())
    return xtx, xty, mean_in, std_in, mean_out, std_out


def solve_multi_block_ridge(xtx, xty, block_sizes, block_lambdas, device="cuda"):
    """Solve SPD (X^T X + diag(lam_0..., lam_1..., ...)) W = X^T Y via fast FP32 Cholesky
    with automatic FP64 fallback if ill-conditioned."""
    d_in = xtx.shape[0]
    if len(block_sizes) != len(block_lambdas):
        raise ValueError("block_sizes and block_lambdas must have the same length")
    if sum(int(s) for s in block_sizes) != d_in:
        raise ValueError("sum(block_sizes)=%d != d_in=%d" % (sum(int(s) for s in block_sizes), d_in))
    reg = torch.empty((d_in,), dtype=torch.float64, device=device)
    off = 0
    for sz, lam in zip(block_sizes, block_lambdas):
        sz_i = int(sz)
        if sz_i > 0:
            reg[off : off + sz_i] = float(lam)
            off += sz_i
    A32 = xtx.float()
    A32.diagonal().add_(reg.float())
    L, info = torch.linalg.cholesky_ex(A32)
    del A32
    if int(info.item()) == 0:
        W = torch.cholesky_solve(xty.float(), L)
        del L
        if torch.isfinite(W).all():
            return W
    else:
        del L
    A64 = xtx.clone()
    A64.diagonal().add_(reg)
    return torch.linalg.solve(A64, xty).float()


def solve_block_ridge(xtx, xty, d_main, lam_main, lam_emb, device="cuda"):
    """Solve SPD (X^T X + diag(lam_main..., lam_emb...)) W = X^T Y via fast FP32 Cholesky
    with automatic FP64 fallback if ill-conditioned."""
    d_in = xtx.shape[0]
    if d_main < d_in:
        return solve_multi_block_ridge(xtx, xty, [d_main, d_in - d_main], [lam_main, lam_emb], device=device)
    return solve_multi_block_ridge(xtx, xty, [d_in], [lam_main], device=device)


def solve_dual_multi_block_ridge(X_train, Y_train, block_sizes, block_lambdas, device="cuda", col_tile=4096):
    """Exact dual Multi-Block Ridge solver: O(N^2 d) + O(N^3) instead of O(d^3).

    Identical mathematically to compute_gram + solve_multi_block_ridge via the Woodbury identity
    W = Lambda^{-1} X^T (X Lambda^{-1} X^T + I)^{-1} Y, using <2 GB VRAM when N < d_in.
    Returns (W_cpu_fp32, mean_in, std_in, mean_out, std_out).
    """
    n_rows, d_in = X_train.shape
    d_out = Y_train.shape[1]
    if len(block_sizes) != len(block_lambdas) or sum(int(s) for s in block_sizes) != d_in:
        raise ValueError("block_sizes must match block_lambdas and sum to d_in=%d" % d_in)
    X = X_train.float()
    Y = Y_train.float()
    mean_in = X.mean(dim=0)
    std_in = X.std(dim=0).clamp(min=1e-6)
    mean_out = Y.mean(dim=0)
    std_out = Y.std(dim=0).clamp(min=1e-6)

    inv_sqrt_lam = torch.empty((d_in,), dtype=torch.float32)
    off = 0
    for sz, lam in zip(block_sizes, block_lambdas):
        sz_i = int(sz)
        if sz_i > 0:
            inv_sqrt_lam[off : off + sz_i] = 1.0 / math.sqrt(max(float(lam), 1e-12))
            off += sz_i

    G = torch.zeros(n_rows, n_rows, dtype=torch.float32, device=device)
    for c0 in range(0, d_in, col_tile):
        c1 = min(d_in, c0 + col_tile)
        xc = ((X[:, c0:c1] - mean_in[c0:c1]) / std_in[c0:c1]) * inv_sqrt_lam[c0:c1]
        xc_g = xc.to(device=device)
        G.addmm_(xc_g, xc_g.T)
        del xc, xc_g
    G.diagonal().add_(1.0)
    L, info = torch.linalg.cholesky_ex(G)
    yn_g = ((Y - mean_out) / std_out).to(device=device)
    if int(info.item()) == 0:
        alpha = torch.cholesky_solve(yn_g, L)
    else:
        alpha = torch.linalg.solve(G.double(), yn_g.double()).float()
    del G, L, yn_g

    W = torch.empty(d_in, d_out, dtype=torch.float32)
    for c0 in range(0, d_in, col_tile):
        c1 = min(d_in, c0 + col_tile)
        xc = ((X[:, c0:c1] - mean_in[c0:c1]) / std_in[c0:c1]) * inv_sqrt_lam[c0:c1]
        scale = inv_sqrt_lam[c0:c1].to(device=device).unsqueeze(1)
        W[c0:c1] = ((xc.to(device=device).T @ alpha) * scale).cpu()
        del xc, scale
    del alpha
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return W, mean_in, std_in, mean_out, std_out


def solve_dual_block_ridge(X_train, Y_train, d_main, lam_main, lam_emb, device="cuda", col_tile=4096):
    """Exact dual Two-Block Ridge solver: delegates to `solve_dual_multi_block_ridge`."""
    d_in = X_train.shape[1]
    if d_main < d_in:
        return solve_dual_multi_block_ridge(
            X_train, Y_train, [d_main, d_in - d_main], [lam_main, lam_emb], device=device, col_tile=col_tile
        )
    return solve_dual_multi_block_ridge(
        X_train, Y_train, [d_in], [lam_main], device=device, col_tile=col_tile
    )


def fit_multi_block_ridge(
    X_tr,
    Y_tr,
    X_te,
    Y_te,
    T_te,
    block_sizes,
    E_te=None,
    X_val=None,
    Y_val=None,
    T_val=None,
    E_val=None,
    dit_reader=None,
    device="cuda",
    lam_mains=None,
    lam_embs=None,
    n_passes=2,
    has_emb_tail=True,
):
    """Coordinate-descent per-block Ridge regularization (separate lambda per tap layer + embed_tokens).

    When `(X_val, Y_val, T_val)` is supplied, all lambda selection runs strictly on the validation
    split (fitted on `X_tr, Y_tr`), and final metrics are evaluated on untouched `(X_te, Y_te, T_te)`.
    """
    t0 = time.perf_counter()
    block_sizes = [int(s) for s in block_sizes if int(s) > 0]
    d_in = X_tr.shape[1]
    if sum(block_sizes) != d_in:
        raise ValueError("sum(block_sizes)=%d != d_in=%d" % (sum(block_sizes), d_in))
    n_blocks = len(block_sizes)
    has_emb = bool(has_emb_tail and n_blocks >= 2)
    d_main = sum(block_sizes[:-1]) if has_emb else d_in

    xtx, xty, m_in, s_in, m_out, s_out = compute_gram(X_tr, Y_tr, device=device)
    mi_g, si_g = m_in.to(device), s_in.to(device)
    mo_g, so_g = m_out.to(device), s_out.to(device)

    use_val = X_val is not None and Y_val is not None and T_val is not None and X_val.shape[0] > 0
    X_sel_n = ((X_val.float().to(device) - mi_g) / si_g).float() if use_val else ((X_te.float().to(device) - mi_g) / si_g).float()
    Y_sel_g = Y_val.float().to(device) if use_val else Y_te.float().to(device)
    T_sel_g = T_val.to(device) if use_val else T_te.to(device)
    E_sel_raw = E_val if use_val else E_te
    has_edits_sel = bool(E_sel_raw is not None and E_sel_raw.any())
    E_sel_g = E_sel_raw.to(device) if has_edits_sel else None

    def score_W(W):
        pred = (X_sel_n @ W) * so_g + mo_g
        ac, ar, arel, _ = eval_masked(pred, Y_sel_g)
        tc, tr2, trel, tnorm = eval_masked(pred, Y_sel_g, T_sel_g)
        ec, er2, erel, enorm = eval_masked(pred, Y_sel_g, E_sel_g) if has_edits_sel else (0.0, 0.0, 0.0, 1.0)
        raw_sc = (0.30 * ac + 0.35 * tc + 0.35 * ec) if has_edits_sel else (0.45 * ac + 0.55 * tc)
        if dit_reader is not None:
            dtc, dtr2 = eval_dit_reader(pred, Y_sel_g, dit_reader, mask=T_sel_g)[:2]
            dac, dar2 = eval_dit_reader(pred, Y_sel_g, dit_reader)[:2]
            sc = 0.50 * raw_sc + 0.25 * (0.45 * dac + 0.55 * dtc) + 0.25 * (0.40 * dar2 + 0.60 * dtr2)
        else:
            sc = raw_sc
        return sc, (ac, ar, arel, tc, tr2, trel, tnorm, ec, er2, erel, enorm)

    if lam_mains is None:
        lam_mains = (3000.0, 10000.0, 30000.0, 100000.0)
    if lam_embs is None:
        lam_embs = (300.0, 1000.0, 3000.0, 10000.0, 30000.0) if has_emb else (0.0,)

    # Stage 1: Two-block warm start
    best_sc = None
    best_lams = None
    best_W = None
    for lm in lam_mains:
        for le in lam_embs:
            lams = ([float(lm)] * (n_blocks - 1) + [float(le)]) if has_emb else ([float(lm)] * n_blocks)
            W = solve_multi_block_ridge(xtx, xty, block_sizes, lams, device=device)
            sc, _ = score_W(W)
            if best_sc is None or sc > best_sc:
                best_sc = sc
                best_lams = list(lams)
                best_W = W

    # Stage 2: Coordinate descent per block
    mults = (0.1, 0.25, 0.5, 2.0, 4.0, 10.0)
    lam_lo, lam_hi = 10.0, 2e6
    for _ in range(int(n_passes)):
        improved = False
        for b in range(n_blocks):
            cur_val = best_lams[b]
            for mult in mults:
                cand_val = min(lam_hi, max(lam_lo, cur_val * mult))
                if abs(cand_val - best_lams[b]) < 1e-6:
                    continue
                trial = list(best_lams)
                trial[b] = cand_val
                W = solve_multi_block_ridge(xtx, xty, block_sizes, trial, device=device)
                sc, _ = score_W(W)
                if sc > best_sc + 1e-6:
                    best_sc = sc
                    best_lams = trial
                    best_W = W
                    improved = True
        if not improved:
            break

    # Final evaluation on X_te, Y_te, T_te
    X_te_n = ((X_te.float().to(device) - mi_g) / si_g).float()
    Y_te_g = Y_te.float().to(device)
    T_te_g = T_te.to(device)
    has_edits_te = bool(E_te is not None and E_te.any())
    E_te_g = E_te.to(device) if has_edits_te else None
    pred_te = (X_te_n @ best_W) * so_g + mo_g
    ac, ar, arel, _ = eval_masked(pred_te, Y_te_g)
    tc, tr2, trel, tnorm = eval_masked(pred_te, Y_te_g, T_te_g)
    ec, er2, erel, enorm = eval_masked(pred_te, Y_te_g, E_te_g) if has_edits_te else (0.0, 0.0, 0.0, 1.0)
    lam_main_avg = sum(best_lams[:-1]) / max(1, len(best_lams) - 1) if has_emb else (sum(best_lams) / max(1, len(best_lams)))
    lam_emb_val = best_lams[-1] if has_emb else 0.0

    best = {
        "score": best_sc,
        "W": best_W.cpu(),
        "block_sizes": list(block_sizes),
        "block_lambdas": [float(x) for x in best_lams],
        "lam_main": float(lam_main_avg),
        "lam_emb": float(lam_emb_val),
        "lambda": float(lam_main_avg),
        "cos": ac,
        "r2": ar,
        "rel": arel,
        "typo_cos": tc,
        "typo_r2": tr2,
        "typo_rel": trel,
        "typo_norm": tnorm,
        "edit_cos": ec,
        "edit_r2": er2,
        "edit_rel": erel,
        "edit_norm": enorm,
        "mean_in": m_in,
        "std_in": s_in,
        "mean_out": m_out,
        "std_out": s_out,
    }
    lam_fmt = "[" + ", ".join(f"{v:.0f}" for v in best_lams) + "]"
    edit_str = (
        f" | EDIT cos={ec:.4f} r2={er2:.4f} norm={enorm:.3f}"
        if has_edits_te
        else ""
    )
    print(
        f"[Multi-Block Ridge] best lams={lam_fmt} "
        f"({time.perf_counter()-t0:.1f}s) | ALL cos={ac:.4f} r2={ar:.4f} rel={arel:.4f} | "
        f"FOCUS cos={tc:.4f} r2={tr2:.4f} norm={tnorm:.3f}{edit_str}",
        flush=True,
    )
    del xtx, xty, best_W
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best


def fit_two_block_ridge(
    X_tr, Y_tr, X_te, Y_te, T_te, d_main, E_te=None, device="cuda", lam_mains=None, lam_embs=None
):
    """Sweep independent (lam_main, lam_emb) regularization on GPU."""
    t0 = time.perf_counter()
    xtx, xty, m_in, s_in, m_out, s_out = compute_gram(X_tr, Y_tr, device=device)
    d_in = X_tr.shape[1]
    has_emb = d_main < d_in
    has_edits = bool(E_te is not None and E_te.any())

    X_te_n = ((X_te.float().to(device) - m_in.to(device)) / s_in.to(device)).float()
    Y_te_g = Y_te.float().to(device)
    T_te_g = T_te.to(device)
    E_te_g = E_te.to(device) if has_edits else None
    mo_g, so_g = m_out.to(device), s_out.to(device)

    if lam_mains is None:
        lam_mains = (3000.0, 10000.0, 30000.0, 100000.0)
    if lam_embs is None:
        lam_embs = (300.0, 1000.0, 3000.0, 10000.0, 30000.0) if has_emb else (0.0,)

    best = None
    for lm in lam_mains:
        for le in lam_embs:
            W = solve_block_ridge(xtx, xty, d_main, lm, le, device=device)
            pred = (X_te_n @ W) * so_g + mo_g
            ac, ar, arel, _ = eval_masked(pred, Y_te_g)
            tc, tr2, trel, tnorm = eval_masked(pred, Y_te_g, T_te_g)
            ec, er2, erel, enorm = eval_masked(pred, Y_te_g, E_te_g) if has_edits else (0.0, 0.0, 0.0, 1.0)
            score = (0.30 * ac + 0.35 * tc + 0.35 * ec) if has_edits else (0.45 * ac + 0.55 * tc)
            if best is None or score > best["score"]:
                best = {
                    "score": score,
                    "W": W.cpu(),
                    "lam_main": lm,
                    "lam_emb": le,
                    "lambda": lm,
                    "cos": ac,
                    "r2": ar,
                    "rel": arel,
                    "typo_cos": tc,
                    "typo_r2": tr2,
                    "typo_rel": trel,
                    "typo_norm": tnorm,
                    "edit_cos": ec,
                    "edit_r2": er2,
                    "edit_rel": erel,
                    "edit_norm": enorm,
                    "mean_in": m_in,
                    "std_in": s_in,
                    "mean_out": m_out,
                    "std_out": s_out,
                }
    edit_str = (
        f" | EDIT cos={best['edit_cos']:.4f} r2={best['edit_r2']:.4f} norm={best['edit_norm']:.3f}"
        if has_edits
        else ""
    )
    print(
        f"[Two-Block Ridge] best lam_main={best['lam_main']:.0f} lam_emb={best['lam_emb']:.0f} "
        f"({time.perf_counter()-t0:.1f}s) | ALL cos={best['cos']:.4f} r2={best['r2']:.4f} rel={best['rel']:.4f} | "
        f"FOCUS cos={best['typo_cos']:.4f} r2={best['typo_r2']:.4f} norm={best['typo_norm']:.3f}{edit_str}",
        flush=True,
    )
    del xtx, xty
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best


def fit_ridge(
    X_train,
    Y_train,
    X_test,
    Y_test,
    lambdas=(100.0, 500.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0, 300000.0),
    device="cuda",
):
    """Closed-form standardized single-block Ridge regression on GPU via fast FP32 Cholesky."""
    xtx, xty, mean_in, std_in, mean_out, std_out = compute_gram(X_train, Y_train, device=device)
    m_in, s_in = mean_in.to(device), std_in.to(device)
    m_out, s_out = mean_out.to(device), std_out.to(device)
    X_te_n = ((X_test.float().to(device) - m_in) / s_in).float()
    Y_te = Y_test.float().to(device)

    best = None
    for lam in lambdas:
        W = solve_block_ridge(xtx, xty, xtx.shape[0], lam, lam, device=device)
        pred = (X_te_n @ W) * s_out + m_out
        cos, r2 = evaluate_predictions(pred, Y_te)
        if best is None or cos > best["cos"]:
            best = {
                "W": W.cpu(),
                "lambda": float(lam),
                "cos": cos,
                "r2": r2,
                "mean_in": mean_in,
                "std_in": std_in,
                "mean_out": mean_out,
                "std_out": std_out,
            }
    del xtx, xty
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best


def collect_sample_images(n_images, search_dir, target_size=384):
    """Load up to `n_images` RGB images from `search_dir` as [1, H, W, 3] float32 tensors in [0, 1]."""
    if not search_dir or not os.path.isdir(search_dir):
        return []
    exts = (".png", ".jpg", ".jpeg", ".webp")
    paths = []
    for root, _, files in os.walk(search_dir):
        for fn in sorted(files):
            if fn.lower().endswith(exts):
                paths.append(os.path.join(root, fn))
    out = []
    for p in paths[:n_images]:
        try:
            pil = Image.open(p).convert("RGB")
            w, h = pil.size
            if max(w, h) != target_size:
                scale = float(target_size) / float(max(w, h))
                nw = max(256, int(round(w * scale / 32.0)) * 32)
                nh = max(256, int(round(h * scale / 32.0)) * 32)
                pil = pil.resize((nw, nh), Image.Resampling.LANCZOS)
            arr = np.asarray(pil, dtype=np.float32) / 255.0
            out.append((os.path.basename(p), torch.from_numpy(arr).unsqueeze(0).contiguous()))
        except Exception:
            continue
    return out


def _resolve_diffusion_model_path(dit_model):
    """Resolve an explicit safetensors path or ComfyUI models/diffusion_models filename."""
    if not dit_model:
        return None
    if os.path.isfile(dit_model):
        return dit_model
    import folder_paths

    return folder_paths.get_full_path_or_raise("diffusion_models", dit_model)


def _rms_norm(x, weight, eps=1e-6):
    x = x.float()
    return x * x.pow(2).mean(dim=-1, keepdim=True).add(eps).rsqrt() * weight


def _empirical_rmsnorm_linear_jtj(y_sample, w_norm, w_lin, eps=1e-6):
    """Exact empirical E[J^T J] for y -> F.linear(rms_norm(y, w_norm, eps), w_lin)."""
    D = w_norm.shape[0]
    dev = w_norm.device
    G_lin = (w_lin.T @ w_lin).float()  # [D, D]
    jtj = torch.zeros(D, D, dtype=torch.float64, device=dev)
    n = y_sample.shape[0]
    for b in range(n):
        yv = y_sample[b].float().to(dev)
        ms = yv.pow(2).mean().add(eps)
        rms = ms.rsqrt()
        s = rms * w_norm
        Ms = G_lin * s.unsqueeze(1) * s.unsqueeze(0)
        denom = float(D) * float(ms.item())
        Msy = Ms @ yv
        yMsy = torch.dot(yv, Msy)
        M_tok = (
            Ms
            - (torch.outer(yv, Msy) + torch.outer(Msy, yv)) / denom
            + (yMsy / (denom * denom)) * torch.outer(yv, yv)
        )
        jtj.add_(M_tok.double())
    return (jtj / float(max(1, n))).float()


class LinearDitReader:
    """Frozen linear conditioning entry reader (e.g. MiniMax H3 `condition_proj`)."""

    def __init__(self, weight, bias=None):
        self.weight = weight.float().detach()
        self.bias = bias.float().detach() if bias is not None else None

    def __call__(self, x):
        return F.linear(x.float(), self.weight, self.bias)

    def sensitivity_gram(self, y_sample=None):
        return (self.weight.T @ self.weight).float()


class RMSNormLinearDitReader:
    """Frozen RMSNorm + Linear conditioning reader (e.g. Ming Image `cap_embedder` / `context_refiner.0`)."""

    def __init__(self, norm_weight, linear_weight, linear_bias=None, eps=1e-5):
        self.norm_weight = norm_weight.float().detach()
        self.linear_weight = linear_weight.float().detach()
        self.linear_bias = linear_bias.float().detach() if linear_bias is not None else None
        self.eps = float(eps)

    def __call__(self, x):
        xn = _rms_norm(x, self.norm_weight, eps=self.eps)
        return F.linear(xn, self.linear_weight, self.linear_bias)

    def sensitivity_gram(self, y_sample=None):
        if y_sample is not None and y_sample.shape[0] > 0:
            return _empirical_rmsnorm_linear_jtj(y_sample, self.norm_weight, self.linear_weight, eps=self.eps)
        ws = self.linear_weight * self.norm_weight.unsqueeze(0)
        return (ws.T @ ws).float()


class QwenImage21DitReader:
    """Frozen exact Qwen-Image 2.1 `TextProjection` (`ZeroCenteredRMSNorm -> in -> gelu_tanh -> out`)."""

    def __init__(self, text_norm_weight, in_weight, out_weight, eps=1e-6):
        self.w_norm = (text_norm_weight.float() + 1.0).detach()
        self.w_in = in_weight.float().detach()
        self.w_out = out_weight.float().detach()
        self.eps = float(eps)

    def __call__(self, x):
        xn = _rms_norm(x, self.w_norm, eps=self.eps)
        h = F.gelu(F.linear(xn, self.w_in), approximate="tanh")
        return F.linear(h, self.w_out)

    def sensitivity_gram(self, y_sample=None):
        D = self.w_norm.shape[0]
        dev = self.w_norm.device
        G_out = (self.w_out.T @ self.w_out).float()
        if y_sample is None or y_sample.shape[0] == 0:
            ws = self.w_in * self.w_norm.unsqueeze(0)
            return (ws.T @ G_out @ ws).float()
        jtj = torch.zeros(D, D, dtype=torch.float64, device=dev)
        n = y_sample.shape[0]
        k = math.sqrt(2.0 / math.pi)
        c = 0.044715
        for b in range(n):
            yv = y_sample[b].float().to(dev)
            ms = yv.pow(2).mean().add(self.eps)
            rms = ms.rsqrt()
            z = yv * rms * self.w_norm
            u = F.linear(z, self.w_in)
            th = torch.tanh(k * (u + c * u.pow(3)))
            gp = 0.5 * (1.0 + th) + 0.5 * u * (1.0 - th.pow(2)) * k * (1.0 + 3.0 * c * u.pow(2))
            Mg = G_out * gp.unsqueeze(1) * gp.unsqueeze(0)
            Mz = self.w_in.T @ Mg @ self.w_in
            s = rms * self.w_norm
            Ms = Mz * s.unsqueeze(1) * s.unsqueeze(0)
            denom = float(D) * float(ms.item())
            Msy = Ms @ yv
            yMsy = torch.dot(yv, Msy)
            M_tok = (
                Ms
                - (torch.outer(yv, Msy) + torch.outer(Msy, yv)) / denom
                + (yMsy / (denom * denom)) * torch.outer(yv, yv)
            )
            jtj.add_(M_tok.double())
        return (jtj / float(max(1, n))).float()


class _MingRefinerBlock(nn.Module):
    """Frozen exact replica of one Ming Image / Lumina2 `context_refiner` JointTransformerBlock (modulation=False)."""

    def __init__(self, weights, n_heads=30, head_dim=128, axes_dim_t=32, norm_eps=1e-5, dtype=torch.bfloat16):
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.axes_dim_t = int(axes_dim_t)
        self.norm_eps = float(norm_eps)
        self.compute_dtype = dtype
        for name, tensor in weights.items():
            if tensor is None:
                self.register_buffer(name, None)
            elif "norm" in name:
                self.register_buffer(name, tensor.float().detach())
            else:
                self.register_buffer(name, tensor.to(dtype=dtype).detach())

    def _apply_partial_rope_1d(self, x, cos, sin):
        ad = self.axes_dim_t
        if ad <= 0 or ad > x.shape[-1]:
            return x
        x_rot = x[..., :ad].float().view(*x.shape[:-1], ad // 2, 2)
        x0, x1 = x_rot[..., 0], x_rot[..., 1]
        out_rot = torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).flatten(-2)
        if ad == x.shape[-1]:
            return out_rot.to(x.dtype)
        return torch.cat([out_rot.to(x.dtype), x[..., ad:]], dim=-1)

    def forward(self, x, cos, sin, valid_mask=None, attn_mask=None):
        B, L, D = x.shape
        dt = self.compute_dtype
        h = _rms_norm(x, self.attention_norm1, eps=self.norm_eps).to(dt)
        q = F.linear(h, self.to_q).view(B, L, self.n_heads, self.head_dim)
        k = F.linear(h, self.to_k).view(B, L, self.n_heads, self.head_dim)
        v = F.linear(h, self.to_v).view(B, L, self.n_heads, self.head_dim)
        if self.norm_q is not None:
            q = _rms_norm(q, self.norm_q, eps=1e-6).to(dt)
        if self.norm_k is not None:
            k = _rms_norm(k, self.norm_k, eps=1e-6).to(dt)
        q = self._apply_partial_rope_1d(q.transpose(1, 2), cos, sin)
        k = self._apply_partial_rope_1d(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        a = a.transpose(1, 2).contiguous().view(B, L, D)
        a = F.linear(a, self.to_out, self.to_out_bias)
        x = x + _rms_norm(a, self.attention_norm2, eps=self.norm_eps)
        if valid_mask is not None:
            x = x * valid_mask
        h = _rms_norm(x, self.ffn_norm1, eps=self.norm_eps).to(dt)
        f = F.linear(F.silu(F.linear(h, self.w1)) * F.linear(h, self.w3), self.w2)
        x = x + _rms_norm(f, self.ffn_norm2, eps=self.norm_eps)
        if valid_mask is not None:
            x = x * valid_mask
        return x


class MingContextRefinerReader(nn.Module):
    """Frozen differentiable replica of Ming Image 0.2 Design's ENTIRE conditioning frontend:
    `cap_embedder` (RMSNorm(2560) -> Linear(2560, 3840)) + full 2-layer `context_refiner`
    (bidirectional QK-norm RoPE attention + SwiGLU FFN with exact axes_dims=[32,48,48], theta=256).

    Matches `comfy.ldm.lumina.model.NextDiT.embed_cap` + `context_refiner` without any ComfyUI import,
    so full multi-layer J-Space backpropagation runs identically locally and on Colab G4.
    """

    def __init__(
        self,
        cap_norm_w,
        cap_lin_w,
        cap_lin_b,
        block_weights,
        n_heads=30,
        head_dim=128,
        axes_dim_t=32,
        rope_theta=256.0,
        norm_eps=1e-5,
        dtype=torch.bfloat16,
        use_checkpoint=True,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.axes_dim_t = int(axes_dim_t)
        self.rope_theta = float(rope_theta)
        self.norm_eps = float(norm_eps)
        self.use_checkpoint = bool(use_checkpoint)
        self._rope_cache = {}

        # Keep cap_embedder in FP32 so high-dynamic-range cap_feats (absmax ~996) suffer zero BF16 rounding
        self.register_buffer("cap_norm_w", cap_norm_w.float().detach())
        self.register_buffer("cap_lin_w", cap_lin_w.float().detach())
        self.register_buffer("cap_lin_b", cap_lin_b.float().detach() if cap_lin_b is not None else None)
        self.blocks = nn.ModuleList(
            [
                _MingRefinerBlock(
                    bw,
                    n_heads=n_heads,
                    head_dim=head_dim,
                    axes_dim_t=axes_dim_t,
                    norm_eps=norm_eps,
                    dtype=dtype,
                )
                for bw in block_weights
            ]
        )
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def _rope_cos_sin(self, seq_len, device):
        key = (int(seq_len), device)
        cached = self._rope_cache.get(key)
        if cached is not None:
            return cached
        ad = self.axes_dim_t
        scale = torch.linspace(0.0, float(ad - 2) / float(ad), steps=ad // 2, dtype=torch.float64, device=device)
        omega = 1.0 / (self.rope_theta ** scale)
        pos = torch.arange(1, int(seq_len) + 1, dtype=torch.float64, device=device)
        angles = pos[:, None] * omega[None, :]
        cos = angles.cos().float().unsqueeze(0).unsqueeze(0)  # [1, 1, L, ad//2]
        sin = angles.sin().float().unsqueeze(0).unsqueeze(0)
        self._rope_cache[key] = (cos, sin)
        return cos, sin

    def embed_cap(self, cap_feats):
        return F.linear(_rms_norm(cap_feats.float(), self.cap_norm_w, eps=self.norm_eps), self.cap_lin_w, self.cap_lin_b)

    def forward_joint(self, cap_feats, direct_context, valid_mask=None):
        """Run exact `cap_embedder + 2L context_refiner` on `[cap_feats || direct_context]`.

        Args:
            cap_feats: `[B, L_cap, 2560]`
            direct_context: `[B, L_dir, 3840]` (including prepended `prefix_out`)
            valid_mask: optional `[B, L_cap + L_dir]` bool mask (`True` = valid, `False` = right padding)
        Returns:
            refined FP32 tensor `[B, L_cap + L_dir, 3840]` entering `NextDiT.layers[0]`.
        """
        c_cap = self.embed_cap(cap_feats)
        x = torch.cat([c_cap, direct_context.float()], dim=1)
        L = x.shape[1]
        cos, sin = self._rope_cos_sin(L, x.device)
        use_mask = valid_mask is not None and not bool(valid_mask.all().item())
        v_mask = valid_mask.unsqueeze(-1).float() if use_mask else None
        a_mask = valid_mask[:, None, None, :] if use_mask else None
        if v_mask is not None:
            x = x * v_mask
        for blk in self.blocks:
            if self.use_checkpoint and torch.is_grad_enabled() and x.requires_grad:
                x = _grad_ckpt(blk, x, cos, sin, v_mask, a_mask, use_reentrant=False)
            else:
                x = blk(x, cos, sin, valid_mask=v_mask, attn_mask=a_mask)
        return x

    def direct_layer0_reader(self):
        """Return lightweight tokenwise `RMSNormLinearDitReader` for layer-0 QKV sensitivity Gram / SVD."""
        b0 = self.blocks[0]
        qkv_w = torch.cat([b0.to_q.float(), b0.to_k.float(), b0.to_v.float()], dim=0)
        return RMSNormLinearDitReader(b0.attention_norm1.float(), qkv_w, None, eps=self.norm_eps)

    def direct_full_sensitivity_gram(self, y_sample=None, ffn_weight=0.5, id_weight=0.5):
        """Trace-balanced sensitivity Gram combining layer-0 QKV, layer-0 SwiGLU FFN (w1/w3), and
        residual skip `I` so low-rank SVD preserves BOTH attention and residual/FFN pathways."""
        b0 = self.blocks[0]
        g_attn = self.direct_layer0_reader().sensitivity_gram(y_sample)
        dim = g_attn.shape[0]
        tr_attn = g_attn.diagonal().sum().clamp(min=1e-12)
        g = g_attn / tr_attn

        if float(ffn_weight) > 0.0:
            ffn_w = torch.cat([b0.w1.float(), b0.w3.float()], dim=0)
            ffn_reader = RMSNormLinearDitReader(b0.ffn_norm1.float(), ffn_w, None, eps=self.norm_eps)
            g_ffn = ffn_reader.sensitivity_gram(y_sample)
            tr_ffn = g_ffn.diagonal().sum().clamp(min=1e-12)
            g = g + float(ffn_weight) * (g_ffn / tr_ffn)

        if float(id_weight) > 0.0:
            g = g + (float(id_weight) / float(dim)) * torch.eye(dim, device=g.device, dtype=g.dtype)

        return (g * tr_attn).float()

    def cap_reader(self):
        """Return lightweight tokenwise `RMSNormLinearDitReader` for `cap_embedder`."""
        return RMSNormLinearDitReader(self.cap_norm_w, self.cap_lin_w, self.cap_lin_b, eps=self.norm_eps)


def _scale_invariant_token_loss(pred, target):
    """Per-token scale-invariant Huber + Cosine + Rel-L2 loss returning `[...]` (last dim reduced)."""
    p = pred.float()
    t = target.float()
    rms = t.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
    l_h = F.smooth_l1_loss(p / rms, t / rms, reduction="none", beta=1.0).mean(dim=-1)
    l_c = 1.0 - F.cosine_similarity(p, t, dim=-1)
    l_r = (p - t).norm(dim=-1) / t.norm(dim=-1).clamp(min=1e-6)
    return l_h + 1.0 * l_c + 0.35 * l_r


def ming_refiner_direct_loss(
    refiner,
    pred_direct_var,
    gt_direct_var,
    gt_cap,
    prefix_out,
    valid_mask,
    typo_mask,
    typo_weight=3.0,
    cap_cross_weight=0.15,
    ref_gt=None,
    token_weights=None,
    ref_dir_mean=None,
    ref_cap_mean=None,
    ref_pref_mean=None,
):
    """Differentiable full 2-layer `context_refiner` J-Space loss for Stream 1 (`direct_context`).

    Supervises both the refined `direct_var` positions (typo / split-typo / suffix upweighted) and
    cross-talk fidelity on the refined `cap + prefix` positions. When `ref_dir_mean` / `ref_cap_mean`
    are provided, centers outputs before scale-invariant loss so the ~95% constant DC offset of
    `context_refiner` does not attenuate gradients on prompt-varying conditioning directions.
    """
    B, L_var, _ = pred_direct_var.shape
    L_cap = gt_cap.shape[1]
    pref = prefix_out.float().unsqueeze(0).expand(B, -1, -1) if prefix_out.dim() == 2 else prefix_out.float().expand(B, -1, -1)
    L_pref = pref.shape[1]
    dir_start = L_cap + L_pref
    head_valid = torch.ones((B, dir_start), dtype=torch.bool, device=valid_mask.device)
    full_vm = torch.cat([head_valid, valid_mask], dim=1)

    if ref_gt is None:
        with torch.no_grad():
            ref_gt = refiner.forward_joint(gt_cap.float(), torch.cat([pref, gt_direct_var.float()], dim=1), valid_mask=full_vm)
    ref_pred = refiner.forward_joint(gt_cap.float(), torch.cat([pref, pred_direct_var.float()], dim=1), valid_mask=full_vm)

    # Direct variable tokens (weighted by typography / split-typography / suffix mask)
    dp_var = ref_pred[:, dir_start:][valid_mask]
    dt_var = ref_gt[:, dir_start:][valid_mask]
    if ref_dir_mean is not None:
        dm = ref_dir_mean.to(device=dp_var.device, dtype=torch.float32)
        dp_var = dp_var - dm
        dt_var = dt_var - dm
    if token_weights is not None:
        w = token_weights.float()
    else:
        w = torch.where(typo_mask[valid_mask], float(typo_weight), 1.0)
    w = w / w.mean().clamp(min=1e-6)
    loss_var = (w * _scale_invariant_token_loss(dp_var, dt_var)).mean()

    if float(cap_cross_weight) > 0.0:
        if ref_cap_mean is not None or ref_pref_mean is not None:
            rp_cap, rt_cap = ref_pred[:, :L_cap], ref_gt[:, :L_cap]
            if ref_cap_mean is not None:
                cm = ref_cap_mean.to(device=rp_cap.device, dtype=torch.float32)
                rp_cap = rp_cap - cm
                rt_cap = rt_cap - cm
            rp_pref, rt_pref = ref_pred[:, L_cap:dir_start], ref_gt[:, L_cap:dir_start]
            if ref_pref_mean is not None:
                pm = ref_pref_mean.to(device=rp_pref.device, dtype=torch.float32)
                rp_pref = rp_pref - pm
                rt_pref = rt_pref - pm
            loss_head = (
                0.75 * _scale_invariant_token_loss(rp_cap, rt_cap).mean()
                + 0.25 * _scale_invariant_token_loss(rp_pref, rt_pref).mean()
            )
        else:
            loss_head = _scale_invariant_token_loss(ref_pred[:, :dir_start], ref_gt[:, :dir_start]).mean()
        return loss_var + float(cap_cross_weight) * loss_head
    return loss_var


def ming_refiner_cap_loss(
    refiner,
    pred_cap,
    gt_cap,
    direct_context,
    valid_mask=None,
    ref_cap_mean=None,
    direct_cross_weight=0.25,
    ref_gt=None,
):
    """Differentiable full 2-layer `context_refiner` J-Space loss for Stream 2 (`cap_feats`).

    Centers the refined `cap` tokens by `ref_cap_mean` so gradients focus 100% on prompt-dependent
    conditioning signal, plus supervises cross-talk modulation onto `direct_context`.
    """
    B, L_cap, _ = pred_cap.shape
    if valid_mask is not None:
        cap_valid = torch.ones((B, L_cap), dtype=torch.bool, device=valid_mask.device)
        full_vm = torch.cat([cap_valid, valid_mask], dim=1)
    else:
        full_vm = None

    if ref_gt is None:
        with torch.no_grad():
            ref_gt = refiner.forward_joint(gt_cap.float(), direct_context.float(), valid_mask=full_vm)
    ref_pred = refiner.forward_joint(pred_cap.float(), direct_context.float(), valid_mask=full_vm)

    rp_cap = ref_pred[:, :L_cap]
    rt_cap = ref_gt[:, :L_cap]
    if ref_cap_mean is not None:
        rp_cap = rp_cap - ref_cap_mean
        rt_cap = rt_cap - ref_cap_mean
    loss_cap = _scale_invariant_token_loss(rp_cap, rt_cap).mean()

    if float(direct_cross_weight) > 0.0:
        if valid_mask is not None:
            rp_dir = ref_pred[:, L_cap:][valid_mask]
            rt_dir = ref_gt[:, L_cap:][valid_mask]
        else:
            rp_dir = ref_pred[:, L_cap:]
            rt_dir = ref_gt[:, L_cap:]
        loss_dir = _scale_invariant_token_loss(rp_dir, rt_dir).mean()
        return loss_cap + float(direct_cross_weight) * loss_dir
    return loss_cap


def load_dit_reader(dit_model, profile, device="cuda", dtype=torch.bfloat16):
    """Load frozen DiT conditioning entry reader from a diffusion checkpoint for J-Space loss/SVD.

    Supported profiles:
      - `minimax_h3`: `condition_proj` (`Linear(5120, 5376)`)
      - `qwen_image_21`: `txt_in` (`ZeroCenteredRMSNorm -> in_layer -> gelu_tanh -> out_layer`)
      - `ming_direct`: `context_refiner.0` (`RMSNorm(3840) -> QKV`)
      - `ming_cap`: `cap_embedder` (`RMSNorm(2560) -> Linear(2560, 3840)`)
      - `ming_refiner`: full `cap_embedder` + all `context_refiner.{0..N-1}` JointTransformerBlocks
    """
    from safetensors import safe_open

    path = _resolve_diffusion_model_path(dit_model)
    if path is None:
        return None
    with safe_open(path, framework="pt") as f:
        keys = set(f.keys())
        if profile == "minimax_h3":
            w = f.get_tensor("condition_proj.weight").float().to(device)
            b = f.get_tensor("condition_proj.bias").float().to(device) if "condition_proj.bias" in keys else None
            return LinearDitReader(w, b)
        if profile == "qwen_image_21":
            wn = f.get_tensor("txt_in.text_norm.weight").float().to(device)
            wi = f.get_tensor("txt_in.in_layer.weight").float().to(device)
            wo = f.get_tensor("txt_in.out_layer.weight").float().to(device)
            return QwenImage21DitReader(wn, wi, wo)
        if profile == "ming_direct":
            wn = f.get_tensor("context_refiner.0.attention_norm1.weight").float().to(device)
            wq = f.get_tensor("context_refiner.0.attention.to_q.weight").float().to(device)
            wk = f.get_tensor("context_refiner.0.attention.to_k.weight").float().to(device)
            wv = f.get_tensor("context_refiner.0.attention.to_v.weight").float().to(device)
            return RMSNormLinearDitReader(wn, torch.cat([wq, wk, wv], dim=0), None, eps=1e-5)
        if profile == "ming_cap":
            wn = f.get_tensor("cap_embedder.0.weight").float().to(device)
            wl = f.get_tensor("cap_embedder.1.weight").float().to(device)
            bl = f.get_tensor("cap_embedder.1.bias").float().to(device) if "cap_embedder.1.bias" in keys else None
            return RMSNormLinearDitReader(wn, wl, bl, eps=1e-5)
        if profile == "ming_refiner":
            cap_nw = f.get_tensor("cap_embedder.0.weight")
            cap_lw = f.get_tensor("cap_embedder.1.weight")
            cap_lb = f.get_tensor("cap_embedder.1.bias") if "cap_embedder.1.bias" in keys else None
            n_blocks = 0
            while f"context_refiner.{n_blocks}.attention_norm1.weight" in keys:
                n_blocks += 1
            if n_blocks == 0:
                raise KeyError("No context_refiner blocks found in %s" % path)
            blocks = []
            for i in range(n_blocks):
                p = f"context_refiner.{i}"
                blocks.append({
                    "attention_norm1": f.get_tensor(f"{p}.attention_norm1.weight"),
                    "attention_norm2": f.get_tensor(f"{p}.attention_norm2.weight"),
                    "to_q": f.get_tensor(f"{p}.attention.to_q.weight"),
                    "to_k": f.get_tensor(f"{p}.attention.to_k.weight"),
                    "to_v": f.get_tensor(f"{p}.attention.to_v.weight"),
                    "norm_q": f.get_tensor(f"{p}.attention.norm_q.weight") if f"{p}.attention.norm_q.weight" in keys else None,
                    "norm_k": f.get_tensor(f"{p}.attention.norm_k.weight") if f"{p}.attention.norm_k.weight" in keys else None,
                    "to_out": f.get_tensor(f"{p}.attention.to_out.0.weight"),
                    "to_out_bias": f.get_tensor(f"{p}.attention.to_out.0.bias") if f"{p}.attention.to_out.0.bias" in keys else None,
                    "ffn_norm1": f.get_tensor(f"{p}.ffn_norm1.weight"),
                    "ffn_norm2": f.get_tensor(f"{p}.ffn_norm2.weight"),
                    "w1": f.get_tensor(f"{p}.feed_forward.w1.weight"),
                    "w2": f.get_tensor(f"{p}.feed_forward.w2.weight"),
                    "w3": f.get_tensor(f"{p}.feed_forward.w3.weight"),
                })
            dim = int(cap_lw.shape[0])
            head_dim = int(blocks[0]["norm_q"].shape[0]) if blocks[0]["norm_q"] is not None else 128
            n_heads = dim // head_dim
            use_dt = dtype if (str(device).startswith("cuda") and torch.cuda.is_available()) else torch.float32
            refiner = MingContextRefinerReader(
                cap_nw,
                cap_lw,
                cap_lb,
                blocks,
                n_heads=n_heads,
                head_dim=head_dim,
                axes_dim_t=32,
                rope_theta=256.0,
                norm_eps=1e-5,
                dtype=use_dt,
            )
            return refiner.to(device)
    raise ValueError("Unsupported DiT reader profile: %r" % (profile,))


def dit_reader_token_loss(pred, target, dit_reader):
    """Scale-invariant per-token differentiable J-Space loss [N] in the DiT conditioning reader's space."""
    d_pred = dit_reader(pred.float())
    with torch.no_grad():
        d_true = dit_reader(target.float())
        rms = d_true.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
    tok_huber = F.smooth_l1_loss(d_pred / rms, d_true / rms, reduction="none", beta=1.0).mean(dim=-1)
    tok_cos = 1.0 - F.cosine_similarity(d_pred, d_true, dim=-1)
    tok_rel = (d_pred - d_true).norm(dim=-1) / d_true.norm(dim=-1).clamp(min=1e-6)
    return tok_huber + 1.0 * tok_cos + 0.35 * tok_rel


def eval_dit_reader(y_pred, y_true, dit_reader, mask=None):
    """Evaluate (cos, r2, rel_l2, norm_ratio) after passing predictions through `dit_reader`."""
    if mask is not None:
        if not mask.any():
            return 0.0, 0.0, 0.0, 1.0
        y_pred = y_pred[mask]
        y_true = y_true[mask]
    with torch.no_grad():
        dp = dit_reader(y_pred.float())
        dt = dit_reader(y_true.float())
    return eval_masked(dp, dt)


def factorize_low_rank_w(W, rank, std_out=None, dit_gram=None, reg_frac=1e-6, device="cuda"):
    """DiT-sensitivity-weighted balanced low-rank factorization W ~ W_u @ W_v.

    Minimizes ||(W - W_u W_v) M^{1/2}||_F^2 where M = diag(std_out) @ dit_gram @ diag(std_out)
    (or diag(std_out^2) if dit_gram is None, or I if both are None).
    Applies exact rank-wise norm balancing (||W_u[:, k]|| == ||W_v[k, :]||) so anisotropic
    weighting matrices (cond ~1e5) never distort FP16 dynamic range across W_u and W_v.
    Returns (W_u [d_in, r], W_v [r, d_out], weighted_energy_retained).
    """
    W_g = W.float().to(device)
    d_in, d_out = W_g.shape
    r = int(rank)
    if r <= 0 or r >= min(d_in, d_out):
        raise ValueError("rank must be in 1..%d, got %d" % (min(d_in, d_out) - 1, r))

    if dit_gram is not None:
        G = dit_gram.float().to(device)
        if std_out is not None:
            so = std_out.float().to(device)
            M = G * so.unsqueeze(1) * so.unsqueeze(0)
        else:
            M = G
        M = 0.5 * (M + M.T)
        ev, V = torch.linalg.eigh(M)
        ev_floor = max(1e-12, float(ev.max().item()) * float(reg_frac))
        ev = ev.clamp(min=ev_floor)
        M_half = (V * ev.sqrt().unsqueeze(0)) @ V.T
        M_inv_half = (V * ev.rsqrt().unsqueeze(0)) @ V.T
        U, S, Vt = torch.linalg.svd(W_g @ M_half, full_matrices=False)
        energy = float((S[:r].pow(2).sum() / S.pow(2).sum().clamp(min=1e-12)).item())
        s_sqrt = S[:r].sqrt()
        W_u = U[:, :r] * s_sqrt.unsqueeze(0)
        W_v = (s_sqrt.unsqueeze(1) * Vt[:r, :]) @ M_inv_half
    elif std_out is not None:
        so = std_out.float().to(device).clamp(min=1e-6)
        U, S, Vt = torch.linalg.svd(W_g * so.unsqueeze(0), full_matrices=False)
        energy = float((S[:r].pow(2).sum() / S.pow(2).sum().clamp(min=1e-12)).item())
        s_sqrt = S[:r].sqrt()
        W_u = U[:, :r] * s_sqrt.unsqueeze(0)
        W_v = (s_sqrt.unsqueeze(1) * Vt[:r, :]) / so.unsqueeze(0)
    else:
        U, S, Vt = torch.linalg.svd(W_g, full_matrices=False)
        energy = float((S[:r].pow(2).sum() / S.pow(2).sum().clamp(min=1e-12)).item())
        s_sqrt = S[:r].sqrt()
        W_u = U[:, :r] * s_sqrt.unsqueeze(0)
        W_v = s_sqrt.unsqueeze(1) * Vt[:r, :]

    # Exact rank-wise norm balancing: (W_u * bal) @ (W_v / bal) == W_u @ W_v, preserving FP16 precision
    u_norm = W_u.norm(dim=0).clamp(min=1e-12)
    v_norm = W_v.norm(dim=1).clamp(min=1e-12)
    bal = (v_norm / u_norm).sqrt()
    W_u = W_u * bal.unsqueeze(0)
    W_v = W_v / bal.unsqueeze(1)

    return W_u.cpu().contiguous(), W_v.cpu().contiguous(), energy
