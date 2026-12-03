"""Bidirectional sequence connector for mapping external LLM hidden states into
diffusion text-encoder conditioning spaces.

Applied as a zero-initialized residual on top of closed-form multi-layer Ridge in
standardized space:
    xn = (h - mean_in) / std_in
    yn = xn @ W + seq_connector(s_in, valid_mask, split_pos, split_len)
    cond = yn * std_out + mean_out
"""

import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_SPLIT_INDEX = 8


class _RMSNorm(nn.Module):
    """Portable RMSNorm with a single `weight` parameter (zero bias, FP32 variance)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        y = xf * xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (y * self.weight.float()).to(x.dtype)


def _make_norm(dim, norm_type="layer"):
    if norm_type == "rms":
        return _RMSNorm(dim)
    if norm_type == "layer":
        return nn.LayerNorm(dim)
    raise ValueError("Unsupported norm_type: %r" % (norm_type,))


def _sinusoidal_pos_emb(seq_len, d_model, device, dtype, base=10000.0):
    """Standard 1D sinusoidal positional encoding [1, seq_len, d_model]."""
    half = d_model // 2
    pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * (-math.log(base) / max(1, half)))
    angles = pos * div.unsqueeze(0)
    pe = torch.cat([angles.sin(), angles.cos()], dim=-1)
    if pe.shape[-1] < d_model:
        pe = F.pad(pe, (0, d_model - pe.shape[-1]))
    return pe.unsqueeze(0).to(dtype)


def _rope_cos_sin(seq_len, head_dim, device, dtype, theta=10000.0):
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().unsqueeze(0).unsqueeze(0).to(dtype)
    sin = freqs.sin().unsqueeze(0).unsqueeze(0).to(dtype)
    return cos, sin


def _apply_rope(x, cos, sin):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class SeqConnectorBlock(nn.Module):
    """Pre-norm block combining local Conv1D, bidirectional RoPE self-attention, and SwiGLU FFN."""

    def __init__(
        self,
        d_model,
        n_heads,
        ffn_dim,
        conv_kernel=5,
        dropout=0.1,
        qk_norm=False,
        norm_type="layer",
        layerscale_init=0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim * n_heads == d_model and self.head_dim % 2 == 0

        self.conv_norm = _make_norm(d_model, norm_type)
        self.dw_conv = nn.Conv1d(
            d_model, d_model, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=d_model
        )
        self.conv_out = nn.Linear(d_model, d_model)

        self.attn_norm = _make_norm(d_model, norm_type)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        if qk_norm:
            self.q_norm = _RMSNorm(self.head_dim)
            self.k_norm = _RMSNorm(self.head_dim)
        else:
            self.q_norm = None
            self.k_norm = None

        self.ffn_norm = _make_norm(d_model, norm_type)
        self.ffn_in = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.ffn_out = nn.Linear(ffn_dim, d_model, bias=False)

        if float(layerscale_init) > 0.0:
            ls = float(layerscale_init)
            self.ls_conv = nn.Parameter(torch.full((d_model,), ls))
            self.ls_attn = nn.Parameter(torch.full((d_model,), ls))
            self.ls_ffn = nn.Parameter(torch.full((d_model,), ls))
        else:
            self.ls_conv = None
            self.ls_attn = None
            self.ls_ffn = None

        self.drop = nn.Dropout(dropout)
        self.attn_drop_p = float(dropout)

    def forward(self, x, cos, sin, valid_mask=None, attn_mask=None):
        h = self.conv_norm(x)
        if valid_mask is not None:
            h = h * valid_mask
        c = self.dw_conv(h.transpose(1, 2)).transpose(1, 2)
        c = self.conv_out(F.silu(c))
        if self.ls_conv is not None:
            c = c * self.ls_conv.to(c.dtype)
        if valid_mask is not None:
            c = c * valid_mask
        x = x + self.drop(c)

        B, L, D = x.shape
        h = self.attn_norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop_p if self.training else 0.0,
            is_causal=False,
        )
        a = a.transpose(1, 2).contiguous().view(B, L, D)
        a = self.o_proj(a)
        if self.ls_attn is not None:
            a = a * self.ls_attn.to(a.dtype)
        if valid_mask is not None:
            a = a * valid_mask
        x = x + self.drop(a)

        h = self.ffn_norm(x)
        gate, up = self.ffn_in(h).chunk(2, dim=-1)
        f = self.ffn_out(F.silu(gate) * up)
        if self.ls_ffn is not None:
            f = f * self.ls_ffn.to(f.dtype)
        if valid_mask is not None:
            f = f * valid_mask
        x = x + self.drop(f)
        return x


class BidirectionalSeqConnector(nn.Module):
    """Zero-initialized residual sequence connector: [B, L, d_in] -> [B, L, d_out].

    When `use_split_emb=True`, adds small learned embeddings of `(split_pos, split_len)`
    (1-based sub-token index and group length for 1:N unpacked tokens, 0 for 1:1 tokens)
    right after `in_proj`. This tells the connector which sub-position of a duplicated
    source state it is refining for a causal target encoder.
    """

    def __init__(
        self,
        d_in,
        d_out,
        d_model=1024,
        n_layers=4,
        n_heads=16,
        ffn_mult=2,
        conv_kernel=5,
        dropout=0.1,
        use_split_emb=False,
        qk_norm=False,
        norm_type="layer",
        layerscale_init=0.0,
    ):
        super().__init__()
        self.config = {
            "d_in": int(d_in),
            "d_out": int(d_out),
            "d_model": int(d_model),
            "n_layers": int(n_layers),
            "n_heads": int(n_heads),
            "ffn_mult": int(ffn_mult),
            "conv_kernel": int(conv_kernel),
            "use_split_emb": bool(use_split_emb),
        }
        if qk_norm:
            self.config["qk_norm"] = True
        if norm_type != "layer":
            self.config["norm_type"] = str(norm_type)
        if float(layerscale_init) > 0.0:
            self.config["layerscale_init"] = float(layerscale_init)

        ffn_dim = int(d_model * ffn_mult)
        self.in_drop = nn.Dropout(dropout)
        self.in_proj = nn.Linear(d_in, d_model)
        self.in_norm = _make_norm(d_model, norm_type)
        if use_split_emb:
            self.sub_pos_emb = nn.Embedding(MAX_SPLIT_INDEX + 1, d_model, padding_idx=0)
            self.sub_len_emb = nn.Embedding(MAX_SPLIT_INDEX + 1, d_model, padding_idx=0)
            nn.init.zeros_(self.sub_pos_emb.weight)
            nn.init.zeros_(self.sub_len_emb.weight)
        else:
            self.sub_pos_emb = None
            self.sub_len_emb = None

        self.blocks = nn.ModuleList(
            [
                SeqConnectorBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    ffn_dim=ffn_dim,
                    conv_kernel=conv_kernel,
                    dropout=dropout,
                    qk_norm=qk_norm,
                    norm_type=norm_type,
                    layerscale_init=layerscale_init,
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = _make_norm(d_model, norm_type)
        self.out_proj = nn.Linear(d_model, d_out)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, xn, valid_mask=None, split_pos=None, split_len=None):
        B, L, _ = xn.shape
        if L == 0:
            return xn.new_empty((B, 0, self.out_proj.out_features))
        v_mask = valid_mask.unsqueeze(-1).to(xn.dtype) if valid_mask is not None else None
        a_mask = valid_mask.unsqueeze(1).unsqueeze(2) if valid_mask is not None else None

        x = self.in_norm(self.in_proj(self.in_drop(xn)))
        if self.sub_pos_emb is not None and split_pos is not None and split_len is not None:
            sp = split_pos.to(device=x.device, dtype=torch.long).clamp(0, MAX_SPLIT_INDEX)
            sl = split_len.to(device=x.device, dtype=torch.long).clamp(0, MAX_SPLIT_INDEX)
            x = x + self.sub_pos_emb(sp).to(x.dtype) + self.sub_len_emb(sl).to(x.dtype)
        if v_mask is not None:
            x = x * v_mask

        head_dim = self.blocks[0].head_dim
        cos, sin = _rope_cos_sin(L, head_dim, x.device, x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin, valid_mask=v_mask, attn_mask=a_mask)

        out = self.out_proj(self.out_norm(x))
        if v_mask is not None:
            out = out * v_mask
        return out


def build_from_projection(proj, device, prefix="seq."):
    """Instantiate and load a BidirectionalSeqConnector from a projection dict, or return None."""
    seq_keys = [k for k in proj if k.startswith(prefix)]
    if not seq_keys:
        return None
    cfg_key = "seq_config" if prefix == "seq." else "seq_vis_config"
    raw_cfg = proj.get(cfg_key)
    if isinstance(raw_cfg, str):
        cfg = json.loads(raw_cfg)
    elif isinstance(raw_cfg, dict):
        cfg = raw_cfg
    else:
        raise ValueError("Adapter has %s weights but is missing '%s' metadata" % (prefix, cfg_key))

    sample_w = proj[seq_keys[0]]
    dtype = sample_w.dtype if device.type == "cuda" else torch.float32
    net = BidirectionalSeqConnector(
        d_in=cfg["d_in"],
        d_out=cfg["d_out"],
        d_model=cfg.get("d_model", 1536),
        n_layers=cfg.get("n_layers", 3),
        n_heads=cfg.get("n_heads", 12),
        ffn_mult=cfg.get("ffn_mult", 2),
        conv_kernel=cfg.get("conv_kernel", 5),
        dropout=0.0,
        use_split_emb=bool(cfg.get("use_split_emb", False)),
        qk_norm=bool(cfg.get("qk_norm", False)),
        norm_type=str(cfg.get("norm_type", "layer")),
        layerscale_init=float(cfg.get("layerscale_init", 0.0)),
    )
    state = {k[len(prefix):]: proj[k] for k in seq_keys}
    net.load_state_dict(state, strict=True)
    net = net.to(device=device, dtype=dtype)
    net.train(False)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def state_dict_prefixed(net, prefix="seq.", dtype=torch.bfloat16):
    """Export state_dict tensors with prefix for safetensors persistence."""
    return {
        prefix + k: v.detach().cpu().to(dtype=dtype).contiguous()
        for k, v in net.state_dict().items()
    }


class QueryResamplerBlock(nn.Module):
    """Pre-norm Perceiver block: Cross-Attention (queries -> tokens), RoPE Self-Attention, and SwiGLU FFN."""

    def __init__(
        self,
        d_model,
        n_heads,
        ffn_dim,
        dropout=0.1,
        cross_rope=False,
        qk_norm=False,
        norm_type="layer",
        layerscale_init=0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.cross_rope = bool(cross_rope)
        assert self.head_dim * n_heads == d_model and self.head_dim % 2 == 0

        self.x_q_norm = _make_norm(d_model, norm_type)
        self.x_kv_norm = _make_norm(d_model, norm_type)
        self.x_q = nn.Linear(d_model, d_model, bias=False)
        self.x_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.x_o = nn.Linear(d_model, d_model, bias=False)

        self.s_norm = _make_norm(d_model, norm_type)
        self.s_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.s_o = nn.Linear(d_model, d_model, bias=False)

        if qk_norm:
            self.x_qh_norm = _RMSNorm(self.head_dim)
            self.x_kh_norm = _RMSNorm(self.head_dim)
            self.s_qh_norm = _RMSNorm(self.head_dim)
            self.s_kh_norm = _RMSNorm(self.head_dim)
        else:
            self.x_qh_norm = None
            self.x_kh_norm = None
            self.s_qh_norm = None
            self.s_kh_norm = None

        self.ffn_norm = _make_norm(d_model, norm_type)
        self.ffn_in = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.ffn_out = nn.Linear(ffn_dim, d_model, bias=False)

        if float(layerscale_init) > 0.0:
            ls = float(layerscale_init)
            self.ls_x = nn.Parameter(torch.full((d_model,), ls))
            self.ls_s = nn.Parameter(torch.full((d_model,), ls))
            self.ls_ffn = nn.Parameter(torch.full((d_model,), ls))
        else:
            self.ls_x = None
            self.ls_s = None
            self.ls_ffn = None

        self.drop = nn.Dropout(dropout)
        self.attn_drop_p = float(dropout)

    def forward(self, q_lat, ctx, q_cos, q_sin, kv_cos, kv_sin, ctx_mask=None):
        B, Q, D = q_lat.shape
        L = ctx.shape[1]

        qh = self.x_q(self.x_q_norm(q_lat)).view(B, Q, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.x_kv(self.x_kv_norm(ctx)).chunk(2, dim=-1)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        if self.x_qh_norm is not None:
            qh = self.x_qh_norm(qh)
            k = self.x_kh_norm(k)
        if self.cross_rope:
            qh = _apply_rope(qh, q_cos, q_sin)
            k = _apply_rope(k, kv_cos, kv_sin)
        a_mask = ctx_mask.unsqueeze(1).unsqueeze(2) if ctx_mask is not None else None
        xa = F.scaled_dot_product_attention(
            qh, k, v,
            attn_mask=a_mask,
            dropout_p=self.attn_drop_p if self.training else 0.0,
            is_causal=False,
        )
        xa = self.x_o(xa.transpose(1, 2).contiguous().view(B, Q, D))
        if self.ls_x is not None:
            xa = xa * self.ls_x.to(xa.dtype)
        q_lat = q_lat + self.drop(xa)

        sq, sk, sv = self.s_qkv(self.s_norm(q_lat)).chunk(3, dim=-1)
        sq = sq.view(B, Q, self.n_heads, self.head_dim).transpose(1, 2)
        sk = sk.view(B, Q, self.n_heads, self.head_dim).transpose(1, 2)
        sv = sv.view(B, Q, self.n_heads, self.head_dim).transpose(1, 2)
        if self.s_qh_norm is not None:
            sq = self.s_qh_norm(sq)
            sk = self.s_kh_norm(sk)
        sq = _apply_rope(sq, q_cos, q_sin)
        sk = _apply_rope(sk, q_cos, q_sin)
        sa = F.scaled_dot_product_attention(
            sq, sk, sv,
            dropout_p=self.attn_drop_p if self.training else 0.0,
            is_causal=False,
        )
        sa = self.s_o(sa.transpose(1, 2).contiguous().view(B, Q, D))
        if self.ls_s is not None:
            sa = sa * self.ls_s.to(sa.dtype)
        q_lat = q_lat + self.drop(sa)

        gate, up = self.ffn_in(self.ffn_norm(q_lat)).chunk(2, dim=-1)
        f = self.ffn_out(F.silu(gate) * up)
        if self.ls_ffn is not None:
            f = f * self.ls_ffn.to(f.dtype)
        q_lat = q_lat + self.drop(f)
        return q_lat


class QueryResampler(nn.Module):
    """Zero-initialized fixed-query cross-attention resampler: [B, L, d_ctx] -> [B, n_queries, d_out].

    Used for diffusion targets with fixed-length query conditioning streams (such as Ming Image 0.2 Design's
    256-token `cap_feats` stream). Predicts a residual added onto a stored per-query mean tensor.

    By default (`cross_rope=False, use_ctx_pos=True`), cross-attention matches learned query slots
    directly to content + sinusoidal-positioned context tokens without conflating query slot index
    (0..255) with prompt token position (0..L-1). Legacy adapters without `cross_rope` in metadata
    still load with `cross_rope=True, use_ctx_pos=False`.
    """

    def __init__(
        self,
        d_ctx,
        d_out,
        n_queries=256,
        d_model=768,
        n_layers=4,
        n_heads=12,
        ffn_mult=2,
        dropout=0.1,
        cross_rope=False,
        use_ctx_pos=None,
        qk_norm=False,
        norm_type="layer",
        layerscale_init=0.0,
    ):
        super().__init__()
        if use_ctx_pos is None:
            use_ctx_pos = not bool(cross_rope)
        self.config = {
            "d_ctx": int(d_ctx),
            "d_out": int(d_out),
            "n_queries": int(n_queries),
            "d_model": int(d_model),
            "n_layers": int(n_layers),
            "n_heads": int(n_heads),
            "ffn_mult": int(ffn_mult),
            "cross_rope": bool(cross_rope),
            "use_ctx_pos": bool(use_ctx_pos),
        }
        if qk_norm:
            self.config["qk_norm"] = True
        if norm_type != "layer":
            self.config["norm_type"] = str(norm_type)
        if float(layerscale_init) > 0.0:
            self.config["layerscale_init"] = float(layerscale_init)

        ffn_dim = int(d_model * ffn_mult)
        self.n_queries = int(n_queries)
        self.d_model = int(d_model)
        self.use_ctx_pos = bool(use_ctx_pos)
        self.ctx_drop = nn.Dropout(dropout)
        self.ctx_proj = nn.Linear(d_ctx, d_model)
        self.ctx_norm = _make_norm(d_model, norm_type)
        if self.use_ctx_pos:
            self.ctx_pos_scale = nn.Parameter(torch.tensor(0.1))
        else:
            self.ctx_pos_scale = None
        self.queries = nn.Parameter(torch.randn(1, n_queries, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            [
                QueryResamplerBlock(
                    d_model,
                    n_heads,
                    ffn_dim,
                    dropout=dropout,
                    cross_rope=cross_rope,
                    qk_norm=qk_norm,
                    norm_type=norm_type,
                    layerscale_init=layerscale_init,
                )
                for _ in range(n_layers)
            ]
        )
        self.out_norm = _make_norm(d_model, norm_type)
        self.out_proj = nn.Linear(d_model, d_out)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, ctx, valid_mask=None):
        B, L, _ = ctx.shape
        if L == 0:
            return ctx.new_zeros((B, self.n_queries, self.out_proj.out_features))
        c = self.ctx_norm(self.ctx_proj(self.ctx_drop(ctx)))
        if self.ctx_pos_scale is not None:
            pe = _sinusoidal_pos_emb(L, self.d_model, c.device, c.dtype)
            c = c + self.ctx_pos_scale.to(c.dtype) * pe
        if valid_mask is not None:
            c = c * valid_mask.unsqueeze(-1).to(c.dtype)
        q = self.queries.expand(B, -1, -1).to(c.dtype)
        head_dim = self.blocks[0].head_dim
        q_cos, q_sin = _rope_cos_sin(self.n_queries, head_dim, c.device, c.dtype)
        kv_cos, kv_sin = _rope_cos_sin(L, head_dim, c.device, c.dtype) if self.blocks[0].cross_rope else (None, None)
        for blk in self.blocks:
            q = blk(q, c, q_cos, q_sin, kv_cos, kv_sin, ctx_mask=valid_mask)
        return self.out_proj(self.out_norm(q))


def build_resampler_from_projection(proj, device, prefix="cap."):
    """Instantiate and load a QueryResampler from a projection dict, or return None."""
    cap_keys = [k for k in proj if k.startswith(prefix)]
    if not cap_keys:
        return None
    cfg_key = "cap_config" if prefix == "cap." else (prefix.rstrip(".") + "_config")
    raw_cfg = proj.get(cfg_key)
    if isinstance(raw_cfg, str):
        cfg = json.loads(raw_cfg)
    elif isinstance(raw_cfg, dict):
        cfg = raw_cfg
    else:
        raise ValueError("Adapter has %s weights but is missing '%s' metadata" % (prefix, cfg_key))

    sample_w = proj[cap_keys[0]]
    dtype = sample_w.dtype if device.type == "cuda" else torch.float32
    net = QueryResampler(
        d_ctx=cfg["d_ctx"],
        d_out=cfg["d_out"],
        n_queries=cfg.get("n_queries", 256),
        d_model=cfg.get("d_model", 768),
        n_layers=cfg.get("n_layers", 4),
        n_heads=cfg.get("n_heads", 12),
        ffn_mult=cfg.get("ffn_mult", 2),
        dropout=0.0,
        cross_rope=bool(cfg.get("cross_rope", True)),
        use_ctx_pos=bool(cfg.get("use_ctx_pos", False)),
        qk_norm=bool(cfg.get("qk_norm", False)),
        norm_type=str(cfg.get("norm_type", "layer")),
        layerscale_init=float(cfg.get("layerscale_init", 0.0)),
    )
    state = {k[len(prefix):]: proj[k] for k in cap_keys}
    net.load_state_dict(state, strict=True)
    net = net.to(device=device, dtype=dtype)
    net.train(False)
    for p in net.parameters():
        p.requires_grad_(False)
    return net
