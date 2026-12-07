"""PixelArtOmni: unified pixel-space Mixture-of-Transformers (MoT) model for 16x16 T2I + I2T."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .text import BOS, EOS, I2T_LEN, NULL, PAD, T2I_TEXT_LEN

TASK_T2I = 0
TASK_I2T = 1

KVCache = list[tuple[torch.Tensor, torch.Tensor]]


def sincos_2d(grid: int, dim: int) -> torch.Tensor:
    omega = 1.0 / 10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4))
    ys, xs = torch.meshgrid(
        torch.arange(grid, dtype=torch.float32),
        torch.arange(grid, dtype=torch.float32),
        indexing="ij",
    )
    return torch.cat([fn(p.reshape(-1, 1) * omega) for p in (ys, xs) for fn in (torch.sin, torch.cos)], dim=1)


def time_features(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freq = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    ang = t.float().unsqueeze(-1) * 1000.0 * freq
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def _apply_drop(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    if (not training) or p <= 0.0:
        return x
    return F.dropout(x, p=p, training=True)


class TextExpert(nn.Module):
    """Decoupled causal text pathway used for image-to-text decoding."""

    def __init__(self, width: int, heads: int, mlp_ratio: int = 4):
        super().__init__()
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        hidden = width * mlp_ratio
        self.norm_t1 = nn.LayerNorm(width)
        self.qkv_t = nn.Linear(width, width * 3)
        self.q_norm_t = RMSNorm(self.head_dim)
        self.k_norm_t = RMSNorm(self.head_dim)
        self.proj_t = nn.Linear(width, width)
        self.norm_t2 = nn.LayerNorm(width)
        self.fc1_t = nn.Linear(width, hidden)
        self.fc2_t = nn.Linear(hidden, width)

    def qkv(self, h_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = h_t.shape
        qkv = self.qkv_t(self.norm_t1(h_t)).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return self.q_norm_t(qkv[0]), self.k_norm_t(qkv[1]), qkv[2]

    def finish(
        self, h_t: torch.Tensor, attn_out: torch.Tensor, *, drop_p: float = 0.0, training: bool = False
    ) -> torch.Tensor:
        b, _, n, _ = attn_out.shape
        o = attn_out.transpose(1, 2).reshape(b, n, self.width)
        h_t = h_t + _apply_drop(self.proj_t(o), drop_p, training)
        return h_t + _apply_drop(self.fc2_t(F.gelu(self.fc1_t(self.norm_t2(h_t)))), drop_p, training)


class MoTBlock(nn.Module):
    """Mixture-of-Transformers block: shared image expert & cross-modal attention, decoupled text experts."""

    def __init__(
        self,
        width: int,
        heads: int,
        mlp_ratio: int = 4,
        gate_init: float = 0.1,
        decoupled_text: bool = True,
    ):
        super().__init__()
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self._gate_init = gate_init
        hidden = width * mlp_ratio

        # T2I text expert
        self.norm_t1 = nn.LayerNorm(width)
        self.qkv_t = nn.Linear(width, width * 3)
        self.q_norm_t = RMSNorm(self.head_dim)
        self.k_norm_t = RMSNorm(self.head_dim)
        self.proj_t = nn.Linear(width, width)
        self.norm_t2 = nn.LayerNorm(width)
        self.fc1_t = nn.Linear(width, hidden)
        self.fc2_t = nn.Linear(hidden, width)

        # Shared image expert (modulated by AdaLN(t, task_id))
        self.norm_i1 = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv_i = nn.Linear(width, width * 3)
        self.q_norm_i = RMSNorm(self.head_dim)
        self.k_norm_i = RMSNorm(self.head_dim)
        self.proj_i = nn.Linear(width, width)
        self.norm_i2 = nn.LayerNorm(width, elementwise_affine=False)
        self.fc1_i = nn.Linear(width, hidden)
        self.fc2_i = nn.Linear(hidden, width)
        self.ada_i = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

        # Decoupled I2T text expert
        self.i2t_text = TextExpert(width, heads, mlp_ratio) if decoupled_text else None

    def init_adaln(self) -> None:
        nn.init.normal_(self.ada_i[1].weight, std=1e-3)
        nn.init.zeros_(self.ada_i[1].bias)
        w = self.width
        with torch.no_grad():
            self.ada_i[1].bias[2 * w : 3 * w].fill_(self._gate_init)
            self.ada_i[1].bias[5 * w : 6 * w].fill_(self._gate_init)

    def copy_text_to_i2t(self) -> None:
        if self.i2t_text is None:
            return
        with torch.no_grad():
            for attr in ("norm_t1", "qkv_t", "q_norm_t", "k_norm_t", "proj_t", "norm_t2", "fc1_t", "fc2_t"):
                getattr(self.i2t_text, attr).load_state_dict(getattr(self, attr).state_dict())

    def _qkv_text(self, h_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = h_t.shape
        qkv = self.qkv_t(self.norm_t1(h_t)).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return self.q_norm_t(qkv[0]), self.k_norm_t(qkv[1]), qkv[2]

    def _qkv_image(self, h_i: torch.Tensor, c_i: torch.Tensor):
        b, n, _ = h_i.shape
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada_i(c_i).chunk(6, dim=-1)
        x = _modulate(self.norm_i1(h_i), shift1, scale1)
        qkv = self.qkv_i(x).view(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return self.q_norm_i(qkv[0]), self.k_norm_i(qkv[1]), qkv[2], (gate1, shift2, scale2, gate2)

    def _finish_text(
        self, h_t: torch.Tensor, attn_out: torch.Tensor, *, drop_p: float = 0.0, training: bool = False
    ) -> torch.Tensor:
        b, _, n, _ = attn_out.shape
        o = attn_out.transpose(1, 2).reshape(b, n, self.width)
        h_t = h_t + _apply_drop(self.proj_t(o), drop_p, training)
        return h_t + _apply_drop(self.fc2_t(F.gelu(self.fc1_t(self.norm_t2(h_t)))), drop_p, training)

    def _finish_image(self, h_i: torch.Tensor, attn_out: torch.Tensor, mods) -> torch.Tensor:
        gate1, shift2, scale2, gate2 = mods
        b, _, n, _ = attn_out.shape
        o = attn_out.transpose(1, 2).reshape(b, n, self.width)
        h_i = h_i + gate1.unsqueeze(1) * self.proj_i(o)
        x = _modulate(self.norm_i2(h_i), shift2, scale2)
        return h_i + gate2.unsqueeze(1) * self.fc2_i(F.gelu(self.fc1_i(x)))

    def forward_text_only(self, h_t: torch.Tensor, kv_only: bool = False):
        q_t, k_t, v_t = self._qkv_text(h_t)
        if kv_only:
            return None, (k_t, v_t)
        a_t = F.scaled_dot_product_attention(q_t, k_t, v_t)
        return self._finish_text(h_t, a_t), (k_t, v_t)

    def forward_image_given_text_kv(self, h_i: torch.Tensor, c_i: torch.Tensor, text_kv):
        q_i, k_i, v_i, mods = self._qkv_image(h_i, c_i)
        k_t, v_t = text_kv
        a_i = F.scaled_dot_product_attention(q_i, torch.cat([k_t, k_i], dim=2), torch.cat([v_t, v_i], dim=2))
        return self._finish_image(h_i, a_i, mods)

    def forward_image_only(self, h_i: torch.Tensor, c_i: torch.Tensor, kv_only: bool = False):
        q_i, k_i, v_i, mods = self._qkv_image(h_i, c_i)
        if kv_only:
            return None, (k_i, v_i)
        a_i = F.scaled_dot_product_attention(q_i, k_i, v_i)
        return self._finish_image(h_i, a_i, mods), (k_i, v_i)

    def forward_text_given_vis_kv(
        self,
        h_t: torch.Tensor,
        vis_kv,
        txt_kv=None,
        *,
        drop_p: float = 0.0,
        training: bool = False,
    ):
        q_t, k_t, v_t = self.i2t_text.qkv(h_t) if self.i2t_text is not None else self._qkv_text(h_t)
        k_i, v_i = vis_kv
        if txt_kv is None:
            new_k_t, new_v_t = k_t, v_t
        else:
            new_k_t = torch.cat([txt_kv[0], k_t], dim=2)
            new_v_t = torch.cat([txt_kv[1], v_t], dim=2)
        k_all = torch.cat([k_i, new_k_t], dim=2)
        v_all = torch.cat([v_i, new_v_t], dim=2)
        q_len = q_t.shape[2]
        if q_len == 1:
            a_t = F.scaled_dot_product_attention(q_t, k_all, v_all)
        else:
            n_i = k_i.shape[2]
            prev_len = new_k_t.shape[2] - q_len
            vis_ok = torch.ones((q_len, n_i + prev_len), dtype=torch.bool, device=h_t.device)
            causal = torch.tril(torch.ones((q_len, q_len), dtype=torch.bool, device=h_t.device))
            a_t = F.scaled_dot_product_attention(q_t, k_all, v_all, attn_mask=torch.cat([vis_ok, causal], dim=1))
        if self.i2t_text is not None:
            out_t = self.i2t_text.finish(h_t, a_t, drop_p=drop_p, training=training)
        else:
            out_t = self._finish_text(h_t, a_t, drop_p=drop_p, training=training)
        return out_t, (new_k_t, new_v_t)


class PixelArtOmni(nn.Module):
    """Unified pixel-space MoT model for 16x16 text-to-image generation and image-to-text captioning."""

    def __init__(
        self,
        n_vocab: int = 10949,
        width: int = 192,
        depth: int = 8,
        heads: int = 4,
        patch: int = 2,
        mlp_ratio: int = 4,
        gate_init: float = 0.1,
        tie_lm_head: bool = False,
        decoupled_text: bool = True,
        i2t_text_dropout: float = 0.0,
        **_,
    ):
        super().__init__()
        if decoupled_text and tie_lm_head:
            raise ValueError("decoupled_text=True requires tie_lm_head=False")
        self.n_vocab = n_vocab
        self.width = width
        self.depth = depth
        self.heads = heads
        self.patch = patch
        self.mlp_ratio = mlp_ratio
        self.grid = 16 // patch
        self.pdim = 4 * patch * patch
        self.tie_lm_head = bool(tie_lm_head)
        self.decoupled_text = bool(decoupled_text)
        self.i2t_text_dropout = float(i2t_text_dropout)

        self.text_emb = nn.Embedding(n_vocab, width)
        self.txt_pos = nn.Parameter(torch.zeros(I2T_LEN, width))
        self.pix_in = nn.Linear(self.pdim, width)
        self.register_buffer("pix_pos", sincos_2d(self.grid, width), persistent=False)

        self.time_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.task_emb = nn.Embedding(2, width)
        self.blocks = nn.ModuleList(
            MoTBlock(width, heads, mlp_ratio, gate_init=gate_init, decoupled_text=self.decoupled_text)
            for _ in range(depth)
        )

        self.norm_pix_out = nn.LayerNorm(width, elementwise_affine=False)
        self.ada_pix_out = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.pix_out = nn.Linear(width, self.pdim)

        self.norm_txt_out = nn.LayerNorm(width)
        if self.tie_lm_head:
            self.lm_bias = nn.Parameter(torch.zeros(n_vocab))
            self.lm_head = None
        else:
            self.register_parameter("lm_bias", None)
            self.lm_head = nn.Linear(width, n_vocab, bias=True)

        if self.decoupled_text:
            self.text_emb_i2t = nn.Embedding(n_vocab, width)
            self.txt_pos_i2t = nn.Parameter(torch.zeros(I2T_LEN, width))
        else:
            self.text_emb_i2t = None
            self.register_parameter("txt_pos_i2t", None)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm) and m.elementwise_affine:
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.text_emb.weight, std=0.02)
        nn.init.normal_(self.txt_pos, std=0.02)
        nn.init.normal_(self.task_emb.weight, std=0.02)
        for blk in self.blocks:
            blk.init_adaln()
        nn.init.zeros_(self.ada_pix_out[1].weight)
        nn.init.zeros_(self.ada_pix_out[1].bias)
        nn.init.normal_(self.pix_out.weight, std=0.02)
        nn.init.zeros_(self.pix_out.bias)

        with torch.no_grad():
            if self.lm_head is not None:
                self.lm_head.weight.copy_(self.text_emb.weight)
                self.lm_head.bias.zero_()
            if self.decoupled_text and self.text_emb_i2t is not None and self.txt_pos_i2t is not None:
                self.text_emb_i2t.weight.copy_(self.text_emb.weight)
                self.txt_pos_i2t.copy_(self.txt_pos)
                for blk in self.blocks:
                    blk.copy_text_to_i2t()

    def _embed_text(self, ids: torch.Tensor, pos_offset: int = 0, for_i2t: bool = False) -> torch.Tensor:
        length = ids.shape[1]
        if for_i2t and self.text_emb_i2t is not None and self.txt_pos_i2t is not None:
            return self.text_emb_i2t(ids) + self.txt_pos_i2t[pos_offset : pos_offset + length].unsqueeze(0)
        return self.text_emb(ids) + self.txt_pos[pos_offset : pos_offset + length].unsqueeze(0)

    def _embed_image(self, x: torch.Tensor) -> torch.Tensor:
        b, p, g = x.shape[0], self.patch, self.grid
        patches = x.view(b, 4, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(b, g * g, self.pdim)
        return self.pix_in(patches) + self.pix_pos.unsqueeze(0)

    def _image_cond(self, t: torch.Tensor, task_id: int) -> torch.Tensor:
        tf = time_features(t, self.width).to(self.time_mlp[0].weight.dtype)
        task = torch.full((t.shape[0],), task_id, dtype=torch.long, device=t.device)
        return self.time_mlp(tf) + self.task_emb(task)

    def _decode_text_logits(self, h_t: torch.Tensor) -> torch.Tensor:
        h = self.norm_txt_out(h_t)
        return self.lm_head(h) if self.lm_head is not None else F.linear(h, self.text_emb.weight, self.lm_bias)

    # ---------------- T2I ----------------

    def encode_text_kv(self, cap_ids: torch.Tensor) -> KVCache:
        h_t = self._embed_text(cap_ids, pos_offset=0, for_i2t=False)
        cache: KVCache = []
        last = self.depth - 1
        for j, blk in enumerate(self.blocks):
            h_t, kv = blk.forward_text_only(h_t, kv_only=(j == last))
            cache.append(kv)
        return cache

    def forward_image_given_text_kv(self, z: torch.Tensor, t: torch.Tensor, text_kv: KVCache) -> torch.Tensor:
        h_i = self._embed_image(z)
        c_i = self._image_cond(t, TASK_T2I)
        for blk, kv in zip(self.blocks, text_kv):
            h_i = blk.forward_image_given_text_kv(h_i, c_i, kv)
        shift, scale = self.ada_pix_out(c_i).chunk(2, dim=-1)
        y = self.pix_out(_modulate(self.norm_pix_out(h_i), shift, scale))
        b, p, g = y.shape[0], self.patch, self.grid
        return y.view(b, g, g, 4, p, p).permute(0, 3, 1, 4, 2, 5).reshape(b, 4, 16, 16)

    def forward_t2i(self, z: torch.Tensor, t: torch.Tensor, cap_ids: torch.Tensor) -> torch.Tensor:
        """T2I forward pass predicting clean image x_0 [B, 4, 16, 16]."""
        return self.forward_image_given_text_kv(z, t, self.encode_text_kv(cap_ids))

    # ---------------- I2T ----------------

    def encode_image_kv(self, x: torch.Tensor) -> KVCache:
        h_i = self._embed_image(x)
        t0 = torch.zeros(x.shape[0], device=x.device, dtype=torch.float32)
        c_i = self._image_cond(t0, TASK_I2T)
        cache: KVCache = []
        last = self.depth - 1
        for j, blk in enumerate(self.blocks):
            h_i, kv = blk.forward_image_only(h_i, c_i, kv_only=(j == last))
            cache.append(kv)
        return cache

    def forward_i2t(self, x: torch.Tensor, ar_in: torch.Tensor) -> torch.Tensor:
        """I2T teacher-forcing forward pass returning next-token logits [B, L, n_vocab]."""
        vis_kv = self.encode_image_kv(x)
        h_t = self._embed_text(ar_in, pos_offset=0, for_i2t=True)
        h_t = _apply_drop(h_t, self.i2t_text_dropout, self.training)
        for blk, vkv in zip(self.blocks, vis_kv):
            h_t, _ = blk.forward_text_given_vis_kv(
                h_t, vkv, txt_kv=None, drop_p=self.i2t_text_dropout, training=self.training
            )
        return self._decode_text_logits(h_t)

    def decode_text_step(self, tok_id: torch.Tensor, pos: int, vis_kv: KVCache, txt_kv: KVCache | None):
        h_t = self._embed_text(tok_id, pos_offset=pos, for_i2t=True)
        new_txt_kv: KVCache = []
        for j, blk in enumerate(self.blocks):
            prev = None if txt_kv is None else txt_kv[j]
            h_t, updated = blk.forward_text_given_vis_kv(h_t, vis_kv[j], txt_kv=prev, drop_p=0.0, training=False)
            new_txt_kv.append(updated)
        return self._decode_text_logits(h_t)[:, 0], new_txt_kv

    @torch.no_grad()
    def generate_caption(
        self,
        x: torch.Tensor,
        max_words: int = T2I_TEXT_LEN,
        temperature: float = 0.0,
        gen: torch.Generator | None = None,
    ) -> torch.Tensor:
        b, dev = x.shape[0], x.device
        vis_kv = self.encode_image_kv(x)
        txt_kv: KVCache | None = None
        cur = torch.full((b, 1), BOS, dtype=torch.long, device=dev)
        finished = torch.zeros(b, dtype=torch.bool, device=dev)
        out_tokens = []
        max_steps = max_words + 1
        for pos in range(max_steps):
            if pos == max_words:
                nxt = torch.where(
                    finished,
                    torch.full((b,), PAD, dtype=torch.long, device=dev),
                    torch.full((b,), EOS, dtype=torch.long, device=dev),
                )
                out_tokens.append(nxt)
                break
            logits, txt_kv = self.decode_text_step(cur, pos, vis_kv, txt_kv)
            logits = logits.clone()
            logits[:, PAD] = -1e9
            logits[:, NULL] = -1e9
            logits[:, BOS] = -1e9
            if temperature <= 0.0:
                nxt = logits.argmax(dim=-1)
            else:
                probs = F.softmax(logits.float() / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1, generator=gen).squeeze(1)
            nxt = torch.where(finished, torch.full_like(nxt, PAD), nxt)
            out_tokens.append(nxt)
            finished = finished | (nxt == EOS)
            if finished.all():
                break
            cur = nxt.unsqueeze(1)
        if len(out_tokens) < max_steps:
            pad_col = torch.full((b,), PAD, dtype=torch.long, device=dev)
            out_tokens.extend([pad_col] * (max_steps - len(out_tokens)))
        return torch.stack(out_tokens, dim=1)
