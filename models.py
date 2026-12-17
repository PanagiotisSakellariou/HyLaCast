# ==================================================================================================
# SPACE WEATHER PROJECT - SHARED MODEL CODE
# ==================================================================================================
#
# GraphAutoencoder (Phase 1)
# --------------------------
#   encode : grid state X (B, N_grid, 12)  ->  latent Z (B, N_mesh, d_z)
#   decode : latent Z (B, N_mesh, d_z)     ->  grid state X_hat (B, N_grid, 12)
#
#   grid --G2M--> mesh --(m2m layers)--> Z --(m2m layers)--> mesh --M2G--> grid
#
# The decoder only sees Z plus FIXED information (node positions, edge geometry). There is no skip
# connection from encoder to decoder, so everything about the state has to pass through Z. That is
# what makes Z usable as the state for the Phase 2 forecaster.
#
# Building blocks follow the paper / Neural-LAM: interaction networks (edge update, then node
# update, both residual), MLPs with one hidden layer, Swish (SiLU) activation and LayerNorm.
# Plain PyTorch only: message aggregation uses index_add_.
# ==================================================================================================

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class MLP(nn.Module):
    """Linear -> SiLU -> Linear (-> LayerNorm)."""

    def __init__(self, d_in, d_out, d_hidden=None, layer_norm=True):
        super().__init__()
        d_hidden = d_hidden or d_out
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.SiLU(), nn.Linear(d_hidden, d_out))
        self.norm = nn.LayerNorm(d_out) if layer_norm else nn.Identity()

    def forward(self, x):
        return self.norm(self.net(x))


def mean_aggregate(messages, receivers, counts):
    """
    messages : (B, E, d)   one message per edge
    receivers: (E,)        receiving node of each edge
    counts   : (N_recv,)   number of incoming edges per receiving node
    returns  : (B, N_recv, d) mean of incoming messages (computed in float32)
    """
    B, _, d = messages.shape
    out = torch.zeros(B, counts.shape[0], d, device=messages.device, dtype=torch.float32)
    out.index_add_(1, receivers, messages.float())
    return out / counts.clamp_min(1)[None, :, None]


class InteractionNet(nn.Module):
    """
    One message-passing step from a sender node set to a receiver node set.
        e'  = e + MLP([e, h_sender, h_receiver])          (per edge)
        h_r = h_r + MLP([h_r, mean of incoming e'])        (per receiver node)
    """

    def __init__(self, d):
        super().__init__()
        self.edge_mlp = MLP(3 * d, d)
        self.node_mlp = MLP(2 * d, d)

    def forward(self, h_send, h_recv, e, edge_index, recv_counts):
        s, r = edge_index[0], edge_index[1]
        B = h_recv.shape[0]
        e = e.expand(B, -1, -1)
        e_new = self.edge_mlp(torch.cat([e, h_send[:, s], h_recv[:, r]], dim=-1))
        agg = mean_aggregate(e_new, r, recv_counts).to(h_recv.dtype)
        h_recv = h_recv + self.node_mlp(torch.cat([h_recv, agg], dim=-1))
        return h_recv, e + e_new


def _normalize_edge_features(feat):
    """Scale edge geometry so the longest edge has length 1."""
    return feat / feat.norm(dim=1).max().clamp_min(1e-12)


class GraphAutoencoder(nn.Module):
    def __init__(self, graph, grid_static, n_features=12, d_hidden=64, d_latent=64,
                 n_enc_layers=4, n_dec_layers=4, checkpoint_grid_layers=True,
                 tf_layers=0, tf_heads=8):
        """
        graph       : dict from data_loader.load_graph (zero-based indices)
        grid_static : (N_grid, n_static) float32, fixed per-node inputs (standardized x, z, r)
        tf_layers   : transformer layers over all mesh nodes, in the encoder (after message passing)
                      and in the decoder (before message passing). 0 = message passing only.
                      Message passing only reaches a few mesh hops; attention connects the whole domain.
        """
        super().__init__()
        self.n_features = n_features
        self.d_latent = d_latent
        self.checkpoint_grid_layers = checkpoint_grid_layers

        n_mesh = graph["n_mesh"]
        n_grid = grid_static.shape[0]
        g2m, m2g, m2m = graph["g2m_edge_index"], graph["m2g_edge_index"], graph["m2m_edge_index"][0]

        # Fixed graph data: buffers move with .to(device) but are not saved in checkpoints.
        def buf(name, value):
            self.register_buffer(name, value, persistent=False)

        buf("g2m_index", g2m)
        buf("m2g_index", m2g)
        buf("m2m_index", m2m)
        buf("g2m_counts", torch.bincount(g2m[1], minlength=n_mesh).float())
        buf("m2g_counts", torch.bincount(m2g[1], minlength=n_grid).float())
        buf("m2m_counts", torch.bincount(m2m[1], minlength=n_mesh).float())
        buf("g2m_feat", _normalize_edge_features(graph["g2m_features"]))
        buf("m2g_feat", _normalize_edge_features(graph["m2g_features"]))
        buf("m2m_feat", _normalize_edge_features(graph["m2m_features"][0]))
        buf("mesh_static", graph["mesh_features"][0].float())
        buf("grid_static", torch.as_tensor(grid_static, dtype=torch.float32))
        self.tf_layers = tf_layers
        if tf_layers > 0:
            # mesh_static = mesh node (x, z) positions scaled to about [-1, 1]
            buf("mesh_pe", sincos_points(self.mesh_static, d_hidden))

        n_static, n_mesh_static, n_edge = grid_static.shape[1], self.mesh_static.shape[1], self.g2m_feat.shape[1]
        d = d_hidden

        # ---- encoder ----
        self.enc_grid_embed = MLP(n_features + n_static, d)
        self.enc_mesh_embed = MLP(n_mesh_static, d)
        self.enc_g2m_embed = MLP(n_edge, d)
        self.enc_m2m_embed = MLP(n_edge, d)
        self.enc_g2m = InteractionNet(d)
        self.enc_layers = nn.ModuleList([InteractionNet(d) for _ in range(n_enc_layers)])
        self.enc_tf = _transformer(d, tf_layers, tf_heads) if tf_layers > 0 else None
        self.to_latent = nn.Linear(d, d_latent)

        # ---- decoder ----
        self.from_latent = nn.Linear(d_latent, d)
        self.dec_mesh_embed = MLP(n_mesh_static, d)
        self.dec_m2m_embed = MLP(n_edge, d)
        self.dec_tf = _transformer(d, tf_layers, tf_heads) if tf_layers > 0 else None
        self.dec_grid_embed = MLP(n_static, d)          # positions only, no data
        self.dec_m2g_embed = MLP(n_edge, d)
        self.dec_layers = nn.ModuleList([InteractionNet(d) for _ in range(n_dec_layers)])
        self.dec_m2g = InteractionNet(d)
        self.output = MLP(d, n_features, layer_norm=False)

    def _grid_step(self, layer, *args):
        """The grid<->mesh steps touch 0.7-2M edges; checkpointing trades compute for memory."""
        if self.checkpoint_grid_layers and self.training:
            return checkpoint(layer, *args, use_reentrant=False)
        return layer(*args)

    def encode(self, x):
        """x: (B, N_grid, 12) normalized state -> Z: (B, N_mesh, d_latent)"""
        return self.to_latent(self.encode_features(x))

    def encode_features(self, x):
        """Mesh-node features before the latent projection: (B, N_mesh, d_hidden)."""
        B = x.shape[0]
        grid_h = self.enc_grid_embed(torch.cat([x, self.grid_static.expand(B, -1, -1)], dim=-1))
        mesh_h = self.enc_mesh_embed(self.mesh_static).expand(B, -1, -1)
        e_g2m = self.enc_g2m_embed(self.g2m_feat)[None]
        mesh_h, _ = self._grid_step(self.enc_g2m, grid_h, mesh_h, e_g2m, self.g2m_index, self.g2m_counts)

        e = self.enc_m2m_embed(self.m2m_feat)[None]
        for layer in self.enc_layers:
            mesh_h, e = layer(mesh_h, mesh_h, e, self.m2m_index, self.m2m_counts)
        if self.enc_tf is not None:
            mesh_h = self.enc_tf(mesh_h + self.mesh_pe)
        return mesh_h

    def decode(self, z):
        """z: (B, N_mesh, d_latent) -> x_hat: (B, N_grid, 12) normalized state"""
        B = z.shape[0]
        mesh_h = self.from_latent(z) + self.dec_mesh_embed(self.mesh_static)[None]
        if self.dec_tf is not None:
            mesh_h = self.dec_tf(mesh_h + self.mesh_pe)
        e = self.dec_m2m_embed(self.m2m_feat)[None]
        for layer in self.dec_layers:
            mesh_h, e = layer(mesh_h, mesh_h, e, self.m2m_index, self.m2m_counts)

        grid_h = self.dec_grid_embed(self.grid_static).expand(B, -1, -1)
        e_m2g = self.dec_m2g_embed(self.m2g_feat)[None]
        grid_h, _ = self._grid_step(self.dec_m2g, mesh_h, grid_h, e_m2g, self.m2g_index, self.m2g_counts)
        return self.output(grid_h)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


# ==================================================================================================
# IDEAL GAS LAW BUILT INTO THE OUTPUT
# ==================================================================================================
#
# In the data P = c * n * kB * T holds in every cell (c = 0.525, spread 0.5%). With this module the
# network's own P output is ignored and replaced by
#       log10 P = log10 rho + log10 T + offset
# (offset measured from the training data), written back in normalized units. The output still has
# all 12 fields, so evaluation is unchanged, and the gas law holds exactly.

class PressureFromGasLaw(nn.Module):
    def __init__(self, features, mean, std, offset):
        super().__init__()
        self.i_rho, self.i_P, self.i_T = features.index("rho"), features.index("P"), features.index("T")
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32), persistent=False)
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32), persistent=False)
        self.offset = float(offset)

    def forward(self, out):
        """out: (B, N, 12) normalized -> same, with the P channel derived from rho and T."""
        m, s = self.mean, self.std
        log_rho = out[..., self.i_rho].float() * s[self.i_rho] + m[self.i_rho]
        log_T = out[..., self.i_T].float() * s[self.i_T] + m[self.i_T]
        p_norm = (log_rho + log_T + self.offset - m[self.i_P]) / s[self.i_P]
        out = out.clone()
        out[..., self.i_P] = p_norm.to(out.dtype)
        return out


# ==================================================================================================
# ConvTransformerAE (Phase 1, alternative to the GNN)
# ==================================================================================================
#
# Same interface as GraphAutoencoder: encode/decode work on flat node arrays (B, N_grid, 12), so the
# training code does not care which model it trains. Inside, the state is put back on the regular
# 2D grid:
#
#   flat (B, N, 12) -> image (B, 12 + 3 static + 1 mask, 672, 1008)     [padded from 671 x 1006]
#   ENCODER: stem conv -> [residual conv block + stride-2 conv] x n_down
#            -> tokens (H/2^n x W/2^n) + 2D positional encoding -> transformer encoder
#            -> per-token MLP -> Z (B, n_tokens, d_latent)
#   DECODER: per-token MLP -> + positional encoding -> transformer encoder
#            -> [upsample x2 + conv + residual block] x n_down
#            -> concat static + mask (fixed info) -> residual block -> 1x1 conv -> 12 fields
#   image -> flat (B, N, 12), only valid cells are returned (the loss never sees masked cells)
#
# No skip connections from encoder to decoder: everything passes through Z.
# ==================================================================================================

class ResBlock2d(nn.Module):
    """GroupNorm -> SiLU -> conv3x3, twice, plus a residual connection."""

    def __init__(self, c_in, c_out, groups=8):
        super().__init__()
        self.n1 = nn.GroupNorm(math.gcd(groups, c_in), c_in)       # gcd: always divides the channels
        self.c1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.n2 = nn.GroupNorm(math.gcd(groups, c_out), c_out)
        self.c2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


def sincos_2d(h, w, d):
    """Fixed 2D sinusoidal positional encoding, (h*w, d). Half the channels encode the row, half the column."""
    assert d % 4 == 0, "d_model must be divisible by 4"
    q = d // 4
    omega = 1.0 / (10000 ** (torch.arange(q, dtype=torch.float32) / q))
    rows, cols = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    r = rows.reshape(-1, 1) * omega
    c = cols.reshape(-1, 1) * omega
    return torch.cat([r.sin(), r.cos(), c.sin(), c.cos()], dim=1)


def sincos_points(pos, d, scale=100.0):
    """
    Sinusoidal positional encoding for scattered points, (N, d), same frequencies as sincos_2d.
    pos: (N, 2) positions in about [-1, 1]; scale turns them into roughly 'node index' units
    (the mesh has about 100-150 nodes per axis), so the finest frequency resolves neighbouring nodes.
    """
    assert d % 4 == 0, "d_model must be divisible by 4"
    q = d // 4
    omega = 1.0 / (10000 ** (torch.arange(q, dtype=torch.float32) / q))
    a = pos[:, :1].float() * scale * omega
    b = pos[:, 1:2].float() * scale * omega
    return torch.cat([a.sin(), a.cos(), b.sin(), b.cos()], dim=1)


class QKNormTransformerLayer(nn.Module):
    """Pre-norm Transformer layer with LayerNorm on queries and keys (per head) before the dot product.
    Bounds the attention logits, the usual cause of loss spikes in long bf16 trainings."""

    def __init__(self, d, n_heads, ffn_mult=4):
        super().__init__()
        self.h, self.dh = n_heads, d // n_heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.q_norm, self.k_norm = nn.LayerNorm(self.dh), nn.LayerNorm(self.dh)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Linear(ffn_mult * d, d))

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(a)
        return x + self.ff(self.norm2(x))


def _transformer(d, n_layers, n_heads, ffn_mult=4, qk_norm=False):
    if qk_norm:
        return nn.Sequential(*[QKNormTransformerLayer(d, n_heads, ffn_mult) for _ in range(n_layers)], nn.LayerNorm(d))
    layer = nn.TransformerEncoderLayer(d_model=d, nhead=n_heads, dim_feedforward=ffn_mult * d, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True)
    return nn.Sequential(nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False), nn.LayerNorm(d))


class ConvTransformerAE(nn.Module):
    def __init__(self, grid, n_features=12, channels=(32, 64, 128, 256), d_latent=192,
                 tf_layers=4, tf_heads=8, latent_layer_norm=False, pressure_law=None, tf_ffn_mult=4, qk_norm=False):
        """
        grid      : data_loader.Grid (mask, coordinates, node order)
        channels  : channels per resolution level; len(channels) - 1 = number of x2 downsamplings.
                    The last entry is the transformer width.
        d_latent  : numbers per token in Z
        """
        super().__init__()
        self.n_features = n_features
        self.d_latent = d_latent
        n_down = len(channels) - 1
        f = 2 ** n_down
        self.Hp = int(math.ceil(grid.nz / f) * f)          # padded image size
        self.Wp = int(math.ceil(grid.nx / f) * f)
        self.h, self.w = self.Hp // f, self.Wp // f        # token grid
        self.n_tokens = self.h * self.w
        d = channels[-1]

        # Pixel index of every flat node in the padded (z, x) image.
        fi = grid.flat_index                                # into the (x, z)-ordered image
        xi, zi = fi // grid.nz, fi % grid.nz
        self.register_buffer("pix", torch.as_tensor(zi * self.Wp + xi, dtype=torch.long), persistent=False)

        # Fixed input channels: standardized x, z, r over the whole padded image, plus the valid mask.
        dx, dz = np.diff(grid.x).mean(), np.diff(grid.z).mean()
        xs = grid.x[0] + dx * np.arange(self.Wp)
        zs = grid.z[0] + dz * np.arange(self.Hp)
        XX, ZZ = np.meshgrid(xs, zs)
        RR = np.sqrt(XX ** 2 + ZZ ** 2)
        static = []
        for img, node_vals in [(XX, grid.node_x), (ZZ, grid.node_z), (RR, grid.node_r)]:
            static.append((img - node_vals.mean()) / node_vals.std())
        valid = np.zeros((self.Hp, self.Wp))
        valid[:grid.nz, :grid.nx] = grid.mask
        static.append(valid)
        self.register_buffer("static_img", torch.as_tensor(np.stack(static), dtype=torch.float32)[None],
                             persistent=False)
        self.register_buffer("pos", sincos_2d(self.h, self.w, d)[None], persistent=False)
        n_static = self.static_img.shape[1]

        # ---- encoder ----
        self.stem = nn.Conv2d(n_features + n_static, channels[0], 3, padding=1)
        self.enc_blocks = nn.ModuleList([ResBlock2d(channels[i], channels[i]) for i in range(n_down)])
        self.downs = nn.ModuleList([nn.Conv2d(channels[i], channels[i + 1], 3, stride=2, padding=1)
                                    for i in range(n_down)])
        self.enc_mid = ResBlock2d(d, d)
        self.enc_tf = _transformer(d, tf_layers, tf_heads, tf_ffn_mult, qk_norm)
        self.to_latent = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d_latent))
        self.latent_norm = nn.LayerNorm(d_latent, elementwise_affine=False) if latent_layer_norm else nn.Identity()

        # ---- decoder ----
        self.from_latent = nn.Sequential(nn.Linear(d_latent, d), nn.SiLU(), nn.Linear(d, d))
        self.dec_tf = _transformer(d, tf_layers, tf_heads, tf_ffn_mult, qk_norm)
        self.dec_mid = ResBlock2d(d, d)
        self.ups = nn.ModuleList([nn.Conv2d(channels[i + 1], channels[i], 3, padding=1) for i in range(n_down)])
        self.dec_blocks = nn.ModuleList([ResBlock2d(channels[i], channels[i]) for i in range(n_down)])
        self.dec_final = ResBlock2d(channels[0] + n_static, channels[0])
        self.output = nn.Conv2d(channels[0], n_features, 1)
        self.pressure_law = pressure_law          # PressureFromGasLaw or None

    # ---- flat <-> image ----
    def to_image(self, x):
        B, N, C = x.shape
        img = x.new_zeros(B, C, self.Hp * self.Wp)
        img[:, :, self.pix] = x.transpose(1, 2)
        return img.view(B, C, self.Hp, self.Wp)

    def to_flat(self, img):
        return img.flatten(2)[:, :, self.pix].transpose(1, 2)

    # ---- model ----
    def encode(self, x):
        """x: (B, N_grid, 12) normalized -> Z: (B, n_tokens, d_latent)"""
        return self.latent_norm(self.to_latent(self.encode_features(x)))

    def encode_features(self, x):
        """Token features before the latent projection: (B, n_tokens, channels[-1])."""
        B = x.shape[0]
        h = torch.cat([self.to_image(x), self.static_img.expand(B, -1, -1, -1).to(x.dtype)], dim=1)
        h = self.stem(h)
        for block, down in zip(self.enc_blocks, self.downs):
            h = down(block(h))
        h = self.enc_mid(h)
        tokens = h.flatten(2).transpose(1, 2) + self.pos              # (B, n_tokens, d)
        return self.enc_tf(tokens)

    def decode(self, z):
        """z: (B, n_tokens, d_latent) -> x_hat: (B, N_grid, 12) normalized"""
        B = z.shape[0]
        tokens = self.dec_tf(self.from_latent(z) + self.pos)
        h = tokens.transpose(1, 2).reshape(B, -1, self.h, self.w)
        h = self.dec_mid(h)
        for i in reversed(range(len(self.ups))):
            h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = self.dec_blocks[i](self.ups[i](h))
        h = torch.cat([h, self.static_img.expand(B, -1, -1, -1).to(h.dtype)], dim=1)
        h = self.output(self.dec_final(h))
        out = self.to_flat(h)
        return self.pressure_law(out) if self.pressure_law is not None else out

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z


# ==================================================================================================
# HYBRID AUTOENCODER: CONV + TRANSFORMER  AND  GNN, ONE SHARED Z
# ==================================================================================================
#
# The two autoencoders make almost independent errors (test error correlation 0.1-0.4); averaging
# their reconstructions lowered the test MSE by 29%. The hybrid learns one Z from both views:
#
#   encoder : conv branch  -> token features (84 x 126, 256)
#             GNN branch   -> mesh features (15,496 nodes, 128) -> onto the tokens (4 nearest nodes)
#             fusion MLP   -> Z (84 x 126 tokens x d_latent), same shape as the conv autoencoder
#   decoder : conv decoder (Z)                        -> fields
#             Z -> onto the mesh (4 nearest tokens)    -> GNN decoder -> fields
#             output = w * conv + (1 - w) * GNN, a learned weight per field (starts at mix_init)
#
# Token and mesh positions are physical (x, z) in Earth radii; the maps are fixed inverse-distance
# averages over the k nearest points, built once.

def knn_map(src_pos, dst_pos, k):
    """For every destination point: indices of the k nearest source points and inverse-distance weights."""
    idx, w = [], []
    for c in range(0, dst_pos.shape[0], 2048):
        d = torch.cdist(dst_pos[c:c + 2048], src_pos)
        dist, i = d.topk(k, dim=1, largest=False)
        ww = 1.0 / (dist + 1e-3)
        idx.append(i); w.append(ww / ww.sum(dim=1, keepdim=True))
    return torch.cat(idx), torch.cat(w)


def apply_map(x, idx, w):
    """x: (B, N_src, d) -> (B, N_dst, d) using the fixed k-nearest map."""
    return (x[:, idx] * w[None, :, :, None].to(x.dtype)).sum(dim=2)


class HybridAE(nn.Module):
    def __init__(self, grid, graph, grid_static, n_features=12, channels=(32, 64, 128, 256), d_latent=128,
                 tf_layers=4, gnn_hidden=128, gnn_layers=4, gnn_tf_layers=0, k=4, mix_init=0.6, tf_ffn_mult=4, qk_norm=False):
        super().__init__()
        self.conv = ConvTransformerAE(grid, n_features=n_features, channels=channels, d_latent=d_latent,
                                      tf_layers=tf_layers, tf_ffn_mult=tf_ffn_mult, qk_norm=qk_norm)
        self.gnn = GraphAutoencoder(graph, grid_static, n_features=n_features, d_hidden=gnn_hidden,
                                    d_latent=d_latent, n_enc_layers=gnn_layers, n_dec_layers=gnn_layers,
                                    tf_layers=gnn_tf_layers)
        self.h, self.w, self.n_tokens = self.conv.h, self.conv.w, self.conv.n_tokens
        d = channels[-1]
        self.fuse = nn.Sequential(nn.Linear(d + gnn_hidden, d), nn.SiLU(), nn.Linear(d, d_latent))
        self.mix_logit = nn.Parameter(torch.full((n_features,), math.log(mix_init / (1 - mix_init))))
        self.frozen_encoders = False
        self.last_branches = None

        # Physical positions [R_E]: token centres, and mesh nodes = mean of their connected grid cells
        f = 2 ** (len(channels) - 1)
        dx, dz = np.diff(grid.x).mean(), np.diff(grid.z).mean()
        tx = grid.x[0] + dx * (f * np.arange(self.w) + (f - 1) / 2)
        tz = grid.z[0] + dz * (f * np.arange(self.h) + (f - 1) / 2)
        TX, TZ = np.meshgrid(tx, tz)                                    # (h, w), row-major (z, x)
        tok_pos = torch.as_tensor(np.stack([TX.ravel(), TZ.ravel()], 1), dtype=torch.float32)
        g2m = graph["g2m_edge_index"]
        n_mesh = graph["n_mesh"]
        node_xz = torch.as_tensor(np.stack([grid.node_x, grid.node_z], 1), dtype=torch.float32)
        cnt = torch.bincount(g2m[1], minlength=n_mesh).float().clamp_min(1)[:, None]
        mesh_pos = torch.zeros(n_mesh, 2).index_add_(0, g2m[1], node_xz[g2m[0]]) / cnt
        m2t_idx, m2t_w = knn_map(mesh_pos, tok_pos, k)                  # tokens  <- mesh nodes
        t2m_idx, t2m_w = knn_map(tok_pos, mesh_pos, k)                  # mesh    <- tokens
        for name, v in [("m2t_idx", m2t_idx), ("m2t_w", m2t_w), ("t2m_idx", t2m_idx), ("t2m_w", t2m_w)]:
            self.register_buffer(name, v, persistent=False)

    # parameters of the two encoders (frozen in the cheap fine-tuning variant)
    def encoder_parameters(self):
        conv_enc = ["stem", "enc_blocks", "downs", "enc_mid", "enc_tf"]
        for n, p in self.conv.named_parameters():
            if n.split(".")[0] in conv_enc:
                yield p
        for n, p in self.gnn.named_parameters():
            if n.startswith("enc_"):
                yield p

    def freeze_encoders(self):
        for p in self.encoder_parameters():
            p.requires_grad_(False)
        self.frozen_encoders = True

    def encode(self, x):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen_encoders):
            fc = self.conv.encode_features(x)                           # (B, T, 256)
            fm = self.gnn.encode_features(x)                            # (B, M, 128)
        return self.fuse(torch.cat([fc, apply_map(fm, self.m2t_idx, self.m2t_w)], dim=-1))

    def mix(self):
        return torch.sigmoid(self.mix_logit)

    def decode_branches(self, z):
        x_conv = self.conv.decode(z)
        x_gnn = self.gnn.decode(apply_map(z, self.t2m_idx, self.t2m_w))
        return x_conv, x_gnn

    def decode(self, z):
        x_conv, x_gnn = self.decode_branches(z)
        self.last_branches = (x_conv, x_gnn)
        w = self.mix().to(x_conv.dtype)
        return w * x_conv + (1 - w) * x_gnn

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z
