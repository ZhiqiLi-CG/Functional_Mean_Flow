"""Network of the 2D SDF experiment (MNIST), following the architecture of Functional Diffusion
(Zhang & Wonka, CVPR 2024, https://github.com/1zb/functional-diffusion)."""
from functools import wraps
import math
import os

import numpy as np
import torch
from torch import nn, einsum
import torch.nn.functional as F
from einops import rearrange, repeat
from timm.models.layers import DropPath


def mean_variance(x: torch.Tensor, dim=1) -> torch.Tensor:
    """Batch average of the spatial variance of a function sampled at points (x: [B, N, 1])."""
    return x.var(dim=dim, unbiased=False).mean()


def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d

def cache_fn(f):
    cache = None
    @wraps(f)
    def cached_fn(*args, _cache = True, **kwargs):
        if not _cache:
            return f(*args, **kwargs)
        nonlocal cache
        if cache is not None:
            return cache
        cache = f(*args, **kwargs)
        return cache
    return cached_fn

class PreNorm(nn.Module):
    def __init__(self, dim, fn, context_dim = None, modulated=False):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(context_dim) if exists(context_dim) else None

        self.modulated = modulated
        if self.modulated:
            self.gamma = nn.Linear(dim, dim, bias=False)
            self.beta = nn.Linear(dim, dim, bias=False)
            nn.init.zeros_(self.gamma.weight)
            nn.init.zeros_(self.beta.weight)

    def forward(self, x, **kwargs):
        x = self.norm(x)

        if self.modulated:
            label = kwargs.pop('label')
            gamma = self.gamma(label) # b 1 c
            beta = self.beta(label) # b 1 c
            x = (1 + gamma) * x + beta

        if exists(self.norm_context):
            context = kwargs['context']
            normed_context = self.norm_context(context)
            kwargs.update(context = normed_context)

        return self.fn(x, **kwargs)

class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim = -1)
        return x * F.gelu(gates)

class FeedForward(nn.Module):
    def __init__(self, dim, mult = 4, drop_path_rate = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult * 2),
            GEGLU(),
            nn.Linear(dim * mult, dim)
        )

        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def forward(self, x):
        return self.drop_path(self.net(x))

class Attention(nn.Module):
    def __init__(self, query_dim, context_dim = None, heads = 8, dim_head = 64, drop_path_rate = 0.0):
        super().__init__()
        inner_dim = dim_head * heads
        context_dim = default(context_dim, query_dim)
        self.scale = dim_head ** -0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias = False)
        self.to_kv = nn.Linear(context_dim, inner_dim * 2, bias = False)
        self.to_out = nn.Linear(inner_dim, query_dim)

        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0. else nn.Identity()

    def forward(self, x, context = None, mask = None, attn_mask=None, print = False):
        
        h = self.heads

        q = self.to_q(x)
        
        context = default(context, x)
        k, v = self.to_kv(context).chunk(2, dim = -1)
            
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> (b h) n d', h = h), (q, k, v))
        sim = einsum('b i d, b j d -> b i j', q, k) * self.scale

        if exists(mask):
            mask = rearrange(mask, 'b ... -> b (...)')
            max_neg_value = -torch.finfo(sim.dtype).max
            mask = repeat(mask, 'b j -> (b h) () j', h = h)
            sim.masked_fill_(~mask, max_neg_value)

        if exists(attn_mask):
            # attn_mask = rearrange(attn_mask, 'b i j -> b 1 i j')
            attn_mask = repeat(attn_mask, 'i j -> (b h) i j', b=x.shape[0], h = h)
            sim.masked_fill_(~attn_mask, -torch.finfo(sim.dtype).max)
            

        # attention, what we cannot get enough of
        attn = sim.softmax(dim = -1)

        out = einsum('b i j, b j d -> b i d', attn, v)
        out = rearrange(out, '(b h) n d -> b n (h d)', h = h)
            
        return self.drop_path(self.to_out(out))


class PointEmbed(nn.Module):
    def __init__(self, hidden_dim=48, dim=128):
        super().__init__()

        assert hidden_dim % 4 == 0

        self.embedding_dim = hidden_dim
        e = torch.pow(2, torch.arange(self.embedding_dim // 4)).float() * np.pi
        e = torch.stack([
            torch.cat([e, torch.zeros(self.embedding_dim // 4)]),
            torch.cat([torch.zeros(self.embedding_dim // 4), e])
        ])
        self.register_buffer('basis', e)  # 2 x 16

        self.mlp = nn.Linear(self.embedding_dim+2, dim)

    @staticmethod
    def embed(input, basis):
        projections = torch.einsum(
            'bnd,de->bne', input, basis)
        embeddings = torch.cat([projections.sin(), projections.cos()], dim=2)
        return embeddings
    
    def forward(self, input):
        # input: B x N x 3
        embed = self.mlp(torch.cat([self.embed(input, self.basis), input], dim=2)) # B x N x C
        return embed


class FourierEmbedding(nn.Module):
    def __init__(self, num_channels, nfreq=256):
        super().__init__()
        dim = num_channels
        self.mlp = nn.Sequential(nn.Linear(nfreq, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.nfreq = nfreq

        nn.init.normal_(self.mlp[0].weight, std=0.02)
        nn.init.normal_(self.mlp[2].weight, std=0.02)

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half_dim = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half_dim, dtype=torch.float32)
            / half_dim
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def forward(self, t):
        t = t*1000
        t_freq = self.timestep_embedding(t, self.nfreq)
        t_emb = self.mlp(t_freq)
        return t_emb


class Network_FM(nn.Module):
    """Functional Diffusion style network (Zhang & Wonka): cascaded cross-/self-attention between the context
    (points + values) and a learnable latent, decoded at arbitrary query points.

    prediction = "x1": the output is the x1-prediction; "u": the output is the velocity.
    If `log_dir` is set, the batch-averaged spatial variance of the output and the loss are appended to
    text files at every step (Fig. 6).
    """
    def __init__(
        self,
        *,
        dim=512,
        depth=4,
        heads=8, 
        dim_head=64,
        function_dim=1,
        all_catogary_num = 10,
        prediction="x1",
        log_dir=None,
    ):
        super().__init__()
        assert prediction in ("x1", "u")
        self.prediction = prediction
        self.log_dir = log_dir

        heads = dim // dim_head
            
        self.map_noise = FourierEmbedding(num_channels=dim)

        self.layers = nn.ModuleList([])
        
        get_latent_attn = lambda: PreNorm(dim, Attention(dim, dim, heads = heads, dim_head = dim_head), context_dim = dim)
        get_latent_ff = lambda: PreNorm(dim, FeedForward(dim))
        get_latent_attn, get_latent_ff = map(cache_fn, (get_latent_attn, get_latent_ff))

        self.depth = depth

        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, dim, heads = heads, dim_head = dim_head), context_dim = dim),
                PreNorm(dim, FeedForward(dim)),
                nn.ModuleList([
                    nn.ModuleList([
                        PreNorm(dim, Attention(dim, heads = heads, dim_head = dim_head), modulated=True),
                        PreNorm(dim, FeedForward(dim), modulated=True),
                    ]) for _ in range(1)
                ])
            ]))


        self.cross_attend_blocks = nn.ModuleList([
            PreNorm(dim, Attention(dim, dim, heads = 1, dim_head = dim), context_dim = dim),
            None
        ])        
        
        self.to_output = PreNorm(dim, nn.Linear(dim, 1), modulated=True)


        self.latent = nn.Embedding(512, dim)

        self.point_embed = PointEmbed(dim=dim)

        self.value_embed = nn.Linear(function_dim, dim)

        self.cond_token = nn.Embedding(1, dim)

        self.condition = nn.Embedding(all_catogary_num, dim)
    
    def forward_features(self, context_points, context_values, t_embeddings, cond):
        # context_points: b n 2
        # context_values: b n 1
        # alpha: b

        context = self.point_embed(context_points) + self.value_embed(context_values)#.squeeze(-1))

        context = torch.split(context, context.shape[1]//self.depth, dim=1)
                
        x = repeat(self.latent.weight, 'n c -> b n c', b=t_embeddings.shape[0])
                
        for i, (cross_attn, cross_ff, layers) in enumerate(self.layers):
            
            if cond is None:
                c = context[i]
            else:
                c = torch.cat([context[i], cond + self.cond_token.weight[None]], dim=1)
            
            x = cross_attn(x, context=c) + x
            x = cross_ff(x) + x


            for self_attn, self_ff in layers:
                x = self_attn(x, label=t_embeddings) + x
                x = self_ff(x, label=t_embeddings) + x
        return x
    
    def decode(self, queries, x, t_embeddings):
        queries = self.point_embed(queries)

        ####
        cross_attn, cross_ff = self.cross_attend_blocks
                
        o = cross_attn(queries, context = x, mask = None, print = True)# + queries_embeddings
        o = self.to_output(o, label=t_embeddings)#.squeeze(-1)
        return o
                
    def _log(self, name, value):
        if self.log_dir is not None:
            with open(os.path.join(self.log_dir, f"{name}_{self.prediction}.txt"), "a") as f:
                f.write(f"{value:.6f}\n")

    def real_forward(self, context_points, context_values, query_points, t, cond):
        t_embeddings = self.map_noise(t)[:, None]
        x = self.forward_features(context_points, context_values, t_embeddings, cond)
        pred = self.decode(query_points, x,t_embeddings)
        self._log("variance", mean_variance(pred).item())
        return pred

    @torch.no_grad()
    def init(self, x_i, grid, queries, blocks=1):
        # noise function: bilinear interpolation of white noise on a coarse grid
        # grid: (B,1,H,W), queries: (B,N,2) in [-1,1]
        return F.grid_sample(grid, queries[:, :, None, :], align_corners=False) \
                .squeeze(-1).squeeze(1)

    def forward(
            self,context_points, context_values, query_points, query_values, categories ,k
        ):

        B, _, _, device = *context_points.shape, context_points.device

        cond = self.condition(categories)[:, None]

        M = 500
        x_i = torch.rand(B, M, 2).to(device) * 2 - 1

        s_i = torch.randn(B, 1, 28, 28).to(device)

        t = torch.rand([query_points.shape[0]], device=query_points.device)
        x0 = self.init(x_i, s_i, context_points, blocks=4096)
        f_t = t[:, None] * context_values + (1-t[:, None]) * x0

        d = self.real_forward(context_points, f_t[:, :, None] , query_points, t, cond).squeeze(-1)

        if self.prediction == "x1":
            loss_recon = (d - query_values)**2
        else:
            u =  context_values - x0
            loss_recon = (1-t[:,None])**2*(d - u)**2

        loss = loss_recon
        loss = torch.sum(loss) / d.shape[0]
        self._log("loss", loss.item())
        return loss
