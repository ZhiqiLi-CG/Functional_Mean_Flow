"""Time-conditioned FNO for Functional Mean Flow.

Same architecture as the FNO of Functional Flow Matching (Kerrigan et al.), built on
the `neuralop` package, with two time inputs (t, r) concatenated as extra channels.
"""
import torch
from neuralop.models import FNO as _FNO

from .shapes import t_allhot


class FNOMap(torch.nn.Module):
    def __init__(self, modes, vis_channels, hidden_channels, proj_channels, x_dim=1, t_scaling=1000):
        """
        modes: number of Fourier modes per spatial dimension
        vis_channels: number of channels of the function values
        hidden_channels: FNO width
        proj_channels: width of the FNO projection layer
        x_dim: dimension of the function domain (1 for curves, 2 for fields)
        t_scaling: the times are divided by this factor before being fed to the network
        """
        super(FNOMap, self).__init__()
        self.t_scaling = t_scaling

        n_modes = (modes, ) * x_dim
        in_channels = vis_channels + x_dim + 2  # values + position embedding + (t, r)

        self.model = _FNO(n_modes=n_modes,
                          hidden_channels=hidden_channels, projection_channels=proj_channels,
                          in_channels=in_channels, out_channels=vis_channels)

    def forward(self, t, r, u):
        # u: (batch_size, channels, *dims); t, r: scalar or (batch_size,)
        t = t / self.t_scaling
        r = r / self.t_scaling

        batch_size = u.shape[0]
        dims = u.shape[2:]

        if t.dim() == 0 or t.numel() == 1:
            t = torch.ones(u.shape[0], device=t.device) * t
        if r.dim() == 0 or r.numel() == 1:
            r = torch.ones(u.shape[0], device=r.device) * r

        assert t.dim() == 1 and t.shape[0] == u.shape[0]
        assert r.dim() == 1 and r.shape[0] == u.shape[0]

        t = t_allhot(t, u.shape)
        r = t_allhot(r, u.shape)
        posn_emb = make_posn_embed(batch_size, dims).to(u.device)
        u = torch.cat((u, posn_emb, t, r), dim=1).float()

        return self.model(u)


def make_posn_embed(batch_size, dims):
    """Coordinates in [0, 1] as channels: (B, 1, L) in 1D, (B, 2, H, W) in 2D."""
    if len(dims) == 1:
        emb = torch.linspace(0, 1, dims[0])
        emb = emb.unsqueeze(0).repeat(batch_size, 1, 1)
    elif len(dims) == 2:
        x1 = torch.linspace(0, 1, dims[1]).repeat(dims[0], 1).unsqueeze(0)
        x2 = torch.linspace(0, 1, dims[0]).repeat(dims[1], 1).T.unsqueeze(0)
        emb = torch.cat((x1, x2), dim=0)
        emb = emb.unsqueeze(0).repeat(batch_size, 1, 1, 1)
    else:
        raise NotImplementedError
    return emb
