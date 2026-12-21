"""Datasets of the real-world functional generation experiments (Sec. 4.1).

Each loader returns a dict with
  loader : DataLoader over normalised functions [B, 1, *dims]
  scale, shift : generated functions are mapped back by  f * scale + shift
  reference : the un-normalised functions used for the ground-truth statistics
"""
import numpy as np
import pandas as pd
import scipy.io
import h5py
import torch


def load_aemet(path, batch_size=73 * 4, n_repeat=50):
    data_raw = pd.read_csv(path, index_col=0)
    data = torch.tensor(data_raw.values).squeeze().unsqueeze(1)
    min_data = torch.min(data)
    max_data = torch.max(data)
    rescaled_data = 6 * (data - min_data) / (max_data - min_data) - 3
    rescaled_data_repeated = rescaled_data.repeat(n_repeat, 1, 1)

    scale = (max_data - min_data) / 6
    shift = 3 * scale + min_data
    repeat_data = data.repeat(n_repeat, 1, 1)

    loader = torch.utils.data.DataLoader(rescaled_data_repeated, batch_size=batch_size, shuffle=True, drop_last=True)
    return dict(loader=loader, scale=scale, shift=shift, reference=repeat_data.squeeze(1))


def load_genes(path, batch_size=16):
    full_data = torch.load(path).double()
    centered_loggen = full_data.log10() - full_data.log10().mean(1).unsqueeze(-1)
    expr_genes = centered_loggen[(centered_loggen.std(1) > .3), :]
    loader = torch.utils.data.DataLoader(
        expr_genes.unsqueeze(1), batch_size=batch_size, shuffle=True,
        num_workers=2, pin_memory=True, drop_last=True)
    return dict(loader=loader, scale=1.0, shift=0.0, reference=expr_genes)


def load_economy(path, batch_size=16 * 4, n_repeat=10, normalize_rows=True):
    """Population (econ1), GDP per capita (econ2) and labor force (econ3) series.

    `normalize_rows` divides every series by its mean (used for population and labor force)."""
    econ = torch.load(path).float()
    econ = econ[~torch.any(econ.isnan(), dim=1)]
    if normalize_rows:
        econ = econ / torch.mean(econ, dim=1).unsqueeze(-1)
    dmax = torch.max(econ)
    dmin = torch.min(econ)
    scaled = -1 + 2 * (econ - dmin) / (dmax - dmin)
    scaled_repeat = scaled.repeat(n_repeat, 1)
    loader = torch.utils.data.DataLoader(
        scaled_repeat.unsqueeze(1), batch_size=batch_size, shuffle=True,
        num_workers=1, pin_memory=True, drop_last=True)
    scale = (dmax - dmin) / 2
    shift = scale + dmin
    return dict(loader=loader, scale=scale, shift=shift, reference=econ)


def read_mat_field(path, field):
    try:
        x = scipy.io.loadmat(path)[field]
    except Exception:
        x = h5py.File(path)[field][()]
        x = np.transpose(x, axes=range(len(x.shape) - 1, -1, -1))
    return torch.from_numpy(x.astype(np.float32))


def load_navier_stokes(path, ntr=20000, nte=5000, batch_size=128, shuffle=True):
    """2D Navier-Stokes vorticity fields of Li et al. (ns_V1e-3_N5000_T50.mat): (5000, 64, 64, 50)."""
    u = read_mat_field(path, 'u')
    u = u.permute(0, -1, 1, 2).reshape(-1, 64, 64).unsqueeze(1)  # (250k, 1, 64, 64)
    if shuffle:
        u = u[torch.randperm(u.shape[0])]
    u_tr, u_te = u[:ntr], u[ntr:ntr + nte]
    loader = torch.utils.data.DataLoader(u_tr, batch_size=batch_size, shuffle=True)
    return dict(loader=loader, scale=1.0, shift=0.0, reference=u_te)


def load_dataset(cfg):
    name = cfg["name"]
    kwargs = {k: v for k, v in cfg.items() if k not in ("name", "path")}
    if name == "aemet":
        return load_aemet(cfg["path"], **kwargs)
    if name == "genes":
        return load_genes(cfg["path"], **kwargs)
    if name == "economy":
        return load_economy(cfg["path"], **kwargs)
    if name == "navier_stokes":
        return load_navier_stokes(cfg["path"], **kwargs)
    raise ValueError(f"unknown dataset {name}")
