"""Training / evaluation of the FNO experiments: 1D statistical datasets (Table 1) and 2D Navier-Stokes (Table 2)."""
import os

import numpy as np
import torch

from .data import load_dataset
from .ema import EMA
from .fno import FNOMap
from .losses import compute_statistics
from .meanflow import FunctionalMeanFlow

STAT_KEYS = ("mean", "var", "skew", "kurt", "autocorr", "autocorr_var0")


def make_lr_lambda(decay_step_size, decay_gamma):
    def lr_lambda(epoch):
        return decay_gamma ** (epoch // decay_step_size)
    return lr_lambda


def build(cfg, device):
    m = cfg["model"]
    model = FNOMap(m["modes"], vis_channels=1, hidden_channels=m["hidden_channels"],
                   proj_channels=m["proj_channels"], x_dim=m.get("x_dim", 1), t_scaling=1000).to(device)
    ema = EMA(model, decay=cfg["train"].get("ema_decay", 0.999)).to(device)
    o = cfg["optim"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(o["lr"]), weight_decay=float(o["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=make_lr_lambda(o["decay_step_size"], float(o["decay_gamma"])))
    fm = FunctionalMeanFlow(
        model, ema, prediction=cfg["method"],
        kernel_length=cfg["prior"]["kernel_length"], kernel_variance=cfg["prior"]["kernel_variance"], device=device,
        time_dist=tuple(cfg["time"]["dist"]), flow_ratio=cfg["time"]["flow_ratio"], gamma=cfg["loss"]["gamma"])
    return model, ema, optimizer, scheduler, fm


def curve_evaluator(data, n_gen_samples, device):
    """MSE between pointwise statistics of generated and real curves (protocol of Functional Flow Matching)."""
    ref = compute_statistics(data["reference"])
    ref = {k: v.to(device) for k, v in ref.items()}
    scale, shift = data["scale"], data["shift"]

    def evaluate(fm, epoch):
        out = fm.sample(fm.model, dims=fm.train_dims, n_channels=fm.n_channels, n_samples=n_gen_samples)
        out = out * scale + shift
        stat = compute_statistics(out.squeeze(1))
        return torch.stack([torch.mean((stat[k] - ref[k]) ** 2) for k in STAT_KEYS], dim=-1)
    return evaluate


def field_evaluator(data, n_gen_samples, device, eval_epochs, gen_batch=500):
    """Density / spectrum MSE on Navier-Stokes fields, computed at the epochs listed in `eval_epochs`."""
    from .ns_metrics import density_mse, spectra_mse
    real = data["reference"][:n_gen_samples].squeeze(1).cpu()

    def evaluate(fm, epoch):
        if epoch not in eval_epochs:
            return torch.full((2,), float("nan"))
        gen = torch.cat([
            fm.sample(fm.model, dims=fm.train_dims, n_channels=fm.n_channels,
                      n_samples=min(gen_batch, n_gen_samples - i)).cpu()
            for i in range(0, n_gen_samples, gen_batch)]).squeeze(1)
        return torch.tensor([float(density_mse(real, gen)), float(spectra_mse(real, gen))])
    return evaluate


def run(cfg, output_dir):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(output_dir, exist_ok=True)
    tr = cfg["train"]
    is_field = cfg["data"]["name"] == "navier_stokes"
    if is_field:   # the train / test split is drawn once, before the per-seed loop
        torch.manual_seed(tr.get("split_seed", 0))
    data = load_dataset(cfg["data"])

    stats_list = []
    for seed in tr["seeds"]:
        seed_dir = os.path.join(output_dir, f"seed_{seed}")
        os.makedirs(seed_dir, exist_ok=True)
        stats_file = os.path.join(seed_dir, "stats.csv")
        if os.path.exists(stats_file):   # seed already finished
            stats_list.append(np.loadtxt(stats_file, delimiter=",", ndmin=2))
            continue

        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        model, ema, optimizer, scheduler, fm = build(cfg, device)
        if is_field:
            evaluate = field_evaluator(data, tr["n_gen_samples"], device, set(cfg["report_epochs"]))
        else:
            evaluate = curve_evaluator(data, tr["n_gen_samples"], device)
        stats = fm.train(data["loader"], optimizer, epochs=tr["epochs"], scheduler=scheduler, save_path=seed_dir,
                         evaluate=evaluate, plot_every=tr.get("plot_every", 0),
                         save_checkpoint=tr.get("save_checkpoint", False),
                         checkpoint_every=tr.get("checkpoint_every", 0))
        stats = stats.numpy()
        np.savetxt(stats_file, stats, delimiter=",")
        print(f"seed {seed} finished", flush=True)
        stats_list.append(stats)

    arr = np.stack(stats_list, axis=0)         # (seeds, epochs, metrics)
    mean_ele = arr.mean(axis=0)
    std_ele = arr.std(axis=0)                  # SD over seeds (ddof=0)
    cols = []
    for j in range(mean_ele.shape[1]):
        cols.append(mean_ele[:, j])
        cols.append(std_ele[:, j])
    np.savetxt(os.path.join(output_dir, "stats.csv"), np.column_stack(cols), delimiter=",")
    report(cfg, output_dir)


def report(cfg, output_dir):
    """Prints mean (SD over seeds) of every metric at the reporting epochs."""
    out = np.loadtxt(os.path.join(output_dir, "stats.csv"), delimiter=",", ndmin=2)
    if cfg["data"]["name"] == "navier_stokes":
        cols = [("density", 0), ("spectrum", 1)]
    else:   # one autocorrelation column is reported (`autocorr_column` in the config)
        auto = cfg.get("autocorr_column", "autocorr")
        cols = [(n, STAT_KEYS.index(n)) for n in ("mean", "var", "skew", "kurt", auto)]
    for ep in cfg["report_epochs"]:
        row = out[ep - 1]
        txt = "  ".join(f"{n} {row[2 * i]:.1e} ({row[2 * i + 1]:.1e})" for n, i in cols)
        print(f"[{cfg['name']} | {cfg['method']}-prediction | epoch {ep} | {len(cfg['train']['seeds'])} seeds] {txt}")
