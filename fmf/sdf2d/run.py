"""MNIST SDF experiment: u- vs x1-prediction on the Functional Diffusion architecture (Fig. 6, Fig. 10)."""
import os

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, set_seed

from .dataset import online_make_dataloader
from .ema import EMA
from .flow_matching import FlowMatching
from .network import Network_FM


def cycle(iterable):
    while True:
        for i in iterable:
            yield i


def build_model(cfg, n_categories, log_dir=None):
    return Network_FM(depth=cfg["model"]["depth"], dim=cfg["model"]["dim"], all_catogary_num=n_categories,
                      prediction=cfg["method"], log_dir=log_dir)


def run(cfg, output_dir):
    tr, o = cfg["train"], cfg["optim"]
    loss_acc_step = 1
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
    accelerator = Accelerator(gradient_accumulation_steps=loss_acc_step,
                              mixed_precision=tr.get("mixed_precision", "fp16"), kwargs_handlers=[ddp_kwargs])

    dataloader, dataset_train = online_make_dataloader(
        cfg["data"]["path"], batch_size=tr["batch_size"], shuffle=True, num_workers=tr.get("num_workers", 4),
        n_points=cfg["data"]["n_points"], m_points=cfg["data"]["m_points"], drop_last=True, sample_mode_n="random")
    all_category = dataset_train.all_category

    torch.manual_seed(tr["seed"])
    set_seed(tr["seed"], device_specific=True)
    model = build_model(cfg, len(all_category), log_dir=output_dir)
    lr = float(o["lr"])
    optimizer = torch.optim.AdamW(
        [{"params": model.parameters(), "lr": lr, "initial_lr": lr}],
        betas=(0.9, 0.999), weight_decay=float(o.get("weight_decay", 0)))
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
    model, optimizer, scheduler, dataloader = accelerator.prepare(model, optimizer, scheduler, dataloader)
    ema = EMA(model, decay=tr.get("ema_decay", 0.9999))

    start_step = 0
    ckpt = os.path.join(output_dir, "latest.pt")
    if os.path.exists(ckpt):   # resume
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        accelerator.unwrap_model(model).load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        ema.load_state_dict(state["ema_state_dict"])
        start_step = state["epoch"]
        print(f"resumed from step {start_step}")

    wrapper = FlowMatching(model, ema, accelerator, all_category, n_points=cfg["data"]["n_points"],
                           loss_acc_step=loss_acc_step, device=accelerator.device)
    wrapper.train(cycle(dataloader), optimizer, steps=tr["steps"], scheduler=scheduler,
                  save_int=tr["save_every"], output_obj_int=tr["sample_every"], save_path=output_dir,
                  start_step=start_step, sample_steps=cfg["sampling"]["steps"])
