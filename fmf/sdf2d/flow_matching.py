"""Training / sampling loop of the 2D SDF experiment (Sec. 4.3, Appendix E.1).

This is the t = r limit of Functional Mean Flow (flow matching) on the Functional Diffusion architecture,
with either the x1-prediction or the u-prediction parameterisation.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm, trange


class FlowMatching:
    def __init__(self, model, ema, accelerator, all_category, n_points, loss_acc_step=1, device='cpu'):
        self.model = model
        self.ema = ema
        self.accelerator = accelerator
        self.all_category = all_category
        self.loss_acc_step = loss_acc_step
        self.device = device
        self.M = n_points

    @torch.no_grad()
    def init(self, x_i, grid, queries):
        # grid: (B,1,H,W), queries: (B,N,2) in [-1,1]
        return F.grid_sample(grid, queries[:, :, None, :], align_corners=False) \
                .squeeze(-1).squeeze(1)

    def train(self, train_loader, optimizer, steps, scheduler=None, save_int=500, output_obj_int=500,
              save_path=None, start_step=0, sample_steps=64):
        accelerator = self.accelerator
        model = self.model
        device = self.device
        ii = start_step

        sample_B = len(self.all_category)
        sample_categories = torch.tensor(self.all_category, dtype=torch.long, device=device)
        sample_query_points = self.query_grid(sample_B)

        log_file = os.path.join(save_path, "training_log.txt")
        with tqdm(range(start_step, steps), dynamic_ncols=True, mininterval=30) as pbar:
            pbar.set_description("Training")
            for step in pbar:
                ii += 1
                batch = next(train_loader)
                model.train()
                # naming convention: the network input is built from batch["query_*"] and the
                # regression target is evaluated at batch["context_*"] (both are random samples of the same SDF)
                query_points, query_values, context_points, context_values, categories = (
                    batch["context_points"],
                    batch["context_values"],
                    batch["query_points"],
                    batch["query_values"],
                    batch["label"]
                )
                query_points = query_points.to(device, non_blocking=True)
                query_values = query_values.to(device, non_blocking=True)
                context_points = context_points.to(device, non_blocking=True)
                context_values = context_values.to(device, non_blocking=True)
                categories = categories.to(device, non_blocking=True)
                loss = model(
                    context_points, context_values, query_points, query_values, categories, step
                )
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        model.parameters(),
                        max_norm=1.0
                    )
                    optimizer.step()
                    self.ema.update_ema()
                    optimizer.zero_grad()
                    if scheduler: scheduler.step()
                if accelerator.is_main_process:
                    with open(log_file, "a") as f:
                        f.write(f"{step} {optimizer.param_groups[0]['lr']} {loss.item():.6f}\n")
                accelerator.wait_for_everyone()
                if ii % (save_int * self.loss_acc_step) == 0:
                    if accelerator.is_main_process:
                        unwrapped_model = accelerator.unwrap_model(model)
                        save_dict = {
                            'model_state_dict': unwrapped_model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                            'epoch': ii,
                            'ema_state_dict': self.ema.state_dict(),
                        }
                        torch.save(save_dict, os.path.join(save_path, 'latest.pt'))
                        if ii % (output_obj_int * self.loss_acc_step) == 0:
                            obj_dir = os.path.join(save_path, f"sample_no_ema_{ii}")
                            ema_obj_dir = os.path.join(save_path, f"sample_ema_{ii}")
                            os.makedirs(obj_dir, exist_ok=True)
                            os.makedirs(ema_obj_dir, exist_ok=True)
                            with torch.no_grad():
                                sample_query_sdf = self.sample(unwrapped_model, sample_categories, sample_query_points, n_steps=sample_steps)
                                self.visualize_query_sdf(sample_query_points, sample_query_sdf, prefix=f"step_{ii}", out_dir=obj_dir)

                            self.ema.train(False)
                            unwrapped_model = accelerator.unwrap_model(model)
                            with torch.no_grad():
                                sample_query_sdf = self.sample(unwrapped_model, sample_categories, sample_query_points, n_steps=sample_steps)
                                self.visualize_query_sdf(sample_query_points, sample_query_sdf, prefix=f"step_{ii}", out_dir=ema_obj_dir)
                            self.ema.train(True)
                    accelerator.wait_for_everyone()

    def query_grid(self, B, sample_res=50):
        x = torch.linspace(-1, 1, sample_res)
        y = torch.linspace(-1, 1, sample_res)
        X, Y = torch.meshgrid(x, y, indexing="ij")
        coords = torch.stack([X, Y], dim=-1).reshape(-1, 2)
        return coords.unsqueeze(0).expand(B, -1, -1).to(self.device)

    @torch.no_grad()
    def sample(self, model, categories, query_points, n_steps=64):
        """Euler integration of the flow on the context points, then decoding at the query points."""
        model.eval()
        B, device = query_points.shape[0], query_points.device
        t_steps = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
        context_points = torch.rand(B, self.M, 2, device=device) * 2 - 1
        x_i = torch.rand(B, self.M, 2).to(device) * 2 - 1
        s_i = torch.randn(B, 1, 28, 28).to(device)
        context_sdf = self.init(x_i, s_i, context_points)
        if model.prediction == "x1":
            for i in trange(n_steps, desc="Sampling", disable=True):
                t_embeddings = model.map_noise(t_steps[i].expand(B))[:, None]
                cond = model.condition(categories)[:, None]
                x = model.forward_features(context_points, context_sdf[:, :, None], t_embeddings ,cond )
                context_d = model.decode(context_points, x, t_embeddings).squeeze(-1)
                context_sdf = context_sdf + (context_d - context_sdf) * (t_steps[i+1]-t_steps[i])/(1-t_steps[i])
            query_d = model.decode(query_points, x, t_embeddings).squeeze(-1)
            return query_d
        query_sdf = self.init(x_i, s_i, query_points)
        for i in trange(n_steps, desc="Sampling", disable=True):
            t_embeddings = model.map_noise(t_steps[i].expand(B))[:, None]
            cond = model.condition(categories)[:, None]
            x = model.forward_features(context_points, context_sdf[:, :, None], t_embeddings ,cond )
            context_d = model.decode(context_points, x, t_embeddings).squeeze(-1)
            context_sdf = context_sdf + context_d * (t_steps[i+1]-t_steps[i])
            query_d = model.decode(query_points, x, t_embeddings).squeeze(-1)
            query_sdf = query_sdf + query_d * (t_steps[i+1]-t_steps[i])
        return query_sdf

    def visualize_query_sdf(self, sample_query_points, sample_query_sdf, prefix="output", out_dir=""):
        """Saves, per sample, the SDF as an image and its zero sub-level set as a binary image (Fig. 10)."""
        B, N, _ = sample_query_points.shape
        res = int(np.sqrt(N))
        query_sdf = sample_query_sdf.float().reshape(B, res, res)
        for i in range(B):
            sdf_img = query_sdf[i].cpu().numpy()
            plt.figure(figsize=(5, 5))
            im = plt.imshow(sdf_img.T, origin="lower", extent=[-1, 1, -1, 1], cmap="seismic")
            plt.colorbar(im, label="SDF value")
            plt.savefig(os.path.join(out_dir, f"{prefix}_sdf_{i:04d}.png"), dpi=100, bbox_inches="tight")
            plt.close()
            bw_img = (sdf_img < 0).astype(np.uint8) * 255
            plt.imsave(os.path.join(out_dir, f"{prefix}_bw_{i:04d}.png"), bw_img, cmap="gray", vmin=0, vmax=255)
