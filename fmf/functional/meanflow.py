"""Functional Mean Flow on gridded functions (u-prediction and x1-prediction), Algorithm 1 / 2."""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .gp import GPPrior
from .losses import stopgrad, adaptive_l2_loss
from .shapes import make_grid, t_allhot, reshape_for_batchwise


def plot_loss_curve(losses, save_path):
    fig, ax = plt.subplots()
    ax.semilogy(losses, label='tr')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper right')
    plt.savefig(save_path)
    plt.close(fig)


class FunctionalMeanFlow:
    """prediction = "u": the network is the mean velocity u_{t->r};
    prediction = "x1": the network is the x1-prediction \hat f_{1,t->r}."""

    def __init__(self, model, ema, prediction="u", kernel_length=0.001, kernel_variance=1.0, device='cpu',
                 time_dist=('lognorm', -0.4, 1.0), flow_ratio=0.25, gamma=0.75):
        assert prediction in ("u", "x1")
        self.model = model
        self.ema = ema
        self.prediction = prediction
        self.device = device
        self.gp = GPPrior(lengthscale=kernel_length, var=kernel_variance, device=device)
        self.time_dist = time_dist
        self.jvp_fn = torch.func.jvp
        self.flow_ratio = flow_ratio
        self.gamma = gamma

    def simulate(self, t, x_data):
        # x_data: [batch_size, n_channels, *dims]; returns g ~ mu_t^f and the noise function f_0
        batch_size = x_data.shape[0]
        n_channels = x_data.shape[1]
        dims = x_data.shape[2:]
        n_dims = len(dims)
        query_points = make_grid(dims)
        noise = self.gp.sample(query_points, dims, n_samples=batch_size, n_channels=n_channels)
        t = reshape_for_batchwise(t, 1 + n_dims)
        samples = t * x_data + (1 - t) * noise
        assert samples.shape == x_data.shape
        return samples, noise

    def sample_t_r(self, batch_size, device):
        if self.time_dist[0] == 'uniform':
            samples = np.random.rand(batch_size, 2).astype(np.float32)
        elif self.time_dist[0] == 'lognorm':
            mu, sigma = self.time_dist[-2], self.time_dist[-1]
            normal_samples = np.random.randn(batch_size, 2).astype(np.float32) * sigma + mu
            samples = 1 - 1 / (1 + np.exp(-normal_samples))

        t_np = np.minimum(samples[:, 0], samples[:, 1])
        r_np = np.maximum(samples[:, 0], samples[:, 1])

        num_selected = int(self.flow_ratio * batch_size)
        indices = np.random.permutation(batch_size)[:num_selected]
        r_np[indices] = t_np[indices]

        t = torch.tensor(t_np, device=device)
        r = torch.tensor(r_np, device=device)
        if self.prediction == "x1":
            r = r * 0.99   # keeps 1 / (1 - r) bounded
        return t, r

    def loss(self, batch):
        """Returns (adaptive loss, plain MSE of the regression error) for one batch."""
        model = self.model
        device = self.device
        batch_size = batch.shape[0]

        t, r = self.sample_t_r(batch_size, device)
        x_noisy, x0_noisy = self.simulate(t, batch)
        x_noisy = x_noisy.to(device)

        if self.prediction == "u":
            target = (batch - x0_noisy).to(device)
            tangents = (torch.ones_like(t), torch.zeros_like(r), target)
        else:
            target = batch.to(device)
            tangents = (1 - t, torch.zeros_like(r), target - x_noisy)

        _t = t_allhot(t, target.shape)
        _r = t_allhot(r, target.shape)
        model_out, dudt = self.jvp_fn(lambda t, r, z: model(t, r, z), (t, r, x_noisy), tangents)
        if self.prediction == "u":
            u_tgt = target + (_r - _t) * dudt
        else:
            u_tgt = target + (_r - _t) / (1 - _r) * dudt

        loss = adaptive_l2_loss(model_out - stopgrad(u_tgt), gamma=self.gamma)
        error = torch.mean((model_out - stopgrad(u_tgt))**2)
        return loss, error

    def train(self, train_loader, optimizer, epochs, scheduler=None, save_path=None,
              evaluate=None, plot_every=0, save_checkpoint=False, checkpoint_every=0):
        """evaluate(samples_fn, epoch) -> 1D tensor of metrics, called after every epoch with the EMA weights.

        With `checkpoint_every` > 0 the full training state (weights, EMA, optimizer, random generators,
        metrics so far) is written to <save_path>/state.pt every that many epochs and picked up again when
        the same run is restarted."""
        tr_losses, te_losses = [], []
        model = self.model
        device = self.device

        first = True
        stat_list = []
        start_ep = 1
        state_file = os.path.join(save_path, 'state.pt') if (save_path is not None and checkpoint_every) else None
        if state_file is not None and os.path.exists(state_file):
            state = torch.load(state_file, map_location=device, weights_only=False)
            # neuralop adds a non-tensor "_metadata" entry to its state dicts
            tensors = lambda sd: {k: v for k, v in sd.items() if not k.endswith('_metadata')}
            model.load_state_dict(tensors(state['model_state_dict']))
            self.ema.load_state_dict(tensors(state['ema_state_dict']))
            optimizer.load_state_dict(state['optimizer_state_dict'])
            if scheduler:
                scheduler.load_state_dict(state['scheduler_state_dict'])
            tr_losses, te_losses = state['tr_losses'], state['te_losses']
            stat_list = [s.cpu() for s in state['stat_list']]
            torch.set_rng_state(state['torch_rng'].cpu())
            np.random.set_state(state['numpy_rng'])
            if torch.cuda.is_available() and state['cuda_rng'] is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
            start_ep = state['epoch'] + 1
            print(f'resumed after epoch {state["epoch"]}', flush=True)
        for ep in range(start_ep, epochs + 1):
            t0 = time.time()
            model.train()
            tr_loss, te_loss, n_loss = 0.0, 0.0, 0.0

            for batch in train_loader:
                batch = batch.to(device)
                if first:
                    self.n_channels = batch.shape[1]
                    self.train_dims = batch.shape[2:]
                    first = False

                loss, error = self.loss(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                self.ema.update_ema()
                optimizer.zero_grad()

                tr_loss += loss.item()
                te_loss += error.item()
                n_loss += 1
            if scheduler:
                scheduler.step()
            tr_loss /= n_loss
            te_loss /= n_loss
            tr_losses.append(tr_loss)
            te_losses.append(te_loss)
            print(f'epoch {ep}/{epochs} | lr {optimizer.param_groups[0]["lr"]:.6g} | loss {tr_loss:.6f} | '
                  f'mse {te_loss:.6f} | {time.time() - t0:.2f} (s)', flush=True)

            if evaluate is not None:
                self.ema.train(False)   # EMA weights -> model
                stat_row = evaluate(self, ep)
                self.ema.train(True)    # restore
                stat_list.append(stat_row.detach().cpu().reshape(1, -1))
                print("  metrics:", " ".join(f"{v:.4e}" for v in stat_row.tolist()), flush=True)

            if save_path is not None and plot_every and ep % plot_every == 0:
                plot_loss_curve(tr_losses, os.path.join(save_path, 'loss.pdf'))
                plot_loss_curve(te_losses, os.path.join(save_path, 'loss_mse.pdf'))
            if state_file is not None and ep % checkpoint_every == 0:
                torch.save({'model_state_dict': model.state_dict(), 'ema_state_dict': self.ema.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                            'tr_losses': tr_losses, 'te_losses': te_losses, 'stat_list': stat_list,
                            'torch_rng': torch.get_rng_state(), 'numpy_rng': np.random.get_state(),
                            'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                            'epoch': ep}, state_file + '.tmp')
                os.replace(state_file + '.tmp', state_file)
        if save_checkpoint and save_path is not None:
            torch.save({'model_state_dict': model.state_dict(), 'ema_state_dict': self.ema.state_dict(),
                        'epoch': epochs}, os.path.join(save_path, 'final.pt'))
        return torch.cat(stat_list, dim=0) if stat_list else None

    @torch.no_grad()
    def sample(self, model, dims, n_channels=1, n_samples=1):
        """One-step generation (Algorithm 2)."""
        model.eval()
        grid = make_grid(dims)
        x0 = self.gp.sample(grid, dims, n_samples=n_samples, n_channels=n_channels)
        one = torch.tensor(1.0, device=self.device)
        zero = torch.tensor(0.0, device=self.device)
        if self.prediction == "u":
            return model(zero, one, x0) + x0
        return model(zero, one, x0)
