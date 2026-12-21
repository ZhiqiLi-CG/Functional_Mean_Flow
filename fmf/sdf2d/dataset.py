"""MNIST signed-distance fields sampled at random points (context and query sets drawn on the fly)."""
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ========== helpers ==========
def generate_coords(sample_mode, count, H, W, device="cpu"):
    if sample_mode == "random":
        coords = torch.rand(count, 2, device=device) * 2 - 1
    elif sample_mode == "stratified":
        side = int(np.ceil(np.sqrt(count)))
        xs = torch.linspace(-1, 1, side + 1, device=device)
        ys = torch.linspace(-1, 1, side + 1, device=device)
        cells = []
        for i in range(side):
            for j in range(side):
                x0, x1 = xs[i], xs[i + 1]
                y0, y1 = ys[j], ys[j + 1]
                gx = torch.empty(1, device=device).uniform_(x0, x1)
                gy = torch.empty(1, device=device).uniform_(y0, y1)
                cells.append(torch.cat([gx, gy]))
        coords = torch.stack(cells, dim=0)[:count]
    elif sample_mode == "pixel":
        total_pix = H * W
        if count > total_pix:
            raise ValueError(f"'pixel' mode: count={count} cannot exceed H*W={total_pix}")
        idx = torch.randperm(total_pix, device=device)[:count]
        pi = idx // W
        pj = idx % W
        gx = (pi.float() / (H - 1)) * 2 - 1
        gy = (pj.float() / (W - 1)) * 2 - 1
        coords = torch.stack([gx, gy], dim=1)
    else:
        raise ValueError("sample_mode must be 'random' | 'stratified' | 'pixel'")
    return coords

def sample_sdf_with_grid(sdf_tensor, coords):
    grid = coords.view(1, -1, 1, 2)  # [1,N,1,2]
    sampled = F.grid_sample(sdf_tensor, grid, mode='bilinear', align_corners=True)  # [1,1,N,1]
    return sampled.view(-1)

# ========== dataset ==========
class OnlineSDFDataset(Dataset):
    def __init__(self, npz_path, n_points=500, m_points=500,
                 sample_mode_n="random", sample_mode_m=None,
                 device="cpu"):
        super().__init__()
        data = np.load(npz_path)
        self.sdf_all = data["sdf"]       # [N,H,W]
        self.labels = data["labels"]     # [N]
        self.N, self.H, self.W = self.sdf_all.shape

        self.n_points = n_points
        self.m_points = m_points
        self.sample_mode_n = sample_mode_n
        self.sample_mode_m = sample_mode_m if sample_mode_m is not None else sample_mode_n
        self.device = device

        # label range and list of categories
        self.label_min = int(self.labels.min())
        self.label_max = int(self.labels.max())
        self.all_category = list(range(self.label_min, self.label_max + 1))

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        sdf = torch.tensor(self.sdf_all[idx], dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)
        label = int(self.labels[idx])

        # n context and m query points are drawn at every call
        coords_n = generate_coords(self.sample_mode_n, self.n_points, self.H, self.W, device=self.device)
        coords_m = generate_coords(self.sample_mode_m, self.m_points, self.H, self.W, device=self.device)

        sdf_n = sample_sdf_with_grid(sdf, coords_n)
        sdf_m = sample_sdf_with_grid(sdf, coords_m)

        return {
            "context_points": coords_n.cpu(),   # (n,2)
            "context_values": sdf_n.cpu(),      # (n,)
            "query_points": coords_m.cpu(),     # (m,2)
            "query_values": sdf_m.cpu(),        # (m,)
            "label": torch.tensor(label).long()
        }

def online_make_dataloader(npz_path, batch_size=32, shuffle=True, num_workers=0,
                    n_points=500, m_points=500, drop_last=True,
                    sample_mode_n="random", sample_mode_m=None,
                    device="cpu"):
    dataset = OnlineSDFDataset(npz_path, n_points=n_points, m_points=m_points,
                               sample_mode_n=sample_mode_n, sample_mode_m=sample_mode_m,
                               device=device)
    loader = DataLoader(dataset,
                        batch_size=batch_size,
                        shuffle=shuffle,
                        num_workers=num_workers,
                        drop_last=drop_last)
    return loader, dataset
