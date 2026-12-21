import torch


def stopgrad(x):
    return x.detach()


def adaptive_l2_loss(error, gamma=0.75, c=1e-3):
    """Adaptive L2 loss of Mean Flow: sg(w) * ||e||^2 with w = 1 / (||e||^2 + c)^p, p = 1 - gamma."""
    delta_sq = torch.mean(error ** 2, dim=(1, 2), keepdim=False)
    p = 1.0 - gamma
    w = 1.0 / (delta_sq + c).pow(p)
    return (stopgrad(w) * delta_sq).mean()


def compute_statistics(data, eps=1e-12):
    """Pointwise statistics of a set of curves.

    data: [B, L]; returns mean, var, skew, kurt (excess) and two lag-1 autocorrelations, each [L].
    """
    mean = data.mean(dim=0)
    var = data.var(dim=0, unbiased=False)
    std = data.std(dim=0, unbiased=False) + eps

    skew = (((data - mean) / std) ** 3).mean(dim=0)
    kurt = (((data - mean) / std) ** 4).mean(dim=0) - 3

    x0 = data[:, :-1] - mean[:-1]
    x1 = data[:, 1:] - mean[1:]
    cov = (x0 * x1).mean(dim=0)
    var0 = (x0**2).mean(dim=0)
    var1 = (x1**2).mean(dim=0)

    # lag-1 autocorrelation, normalised by both variances
    autocorr = torch.zeros_like(mean)
    autocorr[1:] = cov / (var0.mul(var1)).sqrt().clamp_min(1e-8)
    # lag-1 autocovariance normalised by the variance of the first point only
    autocorr_var0 = torch.zeros_like(mean)
    autocorr_var0[1:] = cov / (var0 + eps)

    return {"mean": mean, "var": var, "skew": skew, "kurt": kurt, "autocorr": autocorr,
            "autocorr_var0": autocorr_var0}
