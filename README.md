# Functional Mean Flow in Hilbert Space

Official code for **Functional Mean Flow in Hilbert Space**
by Zhiqi Li, Yuchen Sun, Greg Turk and Bo Zhu.

[Paper](https://arxiv.org/abs/2511.12898)

Functional Mean Flow (FMF) is a one-step generative model for functions. With
`g_t = t f + (1 - t) f_0`, `f_0` drawn from a Gaussian measure, the network is trained either to predict
the average velocity (u-prediction) or the data end point (x1-prediction), using one forward-mode
derivative (`torch.func.jvp`) per step; a sample is `f_0 + u(f_0, 0, 1)` or `x1(f_0, 0, 1)`.
This repository covers time series, Navier-Stokes fields and 2D signed distance functions.
For SDF generation on ShapeNet, see the improved version in
[Cumulative Flow Map](https://github.com/ZhiqiLi-CG/Cumulative_Flow_Map).

## Install

Tested with Python 3.10, PyTorch 2.7.1 and CUDA 12.8.

```bash
git clone https://github.com/ZhiqiLi-CG/Functional_Mean_Flow.git
cd Functional_Mean_Flow
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

All paths below are the defaults of the configs.

**1D datasets** (AEMET, Genes, Population, GDP, Labor), from
[Functional Flow Matching](https://github.com/GavinKerrigan/functional_flow_matching):

```bash
git clone --depth 1 https://github.com/GavinKerrigan/functional_flow_matching.git ffm
mkdir -p data/1d
cp ffm/data/aemet.csv ffm/data/full_genes.pt ffm/data/economy/econ1.pt ffm/data/economy/econ2.pt ffm/data/economy/econ3.pt data/1d/
```

**Navier-Stokes** (`ns_V1e-3_N5000_T50`, from the
[Fourier Neural Operator](https://github.com/neuraloperator/neuraloperator) data release, 3.9 GB):

```bash
mkdir -p data/2d
gdown 1r3idxpsHa21ijhlu3QQ1hVuXcqnBTO7d -O data/2d/ns_V1e-3_N5000_T50.zip
unzip data/2d/ns_V1e-3_N5000_T50.zip -d data/2d
```

If `gdown` reports that the download quota of the file is exceeded, download `ns_V1e-3_N5000_T50.zip` in a
browser from the [FNO data folder](https://drive.google.com/drive/folders/1UnbQh2WWc6knEHbLn-ZaXrKUZhp7pjt-)
and unzip it to `data/2d/ns_V1e-3_N5000_T50.mat`.

**MNIST signed distance functions** (downloads MNIST):

```bash
python scripts/prepare_mnist_sdf.py --root data/mnist --out data/mnist_sdf_train.npz
```

## Experiments

`train.py` takes one config per experiment; `--method u|x1` selects the prediction type and
`--set key=value` overrides any config entry (for example `--set train.epochs=10`).
Results are written to `outputs/<name>_<method>`, with `name` taken from the config. Re-running a command resumes the run.

| Paper | Config | Train | Evaluate |
|---|---|---|---|
| Table 1, AEMET | `configs/table1_aemet.yaml` | `python train.py --config configs/table1_aemet.yaml --method u` | `python evaluate.py --config configs/table1_aemet.yaml --method u` |
| Table 1, Genes | `configs/table1_genes.yaml` | `python train.py --config configs/table1_genes.yaml --method u` | `python evaluate.py --config configs/table1_genes.yaml --method u` |
| Table 1, Population | `configs/table1_pop.yaml` | `python train.py --config configs/table1_pop.yaml --method u` | `python evaluate.py --config configs/table1_pop.yaml --method u` |
| Table 1, GDP | `configs/table1_gdp.yaml` | `python train.py --config configs/table1_gdp.yaml --method u` | `python evaluate.py --config configs/table1_gdp.yaml --method u` |
| Table 1, Labor | `configs/table1_labor.yaml` | `python train.py --config configs/table1_labor.yaml --method u` | `python evaluate.py --config configs/table1_labor.yaml --method u` |
| Table 2, Navier-Stokes, u-prediction | `configs/table2_navier_stokes_u.yaml` | `python train.py --config configs/table2_navier_stokes_u.yaml --method u` | `python evaluate.py --config configs/table2_navier_stokes_u.yaml --method u` |
| Table 2, Navier-Stokes, x1-prediction | `configs/table2_navier_stokes.yaml` | `python train.py --config configs/table2_navier_stokes.yaml --method x1` | `python evaluate.py --config configs/table2_navier_stokes.yaml --method x1` |
| Fig. 6, Fig. 10, MNIST SDF | `configs/fig6_mnist_sdf.yaml` | `python train.py --config configs/fig6_mnist_sdf.yaml --method x1 --set optim.lr=1.0e-4` | variance log and samples are written to the output folder |

Notes:

* Table 1: use `--method u` or `--method x1` in both commands. It runs 10 seeds and reports
  mean (SD) at the epoch given in the config.
* Table 2 runs one seed; add `--set "train.seeds=[42,43,44,45,46]"` to both commands for five seeds.
* Fig. 6 varies `optim.lr` over 1.0e-4, 1.0e-5 and 1.0e-6, each with `--method x1` and `--method u`.

## Citation

```bibtex
@article{li2025functional,
  title   = {Functional Mean Flow in Hilbert Space},
  author  = {Li, Zhiqi and Sun, Yuchen and Turk, Greg and Zhu, Bo},
  journal = {arXiv preprint arXiv:2511.12898},
  year    = {2025}
}
```

## Acknowledgements

The code builds on
[Functional Flow Matching](https://github.com/GavinKerrigan/functional_flow_matching) (1D and Navier-Stokes
protocol; `fmf/functional/ns_metrics.py`, MIT license),
[neuraloperator](https://github.com/neuraloperator/neuraloperator) (FNO),
[Functional Diffusion](https://github.com/1zb/functional-diffusion) (SDF network),
[Mean Flow](https://arxiv.org/abs/2505.13447), and the EMA module of
[flow_matching](https://github.com/facebookresearch/flow_matching).
