"""Evaluation entry point for Table 1 / Table 2: prints mean (SD over seeds) at the reporting epochs of a finished run.

    python evaluate.py --config configs/table1_aemet.yaml --method u
"""
import argparse
import os

from train import load_config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--method", choices=["u", "x1"], default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--set", nargs="*", metavar="KEY=VALUE")
    args = p.parse_args()

    cfg = load_config(args)
    out = args.output_dir or os.path.join(os.environ.get("FMF_OUTPUT_DIR", "outputs"), f"{cfg['name']}_{cfg['method']}")
    if cfg["task"] != "functional":
        raise SystemExit("the MNIST SDF experiment writes its samples and variance logs during training")
    from fmf.functional.run import report
    report(cfg, out)


if __name__ == "__main__":
    main()
