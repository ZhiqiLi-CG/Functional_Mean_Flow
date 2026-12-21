"""Functional Mean Flow -- single entry point.

    python train.py --config configs/<experiment>.yaml [--method u|x1] [--output-dir DIR] [--set a.b=value ...]

Every paper experiment has one config in configs/ (see README.md for the table/figure it belongs to).
"""
import argparse
import os

import yaml


def set_by_path(cfg, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        cfg = cfg.setdefault(k, {})
    cfg[keys[-1]] = yaml.safe_load(value)


def load_config(args):
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.method is not None:
        cfg["method"] = args.method
    for item in args.set or []:
        key, value = item.split("=", 1)
        set_by_path(cfg, key, value)
    return cfg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--method", choices=["u", "x1"], default=None, help="prediction type (overrides the config)")
    p.add_argument("--output-dir", default=None, help="default: $FMF_OUTPUT_DIR/<name>_<method> or outputs/<name>_<method>")
    p.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override config entries, e.g. train.epochs=10")
    args = p.parse_args()

    cfg = load_config(args)
    out = args.output_dir or os.path.join(os.environ.get("FMF_OUTPUT_DIR", "outputs"), f"{cfg['name']}_{cfg['method']}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)

    task = cfg["task"]
    if task == "functional":
        from fmf.functional.run import run
    elif task == "sdf2d":
        from fmf.sdf2d.run import run
    else:
        raise ValueError(f"unknown task {task}")
    run(cfg, out)


if __name__ == "__main__":
    main()
