#!/usr/bin/env python3
"""Run one checkpoint experiment from the reproduction manifest."""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "experiments" / "reproduction_manifest.yaml"
DATASET_PATHS = {
    "vod": REPO_ROOT / "data" / "VoD",
    "tj4d": REPO_ROOT / "data" / "tj4d",
}
VIRTUAL_POINT_ENV = {
    "vod": "MCED_VOD_POINTS",
    "tj4d": "MCED_TJ4D_POINTS",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a named experiment using its recorded config and checkpoint"
    )
    parser.add_argument("experiment", nargs="?", help="experiment name from the manifest")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--list", action="store_true", help="list available experiments")
    parser.add_argument("--dry-run", action="store_true", help="validate and print without evaluating")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gpu", help="CUDA_VISIBLE_DEVICES value, for example 0")
    return parser.parse_args()


def require_path(path, description):
    if not path.exists():
        raise SystemExit(f"Missing {description}: {path}")


def main():
    args = parse_args()
    manifest_path = args.manifest.resolve()
    require_path(manifest_path, "manifest")
    with manifest_path.open(encoding="utf-8") as manifest_file:
        manifest = yaml.safe_load(manifest_file)

    experiments = manifest["experiments"]
    if args.list:
        for name, experiment in experiments.items():
            status = experiment.get("status", "ready")
            print(f"{name:40} {experiment['group']:28} {status}")
        return

    if not args.experiment:
        raise SystemExit("Provide an experiment name or use --list")
    if args.experiment not in experiments:
        choices = ", ".join(experiments)
        raise SystemExit(f"Unknown experiment '{args.experiment}'. Available: {choices}")

    experiment = experiments[args.experiment]
    config_path = REPO_ROOT / experiment["config"]
    checkpoint_path = REPO_ROOT / experiment["checkpoint"]
    dataset_path = DATASET_PATHS[experiment["dataset"]]
    require_path(config_path, "config")
    require_path(checkpoint_path, "checkpoint")
    require_path(dataset_path, "dataset")

    env = os.environ.copy()
    virtual_name = experiment.get("virtual_points", "none")
    if virtual_name != "none":
        virtual_relative = manifest["virtual_point_inputs"][virtual_name]
        env_name = VIRTUAL_POINT_ENV.get(virtual_name)
        if env_name and env.get(env_name):
            virtual_path = Path(os.path.expandvars(env[env_name])).expanduser()
        else:
            virtual_path = REPO_ROOT / virtual_relative
        require_path(virtual_path, f"virtual-point input '{virtual_name}'")
        if env_name and not env.get(env_name):
            env.setdefault(env_name, str(virtual_path))

    if args.gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.gpu

    command = [
        sys.executable,
        str(REPO_ROOT / "tools" / "test.py"),
        "--cfg_file",
        str(config_path),
        "--ckpt",
        str(checkpoint_path),
        "--batch_size",
        str(args.batch_size),
        "--workers",
        str(args.workers),
        "--extra_tag",
        "reproduction",
        "--eval_tag",
        args.experiment,
    ]
    if experiment["dataset"] == "vod":
        command.append("--distance_test")

    print(f"Experiment: {args.experiment}")
    print("Expected metrics:")
    print(yaml.safe_dump(experiment["expected"], sort_keys=False).rstrip())
    print(f"Command: {shlex.join(command)}")
    if args.dry_run:
        return

    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
