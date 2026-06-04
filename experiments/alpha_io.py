# Code for: "ALPHA: Active Learning with PAC-Bayesian Theory for Android Malware Detection"
#
# Copyright 2026 by Yaomengxi Han*, Yunru Wang*, Debarghya Ghoshdastidar, Johannes Kinder
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General
# Public License as published by the Free Software Foundation, either version 3 of the License, or (at your
# option) any later version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the
# implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License
# for more details.
#
# You should have received a copy of the GNU General Public License along with this program. If not, see
# https://www.gnu.org/licenses/.
#

"""I/O, path, import, and logging helpers for the experiment-only ALPHA runner."""

import importlib
import json
import logging
import os
from pathlib import Path
import random
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HCC_ORIGINAL_ROOT = PROJECT_ROOT / "hcc_original"


def ensure_project_paths():
    """Expose ALPHA wrappers and upstream HCC absolute imports."""
    for path in (PROJECT_ROOT, HCC_ORIGINAL_ROOT):
        path_text = str(path)
        if path_text in sys.path:
            sys.path.remove(path_text)
        sys.path.insert(0, path_text)


ensure_project_paths()


def hcc_import_self_check():
    """Return resolved HCC import paths for cleanup/refactor smoke checks."""
    ensure_project_paths()
    train_mod = importlib.import_module("hcc_wrappers.train")
    samplers_mod = importlib.import_module("hcc_original.samplers")
    common_mod = importlib.import_module("common")
    return {
        "hcc_wrappers.train": Path(train_mod.__file__).resolve(),
        "hcc_original.samplers": Path(samplers_mod.__file__).resolve(),
        "common": Path(common_mod.__file__).resolve(),
    }

DEFAULT_DATA_ROOT = Path("data")

ALPHA_IMPORTS = {
    "alpha.types": ("Dataset",),
    "alpha.budget": ("split_budget",),
    "alpha.oos": ("KDE", "OOSRelabel"),
    "alpha.disagreement": ("Disagreement",),
    "alpha.reweight": ("Reweight",),
    "alpha.selector": ("AlphaSelector",),
}

HCC_IMPORTS = {
    "hcc_wrappers.data": None,
    "hcc_wrappers.model": ("CAE", "Enc", "MLPClassifier", "SimpleEncClassifier"),
    "hcc_wrappers.train": ("train_encoder", "train_classifier"),
    "hcc_original.common": ("get_model_stats",),
    "hcc_original.xgboost_wrapper": ("xgboost_wrapper",),
    "hcc_wrappers.utils": ("get_model_dims", "save_model"),
}


def guarded_import(module_name, names=None):
    """Import a module without making CLI startup depend on full env deps."""
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        return None, exc

    if names is None:
        return module, None

    try:
        selected = {name: getattr(module, name) for name in names}
    except Exception as exc:
        return None, exc
    return selected, None


def require_module(module_name):
    module, error = guarded_import(module_name)
    if error is not None:
        raise RuntimeError(
            f"Required module '{module_name}' is unavailable: {type(error).__name__}: {error}"
        ) from error
    return module


def check_imports(import_spec):
    status = {}
    loaded = {}
    for module_name, names in import_spec.items():
        module_or_names, error = guarded_import(module_name, names)
        status[module_name] = error
        loaded[module_name] = module_or_names
    return loaded, status


def set_seed(seed: int):
    """Copied from relabel.py, with guarded torch/numpy imports."""
    random.seed(seed)

    np_mod, np_error = guarded_import("numpy")
    if np_mod is not None:
        np_mod.random.seed(seed)

    torch_mod, torch_error = guarded_import("torch")
    if torch_mod is not None:
        torch_mod.manual_seed(seed)
        torch_mod.cuda.manual_seed_all(seed)

        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        torch_mod.use_deterministic_algorithms(True)
        torch_mod.backends.cudnn.benchmark = False
        torch_mod.backends.cudnn.deterministic = True

    return {"numpy": np_error, "torch": torch_error}


def resolve_paths(args):
    data_root = Path(args.data_root).expanduser().resolve()
    model_root = Path(args.model_root).expanduser().resolve()
    dataset_dir = data_root / args.data
    return {
        "project_root": PROJECT_ROOT,
        "data_root": data_root,
        "dataset_dir": dataset_dir,
        "model_root": model_root,
        "result": Path(args.result).expanduser().resolve() if args.result else None,
        "log_path": Path(args.log_path).expanduser().resolve() if args.log_path else None,
    }


def setup_logging(args):
    if args.log_path:
        logging.basicConfig(
            filename=args.log_path,
            filemode="a",
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            level=logging.DEBUG if args.verbose else logging.INFO,
        )


def ensure_run_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json_summary(path, summary):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def format_import_status(status):
    lines = []
    for module_name, error in status.items():
        if error is None:
            lines.append(f"  ok   {module_name}")
        else:
            lines.append(f"  skip {module_name}: {type(error).__name__}: {error}")
    return "\n".join(lines)
