#! /usr/bin/env python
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

"""Thin CLI/orchestration entry point for the experiment-only ALPHA runner."""

import argparse
import logging

from alpha_data import load_data
from alpha_io import (
    ALPHA_IMPORTS,
    DEFAULT_DATA_ROOT,
    HCC_IMPORTS,
    PROJECT_ROOT,
    check_imports,
    format_import_status,
    resolve_paths,
    set_seed,
    setup_logging,
)
from alpha_model import build_or_load_model, encode_features
from alpha_update import (
    print_selection_summary,
    run_alpha_selection,
    run_monthly,
    run_one_iteration,
)
from alpha_validation_tuner import tune_validation_ratio


def build_parser():
    parser = argparse.ArgumentParser(
        description="Refactored ALPHA experiment runner."
    )

    # Data and temporal ranges.
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT),
                        help="Root directory containing ALPHA/HCC dataset folders.")
    parser.add_argument("--data", default="gen_androzoo_drebin_org",
                        help="Dataset name under data-root.")
    parser.add_argument("--train_start", default="2019-01")
    parser.add_argument("--train_end", default="2019-12")
    parser.add_argument("--enable_val", action="store_true")
    parser.add_argument("--val_start", default="2020-03")
    parser.add_argument("--val_end", default="2020-06")
    parser.add_argument("--test_start", default="2020-07")
    parser.add_argument("--test_end", default="2021-12")
    parser.add_argument("--time_window", default=1, type=int)
    parser.add_argument("--redistribute", action="store_true")

    # Canonical ALPHA active-learning knobs.
    parser.add_argument("--al", action="store_true", default=True,
                        help="Kept for command compatibility with legacy launchers.")
    parser.add_argument("--dalc", action="store_true", default=True,
                        help="Canonical ALPHA strategy flag.")
    parser.add_argument("--count", type=int, default=50,
                        help="Monthly labeling budget.")
    parser.add_argument("--best-ratio", dest="best_ratio", type=float, default=0.4,
                        help="Budget ratio assigned to OOS before disagreement.")
    parser.add_argument("--oos-mode", default="theory",
                        choices=["theory", "quantile", "pval"])
    parser.add_argument("--oos-quantile", default=0.05, type=float)
    parser.add_argument("--dis-mode", default="closed_form",
                        choices=["closed_form", "bootstrap"])
    parser.add_argument("--dis-B", default=20, type=int)
    parser.add_argument("--dis-frac", default=0.7, type=float)
    parser.add_argument("--order", default="oos_dis_div",
                        choices=["oos_dis_div", "dis_oos_div", "oos_div_dis", "oos_dis"])
    parser.add_argument("--seed", type=int, default=153)
    parser.add_argument("--pca-dim", type=int, default=1, choices=[1, 3, 5, 7, 10])
    parser.add_argument("--kde-bw", type=float, default=0.5,
                        choices=[0.1, 0.2, 0.5, 1.0])
    parser.add_argument("--num-neighbors", type=int, default=5,
                        choices=[2, 5, 10, 15])

    # Evaluation/run identity.
    parser.add_argument("--criterion", default="pre", choices=["pre", "post"])
    parser.add_argument("--result", default=None)
    parser.add_argument("--log_path", default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--dry-run", action="store_true", default=True,
                        help="Run startup checks without selecting a concrete experiment mode.")
    parser.add_argument("--selection-dry-run", action="store_true",
                        help="Load minimal state and run the first ALPHA selection pass without mutating state.")
    parser.add_argument("--one-iteration", action="store_true",
                        help="Run one first-window ALPHA update: select, expand train set, refit SVM, and write a small summary.")
    parser.add_argument("--one-iteration-retrain-encoder", action="store_true",
                        help="In --one-iteration only, retrain the encoder after each non-empty selection stage before SVM refit.")
    parser.add_argument("--monthly-run", action="store_true",
                        help="Run the refactor-only monthly ALPHA loop over test windows under alpha_refactor_runs/.")
    parser.add_argument("--continue-on-window-error", action="store_true",
                        help="For --monthly-run, continue after a failed window and record the error. Default stops on first failure.")
    parser.add_argument("--tune-ratio", action="store_true",
                        help="Before --one-iteration or --monthly-run, tune --best-ratio on validation windows in parallel.")
    parser.add_argument("--ratio-grid", default="0.0,0.2,0.4,0.6,0.8,1.0",
                        help="Comma-separated validation ratio candidates.")
    parser.add_argument("--tune-workers", default=1, type=int,
                        help="Process worker count for validation ratio tuning.")
    parser.add_argument("--max-val-windows", default=None, type=int,
                        help="Optional maximum number of validation windows used for tuning.")
    parser.add_argument("--tune-output-dir", default=str(PROJECT_ROOT / "alpha_refactor_runs" / "tuning"),
                        help="Root directory for validation tuning artifacts.")
    parser.add_argument("--tune-selection", default="rank_sum", choices=["rank_sum", "single_metric"],
                        help="Best-ratio selection rule. Default rank_sum matches legacy F1/FNR/FPR rank-sum tuning.")
    parser.add_argument("--tune-metric", default="f1",
                        help="Compatibility metric used only when --tune-selection single_metric; rank_sum ignores this for selection.")
    parser.add_argument("--tune-retrain-encoder", action="store_true",
                        help="Retrain the encoder during tuning workers, even if final one-iteration retraining is not enabled.")
    parser.add_argument("--summary-output", default=None,
                        help="Optional JSON summary path for --one-iteration. Defaults under alpha_refactor_runs/.")
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="Debug limit applied before fitting/selection.")
    parser.add_argument("--max-pool-samples", type=int, default=None,
                        help="Debug limit for the first pool/test window.")
    parser.add_argument("--first-window-only", action="store_true",
                        help="Selection dry-run only uses the first test window. This is the current dry-run behavior.")
    parser.add_argument("--strict-imports", action="store_true",
                        help="Fail if ALPHA/HCC modules cannot be imported in this environment.")

    # Model/classifier options mirrored from canonical dalc_androzoo.sh.
    parser.add_argument("--mdate", default="20260217")
    parser.add_argument("--model-root", default=str(PROJECT_ROOT / "models"),
                        help="Root directory for existing HCC/ALPHA model checkpoints.")
    parser.add_argument("--benign_zero", action="store_true")
    parser.add_argument("--encoder", default="simple-enc-mlp",
                        choices=["cae", "enc", "mlp", "simple-enc-mlp", "none"])
    parser.add_argument("--encoder-retrain", action="store_true")
    parser.add_argument("--classifier", default="svm",
                        choices=["mlp", "svm", "gbdt", "simple-enc-mlp"])
    parser.add_argument("--svm-c", dest="svm_c", default=0.1, type=float)
    parser.add_argument("--loss_func", default="hi-dist-xent",
                        choices=["triplet", "triplet-mse", "hi-dist-xent"])
    parser.add_argument("--enc-hidden", dest="enc_hidden", default="512-384-256-128")
    parser.add_argument("--cls-retrain", dest="cls_retrain", default=1, type=int, choices=[0, 1])
    parser.add_argument("--cls-feat", dest="cls_feat", default="encoded",
                        choices=["encoded", "input", "raw"])
    parser.add_argument("--mlp-hidden", dest="mlp_hidden", default="100-100")
    parser.add_argument("--mlp-dropout", dest="mlp_dropout", default=0.2, type=float)
    parser.add_argument("--sampler", default="half",
                        choices=["mperclass", "proportional", "half", "triplet", "random"])
    parser.add_argument("--bsize", default=1024, type=int)
    parser.add_argument("--sample-per-class", dest="sample_per_class", default=2, type=int)
    parser.add_argument("--min-per-class", dest="min_per_class", default=2, type=int)
    parser.add_argument("--optimizer", default="sgd", choices=["adam", "sgd"])
    parser.add_argument("--scheduler", default="step", choices=["step", "cosine"])
    parser.add_argument("--learning_rate", default=0.001, type=float)
    parser.add_argument("--lr_decay_rate", default=0.5, type=float)
    parser.add_argument("--lr_decay_epochs", default="10,500,10")
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--al_optimizer", default="adam", choices=["adam", "sgd"])
    parser.add_argument("--warm_learning_rate", default=1e-5, type=float)
    parser.add_argument("--al_epochs", default=20, type=int)
    parser.add_argument("--xent-lambda", dest="xent_lambda", default=100, type=float)
    parser.add_argument("--mse-lambda", dest="mse_lambda", default=1, type=float)
    parser.add_argument("--cae-lambda", dest="cae_lambda", default=1e-1, type=float)
    parser.add_argument("--margin", default=10.0, type=float)
    parser.add_argument("--display-interval", dest="display_interval", default=180, type=int)
    parser.add_argument("--reduce", default="none", choices=["none", "max", "mean"])
    parser.add_argument("--sample_reduce", default="mean", choices=["mean", "max"])

    # Compatibility placeholders used by copied HCC workflow later.
    parser.add_argument("--max_depth", default=6, type=int)
    parser.add_argument("--num_round", default=10, type=int)
    parser.add_argument("--eta", default=0.3, type=float)
    parser.add_argument("--mlp-lr", dest="mlp_lr", default=0.001, type=float)
    parser.add_argument("--mlp-epochs", dest="mlp_epochs", default=50, type=int)
    parser.add_argument("--mlp-batch-size", dest="mlp_batch_size", default=32, type=int)
    parser.add_argument("--mlp-warm-lr", dest="mlp_warm_lr", default=0.001, type=float)
    parser.add_argument("--mlp-warm-epochs", dest="mlp_warm_epochs", default=50, type=int)
    parser.add_argument("--cold-start", dest="cold_start", action="store_true")
    parser.add_argument("--retrain-first", dest="retrain_first", action="store_true")
    parser.add_argument("--snapshot", action="store_true")

    return parser


def run_mode(args):
    if args.selection_dry_run:
        return "selection-dry-run"
    if args.monthly_run:
        return "monthly-run"
    if args.one_iteration:
        return "one-iteration"
    return "dry-run"


def concise_run_summary(args, paths):
    summary = {
        "mode": run_mode(args),
        "data": args.data,
        "train": f"{args.train_start}-{args.train_end}",
        "test": f"{args.test_start}-{args.test_end}",
        "time_window": args.time_window,
        "count": args.count,
        "best_ratio": args.best_ratio,
        "ratio_tuning": bool(args.tune_ratio),
        "criterion": args.criterion,
        "seed": args.seed,
        "encoder": args.encoder,
        "classifier": args.classifier,
        "feature_space": args.cls_feat,
        "data_root": str(paths["data_root"]),
    }
    if args.enable_val:
        summary["validation"] = f"{args.val_start}-{args.val_end}"
    if args.log_path:
        summary["log_path"] = str(paths["log_path"])
    if args.result:
        summary["result"] = str(paths["result"])
    return summary


def format_concise_summary(summary):
    ordered_keys = [
        "mode", "data", "train", "validation", "test", "time_window",
        "count", "best_ratio", "ratio_tuning", "criterion", "seed",
        "encoder", "classifier", "feature_space", "data_root", "log_path",
        "result",
    ]
    return "\n".join(
        f"  {key}: {summary[key]}"
        for key in ordered_keys
        if key in summary
    )


def failed_imports(*statuses):
    return {
        module_name: error
        for status in statuses
        for module_name, error in status.items()
        if error is not None
    }


def log_startup(args, paths, seed_status, alpha_status, hcc_status):
    summary = concise_run_summary(args, paths)
    print("ALPHA experiment runner")
    print(format_concise_summary(summary))
    logging.info("ALPHA run summary:\n%s", format_concise_summary(summary))

    failures = failed_imports(seed_status, alpha_status, hcc_status)
    if args.verbose:
        print("Seed dependency status:")
        print(format_import_status(seed_status))
        print("ALPHA core import status:")
        print(format_import_status(alpha_status))
        print("HCC module import status:")
        print(format_import_status(hcc_status))
        logging.debug("Resolved paths: %s", {k: str(v) if v is not None else None for k, v in paths.items()})
        logging.debug("Full arguments: %s", vars(args))
        logging.debug("Import check failures: %s", failures)
    elif failures:
        print(f"Import check warnings: {len(failures)} module(s) unavailable; rerun with --verbose for details.")


def main(args):
    paths = resolve_paths(args)
    setup_logging(args)

    seed_status = set_seed(args.seed)
    if args.verbose or args.strict_imports:
        alpha_loaded, alpha_status = check_imports(ALPHA_IMPORTS)
        hcc_loaded, hcc_status = check_imports(HCC_IMPORTS)
    else:
        alpha_status = {}
        hcc_status = {}

    log_startup(args, paths, seed_status, alpha_status, hcc_status)

    if args.strict_imports:
        failures = {**{f"alpha:{k}": v for k, v in alpha_status.items() if v is not None},
                    **{f"hcc:{k}": v for k, v in hcc_status.items() if v is not None}}
        if failures:
            raise RuntimeError("Strict import check failed:\n" + format_import_status(failures))

    if not paths["data_root"].exists():
        print(f"Data root does not exist yet or is not mounted: {paths['data_root']}")
    else:
        print(f"Data root exists: {paths['data_root']}")

    if args.selection_dry_run:
        print("Starting selection dry-run. Dataset mutation, retraining, refit, and result writing are disabled.")
        try:
            data_state = load_data(args, paths)
            model_state = build_or_load_model(args, paths, data_state)
            pool_features = encode_features(args, model_state["encoder"], data_state["X_pool"])
            selection = run_alpha_selection(
                args,
                model_state["classifier"],
                model_state["encoder"],
                data_state,
                data_state,
            )
            print_selection_summary(args, data_state, model_state, pool_features, selection)
        except Exception as exc:
            message = f"Selection dry-run failed: {type(exc).__name__}: {exc}"
            logging.exception(message)
            print(message)
            return 2
        return 0

    if args.monthly_run:
        if args.one_iteration_retrain_encoder:
            print("Starting monthly ALPHA run with bounded encoder retraining enabled.")
        else:
            print("Starting monthly ALPHA run. Encoder retraining is skipped unless --one-iteration-retrain-encoder is passed.")
        try:
            tuning_summary = None
            ratio_source = "fixed --best-ratio"
            if args.tune_ratio:
                print("Starting parallel validation ratio tuning before monthly test-window loop.")
                tuning_summary = tune_validation_ratio(args)
                args.best_ratio = tuning_summary["selected_best_ratio"]
                ratio_source = f"validation tuning ({tuning_summary['selection_mode']})"
                print(
                    "Validation tuning selected "
                    f"best-ratio={args.best_ratio} "
                    f"(selection={tuning_summary['selection_mode']}, "
                    f"rank_sum={tuning_summary.get('selected_best_rank_sum')}, "
                    f"{tuning_summary['metric']}={tuning_summary['selected_best_metric_value']})"
                )
                print(f"  tuning artifact dir: {tuning_summary['artifact_dir']}")
            return run_monthly(args, paths, ratio_source=ratio_source, tuning_summary=tuning_summary)
        except Exception as exc:
            message = f"Monthly run failed: {type(exc).__name__}: {exc}"
            logging.exception(message)
            print(message)
            return 2

    if args.one_iteration:
        if args.one_iteration_retrain_encoder:
            print("Starting one-iteration ALPHA update with bounded encoder retraining enabled.")
        else:
            print("Starting one-iteration ALPHA update. This mode is classifier-update-only; encoder retraining is skipped.")
        try:
            if args.tune_ratio:
                print("Starting parallel validation ratio tuning before first test-window update.")
                tuning_summary = tune_validation_ratio(args)
                args.best_ratio = tuning_summary["selected_best_ratio"]
                print(
                    "Validation tuning selected "
                    f"best-ratio={args.best_ratio} "
                    f"(selection={tuning_summary['selection_mode']}, "
                    f"rank_sum={tuning_summary['selected_best_rank_sum']}, "
                    f"{tuning_summary['metric']}={tuning_summary['selected_best_metric_value']})"
                )
                print(f"  tuning artifact dir: {tuning_summary['artifact_dir']}")
            return run_one_iteration(args, paths)
        except Exception as exc:
            message = f"One-iteration update failed: {type(exc).__name__}: {exc}"
            logging.exception(message)
            print(message)
            return 2

    print("Dry run complete: no experiment mode requested.")
    return 0


def cli(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    return main(args)


if __name__ == "__main__":
    raise SystemExit(cli())
