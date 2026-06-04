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

"""Parallel validation ratio tuning for the experiment-only ALPHA runner."""

from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import json
import logging
from pathlib import Path
import traceback

from alpha_io import PROJECT_ROOT, resolve_paths, set_seed, write_json_summary
from alpha_update import run_one_iteration


RANK_SUM_METRICS = ("f1", "fnr", "fpr")
RANK_DIRECTIONS = {
    "f1": "desc",
    "fnr": "asc",
    "fpr": "asc",
}


def parse_ratio_grid(grid_text):
    ratios = []
    seen = set()
    for raw_item in grid_text.split(","):
        item = raw_item.strip()
        if not item:
            continue
        ratio = float(item)
        if ratio < 0.0 or ratio > 1.0:
            raise ValueError(f"Ratio must be in [0, 1], got {ratio}")
        key = f"{ratio:.12g}"
        if key in seen:
            raise ValueError(f"Duplicate ratio in --ratio-grid: {ratio}")
        seen.add(key)
        ratios.append(ratio)
    if not ratios:
        raise ValueError("--ratio-grid did not contain any ratios")
    return ratios


def ratio_dir_name(ratio):
    return f"ratio_{ratio:.12g}"


def month_to_int(month_text):
    year, month = [int(part) for part in month_text.split("-")]
    return year * 12 + month


def int_to_month(value):
    year = (value - 1) // 12
    month = ((value - 1) % 12) + 1
    return f"{year:04d}-{month:02d}"


def validation_windows(args):
    if args.data == "gen_apigraph_drebin_year" or int(args.time_window) == 12:
        return [{"start": "2013-01", "end": "2013-12"}]

    start = month_to_int(args.val_start)
    end = month_to_int(args.val_end)
    if start > end:
        raise ValueError(f"val_start must be <= val_end, got {args.val_start} > {args.val_end}")

    windows = []
    cur = start
    while cur <= end:
        window_end = cur + args.time_window - 1
        if window_end > end:
            break
        windows.append({"start": int_to_month(cur), "end": int_to_month(window_end)})
        cur += args.time_window
        if args.max_val_windows is not None and len(windows) >= args.max_val_windows:
            break
    if not windows:
        raise ValueError("No validation windows available for tuning")
    return windows


def tune_output_root(args):
    root = Path(args.tune_output_dir).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    return root.resolve()


def build_tuning_run_dir(args):
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = (
        f"{args.data}_{args.train_start}-{args.train_end}_"
        f"val-{args.val_start}-{args.val_end}_seed-{args.seed}_{timestamp}"
    )
    return tune_output_root(args) / run_id


def metric_value_from_summary(summary, metric_name):
    metrics = summary.get("pre_update_metrics", {})
    if metric_name not in metrics:
        raise ValueError(f"Metric '{metric_name}' is not present in pre_update_metrics")
    value = metrics[metric_name]
    if value is None:
        raise ValueError(f"Metric '{metric_name}' is None")
    return float(value)


def rank_sum_metrics_from_summary(summary):
    return {
        metric_name: metric_value_from_summary(summary, metric_name)
        for metric_name in RANK_SUM_METRICS
    }


def average_metric_dict(metric_dicts):
    if not metric_dicts:
        raise ValueError("No metric dictionaries to aggregate")
    return {
        metric_name: sum(item[metric_name] for item in metric_dicts) / len(metric_dicts)
        for metric_name in metric_dicts[0]
    }


def tune_ratio_worker(payload):
    ratio = payload["ratio"]
    ratio_index = payload["ratio_index"]
    windows = payload["windows"]
    ratio_dir = Path(payload["ratio_dir"])
    ratio_dir.mkdir(parents=True, exist_ok=True)

    stdout_path = ratio_dir / "stdout.log"
    stderr_path = ratio_dir / "stderr.log"
    log_path = ratio_dir / "worker.log"
    ratio_summary_path = ratio_dir / "ratio_summary.json"

    with stdout_path.open("a", encoding="utf-8") as stdout_handle, stderr_path.open("a", encoding="utf-8") as stderr_handle:
        with redirect_stdout(stdout_handle), redirect_stderr(stderr_handle):
            logging.basicConfig(
                filename=log_path,
                filemode="a",
                format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                level=logging.INFO,
                force=True,
            )
            try:
                args = Namespace(**payload["args"])
                args.best_ratio = ratio
                args.one_iteration = True
                args.selection_dry_run = False
                args.one_iteration_retrain_encoder = bool(payload["retrain_encoder"])
                args.encoder_retrain_output_dir = str(ratio_dir)
                args.initial_model_root = str(ratio_dir / "initial_models")
                args.log_path = str(log_path)
                set_seed(args.seed)

                window_results = []
                window_raw_metrics = []
                for window_index, window in enumerate(windows):
                    window_start = window["start"]
                    window_end = window["end"]
                    window_args = Namespace(**vars(args))
                    window_args.test_start = window_start
                    window_args.test_end = window_end
                    window_args.summary_output = str(
                        ratio_dir / f"val_window_{window_index + 1}_{window_start}-{window_end}_summary.json"
                    )
                    paths = resolve_paths(window_args)
                    summary = run_one_iteration(window_args, paths, return_summary=True)
                    raw_metrics = rank_sum_metrics_from_summary(summary)
                    window_raw_metrics.append(raw_metrics)
                    window_results.append({
                        "window_start": window_start,
                        "window_end": window_end,
                        "window": f"{window_start}-{window_end}",
                        "summary_path": window_args.summary_output,
                        "raw_metrics": raw_metrics,
                    })

                aggregate_metrics = average_metric_dict(window_raw_metrics)
                legacy_metric_name = payload["metric_name"]
                legacy_metric_value = aggregate_metrics[legacy_metric_name]
                result = {
                    "status": "ok",
                    "ratio": ratio,
                    "ratio_index": ratio_index,
                    "metric": legacy_metric_name,
                    "metric_value": legacy_metric_value,
                    "raw_metrics": aggregate_metrics,
                    "primary_metrics_source": "pre_update_metrics",
                    "window_raw_metrics": window_raw_metrics,
                    "window_results": window_results,
                    "artifact_dir": str(ratio_dir),
                    "encoder_retraining": bool(payload["retrain_encoder"]),
                    "summary_path": str(ratio_summary_path),
                }
                write_json_summary(ratio_summary_path, result)
                return result
            except Exception as exc:
                result = {
                    "status": "failed",
                    "ratio": ratio,
                    "ratio_index": ratio_index,
                    "metric": payload["metric_name"],
                    "metric_value": None,
                    "raw_metrics": None,
                    "artifact_dir": str(ratio_dir),
                    "encoder_retraining": bool(payload["retrain_encoder"]),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "summary_path": str(ratio_summary_path),
                }
                write_json_summary(ratio_summary_path, result)
                return result


def failed_future_result(candidate, exc):
    ratio_dir = Path(candidate["ratio_dir"])
    ratio_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "status": "failed",
        "ratio": candidate["ratio"],
        "ratio_index": candidate["ratio_index"],
        "metric": candidate["metric_name"],
        "metric_value": None,
        "raw_metrics": None,
        "artifact_dir": str(ratio_dir),
        "encoder_retraining": bool(candidate["retrain_encoder"]),
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
        "summary_path": str(ratio_dir / "ratio_summary.json"),
    }
    write_json_summary(ratio_dir / "ratio_summary.json", result)
    return result


def dense_ranks(results, metric_name, direction):
    values = sorted({item["raw_metrics"][metric_name] for item in results}, reverse=(direction == "desc"))
    return {value: rank + 1 for rank, value in enumerate(values)}


def rank_sum_selection(results, ratios):
    ok_results = [item for item in results if item.get("status") == "ok"]
    if not ok_results:
        raise RuntimeError("All validation ratio candidates failed")
    index_by_ratio = {ratio: index for index, ratio in enumerate(ratios)}

    metric_ranks = {
        metric_name: dense_ranks(ok_results, metric_name, direction)
        for metric_name, direction in RANK_DIRECTIONS.items()
    }
    ranked_results = []
    for item in ok_results:
        per_metric_ranks = {
            metric_name: int(metric_ranks[metric_name][item["raw_metrics"][metric_name]])
            for metric_name in RANK_SUM_METRICS
        }
        rank_sum = int(sum(per_metric_ranks.values()))
        ranked_item = {
            **item,
            "per_metric_ranks": per_metric_ranks,
            "rank_sum": rank_sum,
        }
        ranked_results.append(ranked_item)

    ranked_results.sort(
        key=lambda item: (
            item["rank_sum"],
            index_by_ratio[item["ratio"]],
        )
    )
    best = ranked_results[0]
    tied_rank_sum = [
        item["ratio"] for item in ranked_results
        if item["rank_sum"] == best["rank_sum"]
    ]
    return best, ranked_results, {
        "primary": "smallest_rank_sum",
        "secondary": ["earlier_ratio_grid_order"],
        "legacy_tie_break": "stable sort by rank_sum preserves ratio-grid order",
        "tied_rank_sum_ratios": tied_rank_sum,
        "tie_break_applied": len(tied_rank_sum) > 1,
    }


def single_metric_selection(results, ratios, metric_name):
    ok_results = [item for item in results if item.get("status") == "ok"]
    if not ok_results:
        raise RuntimeError("All validation ratio candidates failed")
    index_by_ratio = {ratio: index for index, ratio in enumerate(ratios)}
    ranked_results = sorted(
        ok_results,
        key=lambda item: (-item["metric_value"], index_by_ratio[item["ratio"]]),
    )
    best = ranked_results[0]
    return best, ranked_results, {
        "primary": f"highest_{metric_name}",
        "secondary": ["earlier_ratio_grid_order"],
        "tied_metric_ratios": [
            item["ratio"] for item in ranked_results
            if item["metric_value"] == best["metric_value"]
        ],
        "tie_break_applied": sum(
            1 for item in ranked_results if item["metric_value"] == best["metric_value"]
        ) > 1,
    }


def select_best_ratio(results, ratios, selection_mode="rank_sum", metric_name="f1"):
    if selection_mode == "rank_sum":
        return rank_sum_selection(results, ratios)
    if selection_mode == "single_metric":
        return single_metric_selection(results, ratios, metric_name)
    raise ValueError(f"Unknown tune selection mode: {selection_mode}")


def rank_sum_self_check():
    ratios = [0.0, 0.4, 0.8]
    results = [
        {"status": "ok", "ratio": 0.0, "ratio_index": 0, "raw_metrics": {"f1": 0.80, "fnr": 0.30, "fpr": 0.30}, "metric_value": 0.80},
        {"status": "ok", "ratio": 0.4, "ratio_index": 1, "raw_metrics": {"f1": 0.70, "fnr": 0.10, "fpr": 0.20}, "metric_value": 0.70},
        {"status": "ok", "ratio": 0.8, "ratio_index": 2, "raw_metrics": {"f1": 0.75, "fnr": 0.20, "fpr": 0.10}, "metric_value": 0.75},
    ]
    best, ranked, tie_break = rank_sum_selection(results, ratios)
    by_ratio = {item["ratio"]: item for item in ranked}
    assert by_ratio[0.0]["per_metric_ranks"]["f1"] == 1
    assert by_ratio[0.4]["per_metric_ranks"]["fnr"] == 1
    assert by_ratio[0.8]["per_metric_ranks"]["fpr"] == 1
    assert by_ratio[0.8]["rank_sum"] == 5
    assert best["ratio"] == 0.8

    tie_results = [
        {"status": "ok", "ratio": 0.0, "ratio_index": 0, "raw_metrics": {"f1": 0.70, "fnr": 0.10, "fpr": 0.30}, "metric_value": 0.70},
        {"status": "ok", "ratio": 0.4, "ratio_index": 1, "raw_metrics": {"f1": 0.70, "fnr": 0.20, "fpr": 0.20}, "metric_value": 0.70},
    ]
    tie_best, tie_ranked, tie_info = rank_sum_selection(tie_results, [0.0, 0.4])
    assert tie_best["ratio"] == 0.0
    assert tie_info["tie_break_applied"] is True
    return {
        "best_ratio": best["ratio"],
        "ranked": [
            {
                "ratio": item["ratio"],
                "raw_metrics": item["raw_metrics"],
                "per_metric_ranks": item["per_metric_ranks"],
                "rank_sum": item["rank_sum"],
            }
            for item in ranked
        ],
        "tie_best_ratio": tie_best["ratio"],
        "tie_break": tie_info,
    }


def tune_validation_ratio(args):
    ratios = parse_ratio_grid(args.ratio_grid)
    windows = validation_windows(args)
    run_dir = build_tuning_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    worker_count = max(1, int(args.tune_workers))
    tuning_retrain_encoder = bool(args.tune_retrain_encoder or args.one_iteration_retrain_encoder)

    candidates = []
    for ratio_index, ratio in enumerate(ratios):
        ratio_dir = run_dir / ratio_dir_name(ratio)
        candidates.append({
            "args": vars(args),
            "ratio": ratio,
            "ratio_index": ratio_index,
            "metric_name": args.tune_metric,
            "windows": windows,
            "ratio_dir": str(ratio_dir),
            "retrain_encoder": tuning_retrain_encoder,
        })

    results = []
    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        futures = {executor.submit(tune_ratio_worker, candidate): candidate for candidate in candidates}
        for future in as_completed(futures):
            candidate = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                results.append(failed_future_result(candidate, exc))

    results.sort(key=lambda item: item["ratio_index"])
    failed = [item for item in results if item.get("status") != "ok"]
    parent_summary_path = run_dir / "tuning_summary.json"
    try:
        best, ranked_results, tie_break = select_best_ratio(
            results,
            ratios,
            selection_mode=args.tune_selection,
            metric_name=args.tune_metric,
        )
    except RuntimeError:
        parent_summary = {
            "status": "failed",
            "selection_mode": args.tune_selection,
            "ratio_grid": ratios,
            "validation_windows": windows,
            "worker_count": worker_count,
            "metric": args.tune_metric,
            "rank_metrics": list(RANK_SUM_METRICS),
            "rank_directions": RANK_DIRECTIONS,
            "primary_metrics_source": "pre_update_metrics",
            "per_ratio_results": results,
            "failed_ratios": failed,
            "selected_best_ratio": None,
            "selected_best_metric_value": None,
            "selected_best_rank_sum": None,
            "tie_break": None,
            "artifact_dir": str(run_dir),
            "encoder_retraining": tuning_retrain_encoder,
            "summary_path": str(parent_summary_path),
        }
        write_json_summary(parent_summary_path, parent_summary)
        raise

    parent_summary = {
        "status": "ok",
        "selection_mode": args.tune_selection,
        "ratio_grid": ratios,
        "validation_windows": windows,
        "worker_count": worker_count,
        "metric": args.tune_metric,
        "rank_metrics": list(RANK_SUM_METRICS),
        "rank_directions": RANK_DIRECTIONS,
        "primary_metrics_source": "pre_update_metrics",
        "per_ratio_results": results,
        "ranked_ratio_results": ranked_results,
        "failed_ratios": failed,
        "selected_best_ratio": best["ratio"],
        "selected_best_metric_value": best["metric_value"],
        "selected_best_raw_metrics": best.get("raw_metrics"),
        "selected_best_rank_sum": best.get("rank_sum"),
        "tie_break": tie_break,
        "artifact_dir": str(run_dir),
        "encoder_retraining": tuning_retrain_encoder,
        "summary_path": str(parent_summary_path),
    }
    write_json_summary(parent_summary_path, parent_summary)
    return parent_summary


if __name__ == "__main__":
    print(json.dumps(rank_sum_self_check(), indent=2, sort_keys=True))
