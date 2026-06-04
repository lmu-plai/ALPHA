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

"""Selection, dataset expansion, and one-iteration ALPHA update flow."""

from collections import Counter
from datetime import datetime
from pathlib import Path
import time

from argparse import Namespace

from alpha_data import iter_test_windows, load_data, load_pool_data, load_train_data
from alpha_eval import metric_summary
from alpha_io import PROJECT_ROOT, require_module, write_json_summary
from alpha_model import (
    build_or_load_model,
    class_count_dict,
    encode_features,
    recompute_encoded_features,
    recompute_train_features,
    refit_classifier,
    uses_raw_features,
)


def run_alpha_selection(args, classifier, encoder, train_state, pool_state):
    budget_mod = require_module("alpha.budget")
    reweight_mod = require_module("alpha.reweight")
    selector_mod = require_module("alpha.selector")
    types_mod = require_module("alpha.types")
    np_mod = require_module("numpy")

    B_oos, B_dis = budget_mod.split_budget(args.count, args.best_ratio)
    selector = selector_mod.AlphaSelector(
        classifier, encoder, args.svm_c, args.seed, args.pca_dim, args.kde_bw, args.num_neighbors
    )

    X_train = train_state["X_train"]
    y_train_binary = train_state["y_train_binary"]
    X_pool = pool_state["X_pool"]
    y_pool_binary = pool_state["y_pool_binary"]

    oos_mask = np_mod.zeros(X_pool.shape[0], dtype=bool)
    dis_mask = np_mod.zeros(X_pool.shape[0], dtype=bool)
    available_mask = np_mod.ones(X_pool.shape[0], dtype=bool)
    reweighted = False
    reweight_shape = None
    oos_remaining = B_oos
    dis_remaining = B_dis

    for stage in args.order.split("_"):
        remaining_X = X_pool[available_mask]
        remaining_y = y_pool_binary[available_mask]
        remaining_indices = np_mod.where(available_mask)[0]

        if stage == "oos":
            if oos_remaining <= 0 or remaining_X.shape[0] == 0:
                continue
            stage_mask, left = selector.select_samples(
                X_train, y_train_binary,
                remaining_X, remaining_y,
                oos_remaining,
                ratio=1.0,
                choice="oos",
                oos_mode=args.oos_mode,
                quantile=args.oos_quantile,
            )
            selected_indices = remaining_indices[stage_mask]
            oos_mask[selected_indices] = True
            available_mask[selected_indices] = False
            dis_remaining += left
            oos_remaining = 0
        elif stage == "dis":
            if dis_remaining <= 0 or remaining_X.shape[0] == 0:
                continue
            stage_mask = selector.select_samples(
                X_train, y_train_binary,
                remaining_X, remaining_y,
                args.count,
                choice="disagreement",
                quota=dis_remaining,
                dis_mode=args.dis_mode,
                B=args.dis_B,
                bootstrap_frac=args.dis_frac,
            )
            selected_indices = remaining_indices[stage_mask]
            dis_mask[selected_indices] = True
            available_mask[selected_indices] = False
            left = dis_remaining - int(stage_mask.sum())
            dis_remaining = 0
            oos_remaining += left
        elif stage == "div":
            if remaining_X.shape[0] == 0:
                continue
            train_features = types_mod.Dataset(
                X=selector._encode(X_train),
                Y=y_train_binary,
            )
            test_features = types_mod.Dataset(
                X=selector._encode(remaining_X),
                Y=remaining_y,
            )
            weights = reweight_mod.Reweight(
                algorithm="NNW",
                num_neighbors=args.num_neighbors,
            ).reweighting(train_features, test_features)
            reweight_shape = tuple(weights.shape)
            reweighted = True
        else:
            raise ValueError(f"Unknown stage in order: {stage}")

    selected_mask = oos_mask | dis_mask
    return {
        "B_oos": B_oos,
        "B_dis": B_dis,
        "oos_mask": oos_mask,
        "disagreement_mask": dis_mask,
        "selected_mask": selected_mask,
        "oos_selected": int(oos_mask.sum()),
        "disagreement_selected": int(dis_mask.sum()),
        "total_selected": int(selected_mask.sum()),
        "reweighted": reweighted,
        "reweight_shape": reweight_shape,
    }


def print_selection_summary(args, data_state, model_state, pool_features, selection):
    print("Selection dry-run summary:")
    print(f"  pool window: {data_state['pool_start']} to {data_state['pool_end']}")
    print(f"  encoder checkpoint: {model_state['encoder_path']}")
    print(f"  train feature shape: {tuple(model_state['X_train_feat'].shape)}")
    print(f"  pool/test feature shape: {tuple(pool_features.shape)}")
    print(f"  budget split: oos={selection['B_oos']}, disagreement={selection['B_dis']}")
    print(f"  OOS selected samples: {selection['oos_selected']}")
    print(f"  disagreement selected samples: {selection['disagreement_selected']}")
    print(f"  total selected samples: {selection['total_selected']}")
    if selection["reweighted"]:
        print(f"  reweighting computed: yes, shape={selection['reweight_shape']}")
    else:
        print("  reweighting computed: no")


def split_train_pool_state(data_state, model_state, pool_features):
    np_mod = require_module("numpy")
    train_state = build_train_state(data_state, model_state)
    pool_state = build_pool_state(data_state, pool_features, np_mod)
    return train_state, pool_state


def build_train_state(data_state, model_state):
    np_mod = require_module("numpy")
    y_mapping = {}
    for label in np_mod.unique(data_state["y_train"]):
        y_mapping[label] = label

    return {
        "X_train": data_state["X_train"],
        "X_train_feat": model_state["X_train_feat"],
        "y_train": data_state["y_train"],
        "y_train_binary": data_state["y_train_binary"],
        "all_train_family": data_state["all_train_family"],
        "new_y_mapping": y_mapping,
    }


def build_pool_state(data_state, pool_features, np_mod=None):
    if np_mod is None:
        np_mod = require_module("numpy")
    return {
        "X_pool": data_state["X_pool"],
        "X_pool_feat": pool_features,
        "y_pool": data_state["y_pool"],
        "y_pool_binary": data_state["y_pool_binary"],
        "all_pool_family": data_state["all_pool_family"],
        "pool_indices": np_mod.arange(data_state["X_pool"].shape[0]),
        "pool_start": data_state["pool_start"],
        "pool_end": data_state["pool_end"],
    }


def predict_with_scores(classifier, X):
    np_mod = require_module("numpy")
    y_pred = classifier.predict(X)
    if hasattr(classifier, "predict_proba"):
        scores = classifier.predict_proba(X)
    else:
        decision = classifier.decision_function(X).reshape(-1, 1)
        proba_1 = 1.0 / (1.0 + np_mod.exp(-decision))
        scores = np_mod.hstack([1 - proba_1, proba_1])
    return y_pred, scores


def select_oos_from_features(args, train_state, pool_state, budget):
    np_mod = require_module("numpy")
    oos_mod = require_module("alpha.oos")
    types_mod = require_module("alpha.types")

    n_pool = pool_state["X_pool_feat"].shape[0]
    stage_mask = np_mod.zeros(n_pool, dtype=bool)
    if budget <= 0 or n_pool == 0:
        return stage_mask, int(budget)

    curr_budget = int(n_pool * 0.95) if budget > n_pool else int(budget)
    curr_budget = max(0, curr_budget)
    relabeled = min(curr_budget, max(0, int(round(curr_budget * 1.0))))
    if relabeled <= 0:
        return stage_mask, curr_budget

    train_features = types_mod.Dataset(
        X=train_state["X_train_feat"],
        Y=train_state["y_train_binary"],
    )
    pool_features = types_mod.Dataset(
        X=pool_state["X_pool_feat"],
        Y=pool_state["y_pool_binary"],
    )
    stage_mask = oos_mod.OOSRelabel(
        algorithm="kmeans",
        count=relabeled,
        mode=args.oos_mode,
        q=args.oos_quantile,
        seed=args.seed,
        pca_dim=args.pca_dim,
        kde_bw=args.kde_bw,
    ).relabel(train_features, pool_features)
    left = curr_budget - int(stage_mask.sum())
    return stage_mask, left


def select_disagreement_from_features(args, classifier, train_state, pool_state, quota):
    np_mod = require_module("numpy")
    disagreement_mod = require_module("alpha.disagreement")
    types_mod = require_module("alpha.types")

    n_pool = pool_state["X_pool_feat"].shape[0]
    stage_mask = np_mod.zeros(n_pool, dtype=bool)
    if quota <= 0 or n_pool == 0:
        return stage_mask

    train_features = types_mod.Dataset(
        X=train_state["X_train_feat"],
        Y=train_state["y_train_binary"],
    )
    pool_features = types_mod.Dataset(
        X=pool_state["X_pool_feat"],
        Y=pool_state["y_pool_binary"],
    )
    return disagreement_mod.Disagreement(
        classifier,
        quota=int(quota),
        mode=args.dis_mode,
        B=args.dis_B,
        bootstrap_frac=args.dis_frac,
        random_state=args.seed,
    ).relabel_by_disagreement(pool_features, train_features)


def selected_sample_records(stage, pool_state, mask, y_pred, pred_scores):
    selected = []
    for count, idx in enumerate(require_module("numpy").where(mask)[0]):
        pred_label = int(y_pred[idx])
        score_value = pred_scores[idx]
        if getattr(score_value, "ndim", 0) > 0:
            score = float(score_value[pred_label])
        else:
            score = float(score_value)
        selected.append({
            "stage": stage,
            "stage_count": int(count),
            "current_pool_index": int(idx),
            "original_pool_index": int(pool_state["pool_indices"][idx]),
            "true_binary": int(pool_state["y_pool_binary"][idx]),
            "true_label": int(pool_state["y_pool"][idx]),
            "predicted_binary": pred_label,
            "predicted_score": score,
            "family": str(pool_state["all_pool_family"][idx]),
        })
    return selected


def expand_dataset_after_selection(args, train_state, pool_state, mask):
    np_mod = require_module("numpy")
    selected_count = int(mask.sum())
    if selected_count == 0:
        return {
            "selected_count": 0,
            "updated_train_size": int(train_state["X_train"].shape[0]),
            "remaining_pool_size": int(pool_state["X_pool"].shape[0]),
            "new_family_count": 0,
            "new_families": [],
            "unique_selected_families": [],
        }

    selected_families = [str(item) for item in pool_state["all_pool_family"][mask]]
    train_families = set(str(item) for item in train_state["all_train_family"].flatten())
    family_counts = Counter(selected_families)
    new_families = sorted(set(selected_families) - train_families)
    new_family_count = int(sum(family_counts[fam] for fam in new_families))

    train_state["X_train"] = np_mod.concatenate(
        (train_state["X_train"], pool_state["X_pool"][mask]), axis=0
    )
    train_state["X_train_feat"] = np_mod.concatenate(
        (train_state["X_train_feat"], pool_state["X_pool_feat"][mask]), axis=0
    )
    train_state["y_train_binary"] = np_mod.concatenate(
        (train_state["y_train_binary"], pool_state["y_pool_binary"][mask]), axis=0
    )

    original_y = pool_state["y_pool"][mask]
    new_y = np_mod.copy(original_y)
    new_label = int(np_mod.max(train_state["y_train"])) + 1
    for idx, label in enumerate(original_y):
        mapped = train_state["new_y_mapping"].get(label)
        if mapped is not None:
            new_y[idx] = mapped
        else:
            train_state["new_y_mapping"][label] = new_label
            new_y[idx] = new_label
            new_label += 1
    train_state["y_train"] = np_mod.concatenate((train_state["y_train"], new_y), axis=0)
    train_state["all_train_family"] = np_mod.concatenate(
        (train_state["all_train_family"], pool_state["all_pool_family"][mask]), axis=0
    )

    keep_mask = ~mask
    pool_state["X_pool"] = pool_state["X_pool"][keep_mask]
    pool_state["X_pool_feat"] = pool_state["X_pool_feat"][keep_mask]
    pool_state["y_pool"] = pool_state["y_pool"][keep_mask]
    pool_state["y_pool_binary"] = pool_state["y_pool_binary"][keep_mask]
    pool_state["all_pool_family"] = pool_state["all_pool_family"][keep_mask]
    pool_state["pool_indices"] = pool_state["pool_indices"][keep_mask]

    return {
        "selected_count": selected_count,
        "updated_train_size": int(train_state["X_train"].shape[0]),
        "remaining_pool_size": int(pool_state["X_pool"].shape[0]),
        "new_family_count": new_family_count,
        "new_families": new_families,
        "unique_selected_families": sorted(family_counts.keys()),
    }


def normalized_lr_decay_epochs(args):
    if not isinstance(args.lr_decay_epochs, str):
        return args.lr_decay_epochs
    start_epoch, end_epoch, step = args.lr_decay_epochs.split(",")
    return list(range(int(start_epoch), int(end_epoch), int(step)))


def encoder_retrain_checkpoint_path(args, stage, retrain_index):
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    filename = (
        f"{args.data}_{args.train_start}-{args.train_end}_"
        f"test-{args.test_start}_stage-{stage}_{retrain_index}_"
        f"seed-{args.seed}_{timestamp}_encoder_retrain.pth"
    )
    output_dir = Path(getattr(args, "encoder_retrain_output_dir", PROJECT_ROOT / "alpha_refactor_runs"))
    return (output_dir / filename).resolve()


def retrain_encoder(args, encoder, train_state, stage, retrain_index):
    if uses_raw_features(args):
        return encoder, {
            "stage": stage,
            "performed": False,
            "reason": "raw_feature_mode",
            "message": "Raw feature mode skips encoder retraining and refits only the classifier.",
        }
    if args.encoder is None:
        return encoder, {
            "stage": stage,
            "performed": False,
            "reason": "encoder_disabled",
        }

    train_mod = require_module("hcc_wrappers.train")
    utils_mod = require_module("hcc_wrappers.utils")
    torch_mod = require_module("torch")

    if args.al_optimizer is None:
        optimizer_name = args.optimizer
    else:
        optimizer_name = args.al_optimizer

    if optimizer_name == "adam":
        optimizer_func = torch_mod.optim.Adam
    elif optimizer_name == "sgd":
        optimizer_func = torch_mod.optim.SGD
    else:
        raise ValueError(f"Unsupported active-learning optimizer: {optimizer_name}")

    checkpoint_path = encoder_retrain_checkpoint_path(args, stage, retrain_index)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    optimizer = optimizer_func(encoder.parameters(), lr=args.warm_learning_rate)
    original_lr_decay_epochs = args.lr_decay_epochs
    args.lr_decay_epochs = normalized_lr_decay_epochs(args)
    start_time = time.time()
    try:
        encoder = train_mod.train_encoder(
            args,
            encoder,
            train_state["X_train"],
            train_state["y_train"],
            train_state["y_train_binary"],
            optimizer,
            args.al_epochs,
            str(checkpoint_path),
            weight=None,
            adjust=True,
            warm=not args.cold_start,
            save_best_loss=False,
        )
    finally:
        args.lr_decay_epochs = original_lr_decay_epochs

    utils_mod.save_model(encoder, optimizer, args, args.al_epochs, str(checkpoint_path))
    elapsed = time.time() - start_time
    return encoder, {
        "stage": stage,
        "performed": True,
        "optimizer": optimizer_name,
        "warm_learning_rate": float(args.warm_learning_rate),
        "epochs": int(args.al_epochs),
        "warm_start": not bool(args.cold_start),
        "training_input_size": int(train_state["X_train"].shape[0]),
        "class_counts": class_count_dict(train_state["y_train_binary"]),
        "checkpoint_path": str(checkpoint_path),
        "elapsed_seconds": float(elapsed),
    }


def reweight_and_refit_classifier(args, classifier, train_state, pool_state):
    reweight_mod = require_module("alpha.reweight")
    types_mod = require_module("alpha.types")
    if pool_state["X_pool_feat"].shape[0] == 0:
        return classifier, {
            "computed": False,
            "reason": "pool_empty",
            "shape": None,
        }, None

    train_features = types_mod.Dataset(
        X=train_state["X_train_feat"],
        Y=train_state["y_train_binary"],
    )
    pool_features = types_mod.Dataset(
        X=pool_state["X_pool_feat"],
        Y=pool_state["y_pool_binary"],
    )
    weights = reweight_mod.Reweight(
        algorithm="NNW",
        num_neighbors=args.num_neighbors,
    ).reweighting(train_features, pool_features)
    classifier, counts = refit_classifier(
        args, classifier, train_state, sample_weight=weights, context="reweight"
    )
    return classifier, {
        "computed": True,
        "shape": list(weights.shape),
        "min": float(weights.min()),
        "max": float(weights.max()),
        "mean": float(weights.mean()),
    }, counts


def one_iteration_summary_path(args):
    if args.summary_output:
        path = Path(args.summary_output).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = (
        f"{args.data}_{args.train_start}-{args.train_end}_"
        f"test-{args.test_start}_cnt-{args.count}_ratio-{args.best_ratio}_"
        f"seed-{args.seed}_{timestamp}"
    )
    return (PROJECT_ROOT / "alpha_refactor_runs" / f"{run_id}_one_iteration_summary.json").resolve()


def run_window_update(
    args,
    paths,
    data_state,
    model_state,
    train_state,
    pool_state,
    classifier,
    encoder,
    summary_path,
    mode="one-iteration",
    retrain_index_start=0,
):
    budget_mod = require_module("alpha.budget")

    window_start_time = time.time()
    initial_train_size = int(train_state["X_train"].shape[0])
    initial_pool_size = int(pool_state["X_pool"].shape[0])
    pre_metrics = metric_summary(classifier, pool_state["X_pool_feat"], pool_state["y_pool_binary"])

    B_oos, B_dis = budget_mod.split_budget(args.count, args.best_ratio)
    oos_remaining = B_oos
    dis_remaining = B_dis
    stage_results = []
    selected_records = []
    refit_counts = [{"stage": "initial", "class_counts": model_state["fit_class_counts"]}]
    reweight_summary = {"computed": False, "shape": None}
    encoder_retrain_summary = {
        "requested": bool(args.one_iteration_retrain_encoder),
        "legacy_encoder_retrain_flag": bool(args.encoder_retrain),
        "performed": False,
        "mode": (
            "raw-feature-classifier-only"
            if uses_raw_features(args)
            else "encoder-retrain-enabled" if args.one_iteration_retrain_encoder
            else "classifier-update-only"
        ),
        "events": [],
        "note": (
            "Raw feature mode skips encoder loading/retraining; otherwise --encoder-retrain alone is ignored "
            "in the bounded runner and --one-iteration-retrain-encoder controls retraining."
        ),
    }
    retrain_index = retrain_index_start

    for stage in args.order.split("_"):
        if stage == "oos":
            if oos_remaining <= 0 or pool_state["X_pool"].shape[0] == 0:
                stage_results.append({
                    "stage": stage,
                    "requested": int(oos_remaining),
                    "selected": 0,
                    "skipped": True,
                })
                continue

            y_pred, pred_scores = predict_with_scores(classifier, pool_state["X_pool_feat"])
            mask, _left_from_core = select_oos_from_features(args, train_state, pool_state, oos_remaining)
            records = selected_sample_records(stage, pool_state, mask, y_pred, pred_scores)
            selected_records.extend(records)
            expansion = expand_dataset_after_selection(args, train_state, pool_state, mask)
            actual_oos = expansion["selected_count"]
            feature_shapes = None
            retrain_event = None

            if actual_oos > 0:
                if args.one_iteration_retrain_encoder:
                    retrain_index += 1
                    encoder, retrain_event = retrain_encoder(args, encoder, train_state, stage, retrain_index)
                    encoder_retrain_summary["events"].append(retrain_event)
                    encoder_retrain_summary["performed"] = (
                        encoder_retrain_summary["performed"] or retrain_event["performed"]
                    )
                    feature_shapes = recompute_encoded_features(args, encoder, train_state, pool_state)
                else:
                    before_shape = list(train_state["X_train_feat"].shape)
                    recompute_train_features(args, encoder, train_state)
                    feature_shapes = {
                        "before": {"train": before_shape, "pool": list(pool_state["X_pool_feat"].shape)},
                        "after": {
                            "train": list(train_state["X_train_feat"].shape),
                            "pool": list(pool_state["X_pool_feat"].shape),
                        },
                    }
                classifier, counts = refit_classifier(args, classifier, train_state, context="oos")
                refit_counts.append({"stage": stage, "class_counts": counts})

            left = oos_remaining - actual_oos
            oos_remaining = 0
            dis_remaining += left
            stage_results.append({
                "stage": stage,
                "requested": int(B_oos),
                "selected": int(actual_oos),
                "left_to_disagreement": int(left),
                "encoder_retraining": retrain_event,
                "classifier_refit": "after_encoder_retraining" if retrain_event and retrain_event["performed"] else "after_expansion",
                "feature_shapes": feature_shapes,
                **expansion,
            })

        elif stage == "dis":
            if dis_remaining <= 0 or pool_state["X_pool"].shape[0] == 0:
                stage_results.append({
                    "stage": stage,
                    "requested": int(dis_remaining),
                    "selected": 0,
                    "skipped": True,
                })
                continue

            y_pred, pred_scores = predict_with_scores(classifier, pool_state["X_pool_feat"])
            mask = select_disagreement_from_features(args, classifier, train_state, pool_state, dis_remaining)
            records = selected_sample_records(stage, pool_state, mask, y_pred, pred_scores)
            selected_records.extend(records)
            expansion = expand_dataset_after_selection(args, train_state, pool_state, mask)
            actual_dis = expansion["selected_count"]
            feature_shapes = None
            retrain_event = None

            if actual_dis > 0:
                if args.one_iteration_retrain_encoder:
                    retrain_index += 1
                    encoder, retrain_event = retrain_encoder(args, encoder, train_state, stage, retrain_index)
                    encoder_retrain_summary["events"].append(retrain_event)
                    encoder_retrain_summary["performed"] = (
                        encoder_retrain_summary["performed"] or retrain_event["performed"]
                    )
                    feature_shapes = recompute_encoded_features(args, encoder, train_state, pool_state)
                else:
                    before_shape = list(train_state["X_train_feat"].shape)
                    recompute_train_features(args, encoder, train_state)
                    feature_shapes = {
                        "before": {"train": before_shape, "pool": list(pool_state["X_pool_feat"].shape)},
                        "after": {
                            "train": list(train_state["X_train_feat"].shape),
                            "pool": list(pool_state["X_pool_feat"].shape),
                        },
                    }
                classifier, counts = refit_classifier(args, classifier, train_state, context="disagreement")
                refit_counts.append({"stage": stage, "class_counts": counts})

            left = dis_remaining - actual_dis
            dis_remaining = 0
            oos_remaining += left
            stage_results.append({
                "stage": stage,
                "requested": int(B_dis),
                "selected": int(actual_dis),
                "left_to_oos": int(left),
                "encoder_retraining": retrain_event,
                "classifier_refit": "after_encoder_retraining" if retrain_event and retrain_event["performed"] else "after_expansion",
                "feature_shapes": feature_shapes,
                **expansion,
            })

        elif stage == "div":
            classifier, reweight_summary, counts = reweight_and_refit_classifier(
                args, classifier, train_state, pool_state
            )
            if counts is not None:
                refit_counts.append({"stage": "div_reweight", "class_counts": counts})
            stage_results.append({
                "stage": stage,
                "selected": 0,
                "reweighting": reweight_summary,
                "updated_train_size": int(train_state["X_train"].shape[0]),
                "remaining_pool_size": int(pool_state["X_pool"].shape[0]),
            })
        else:
            raise ValueError(f"Unknown stage in order: {stage}")

    oos_selected = sum(
        item.get("selected", 0) for item in stage_results if item.get("stage") == "oos"
    )
    disagreement_selected = sum(
        item.get("selected", 0) for item in stage_results if item.get("stage") == "dis"
    )
    runtime_seconds = time.time() - window_start_time
    summary = {
        "mode": mode,
        "classifier_update_only": not bool(args.one_iteration_retrain_encoder),
        "pool_window": f"{data_state['pool_start']}-{data_state['pool_end']}",
        "window_start": data_state["pool_start"],
        "window_end": data_state["pool_end"],
        "feature_space": model_state.get("feature_space", "encoded"),
        "encoder_checkpoint": str(model_state["encoder_path"]) if model_state["encoder_path"] is not None else None,
        "data_root": str(paths["data_root"]),
        "dataset": args.data,
        "fixed_ratio": float(args.best_ratio),
        "ratio_used": float(args.best_ratio),
        "budget": {
            "total": int(args.count),
            "oos": int(B_oos),
            "disagreement": int(B_dis),
        },
        "debug_limits": {
            "max_train_samples": args.max_train_samples,
            "max_pool_samples": args.max_pool_samples,
            "note": "Debug limits are active when non-null; omit them for full-data experiments.",
        },
        "sizes": {
            "initial_train": initial_train_size,
            "initial_pool": initial_pool_size,
            "updated_train": int(train_state["X_train"].shape[0]),
            "remaining_pool": int(pool_state["X_pool"].shape[0]),
        },
        "selected_counts": {
            "total": int(len(selected_records)),
            "oos": int(oos_selected),
            "disagreement": int(disagreement_selected),
        },
        "selected_samples": {
            "total": int(len(selected_records)),
            "records": selected_records,
        },
        "stage_results": stage_results,
        "pre_update_metrics": pre_metrics,
        "primary_metrics_source": "pre_update_metrics",
        "refit_class_counts": refit_counts,
        "reweighting": reweight_summary,
        "encoder_retraining": encoder_retrain_summary,
        "runtime_seconds": float(runtime_seconds),
        "known_behavior_differences": [
            "Validation ratio tuning is available only through the refactor-only runner path; legacy tuning artifacts are not reproduced.",
            "Encoder retraining runs only when --one-iteration-retrain-encoder is passed; --encoder-retrain alone is ignored in this bounded mode.",
            "The full legacy CSV/sample/stat artifacts are not reproduced; this mode writes one JSON summary.",
            "Updated classifier checkpoints are not written; encoder retrain checkpoints are written only under alpha_refactor_runs/.",
        ],
    }
    write_json_summary(summary_path, summary)
    return {
        "summary": summary,
        "classifier": classifier,
        "encoder": encoder,
        "retrain_index": retrain_index,
    }


def run_one_iteration(args, paths, return_summary=False):
    data_state = load_data(args, paths)
    model_state = build_or_load_model(args, paths, data_state)
    pool_features = encode_features(args, model_state["encoder"], data_state["X_pool"])
    train_state, pool_state = split_train_pool_state(data_state, model_state, pool_features)
    summary_path = one_iteration_summary_path(args)
    result = run_window_update(
        args,
        paths,
        data_state,
        model_state,
        train_state,
        pool_state,
        model_state["classifier"],
        model_state["encoder"],
        summary_path,
        mode="one-iteration",
    )
    summary = result["summary"]
    print("One-iteration ALPHA update summary:")
    print(f"  pool window: {summary['pool_window']}")
    print(f"  selected samples: {summary['selected_samples']['total']}")
    print(f"  updated training size: {summary['sizes']['updated_train']}")
    print(f"  remaining pool/test size: {summary['sizes']['remaining_pool']}")
    print(f"  reweighting computed: {summary['reweighting']['computed']}")
    print(f"  summary path: {summary_path}")
    if return_summary:
        return summary
    return 0


def monthly_run_dir(args):
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = (
        f"{args.data}_{args.train_start}-{args.train_end}_"
        f"test-{args.test_start}-{args.test_end}_cnt-{args.count}_"
        f"ratio-{args.best_ratio}_seed-{args.seed}_{timestamp}"
    )
    return (PROJECT_ROOT / "alpha_refactor_runs" / "monthly" / run_id).resolve()


def average_metric_list(metric_summaries):
    if not metric_summaries:
        return {}
    keys = sorted(metric_summaries[0].keys())
    averages = {}
    for key in keys:
        values = [item.get(key) for item in metric_summaries if item.get(key) is not None]
        if values:
            averages[key] = float(sum(values) / len(values))
        else:
            averages[key] = None
    return averages


def format_pre_metrics_for_log(metrics):
    def fmt(key):
        value = metrics.get(key)
        return "NA" if value is None else f"{float(value):.4f}"

    return (
        f"pre: F1={fmt('f1')} ACC={fmt('accuracy')} "
        f"TPR={fmt('tpr')} TNR={fmt('tnr')} "
        f"FPR={fmt('fpr')} FNR={fmt('fnr')} PREC={fmt('precision')}"
    )


def compact_tuning_summary(tuning_summary):
    if tuning_summary is None:
        return None

    return {
        "status": tuning_summary.get("status"),
        "selection_mode": tuning_summary.get("selection_mode"),
        "selected_best_ratio": tuning_summary.get("selected_best_ratio"),
        "selected_best_metric_value": tuning_summary.get("selected_best_metric_value"),
        "selected_best_raw_metrics": tuning_summary.get("selected_best_raw_metrics"),
        "selected_best_rank_sum": tuning_summary.get("selected_best_rank_sum"),
        "metric": tuning_summary.get("metric"),
        "primary_metrics_source": tuning_summary.get("primary_metrics_source"),
        "tie_break": tuning_summary.get("tie_break"),
        "artifact_dir": tuning_summary.get("artifact_dir"),
        "summary_path": tuning_summary.get("summary_path"),
        "note": "Detailed tuning per-ratio and per-window results are kept in the tuning summary artifact.",
    }


def run_monthly(args, paths, ratio_source="fixed", tuning_summary=None):
    run_dir = monthly_run_dir(args)
    windows_dir = run_dir / "windows"
    checkpoints_dir = run_dir / "checkpoints"
    windows_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    args.initial_model_root = str(checkpoints_dir / "initial_model")

    train_data = load_train_data(args, paths)
    model_state = build_or_load_model(args, paths, train_data)
    train_state = build_train_state(train_data, model_state)
    classifier = model_state["classifier"]
    encoder = model_state["encoder"]
    retrain_index = 0

    window_summaries = []
    errors = []
    run_start = time.time()
    windows = list(iter_test_windows(args))
    if not windows:
        raise ValueError("No monthly test windows generated")

    print("Starting monthly ALPHA run")
    print(f"  windows: {len(windows)}")
    print(f"  ratio source: {ratio_source}, best-ratio={args.best_ratio}")
    print(f"  artifact dir: {run_dir}")
    if args.max_train_samples is not None or args.max_pool_samples is not None:
        print("  debug limits are active; omit max-train/max-pool for full-data experiments")

    for window_index, (window_start, window_end) in enumerate(windows, start=1):
        window_args = Namespace(**vars(args))
        window_args.test_start = window_start
        window_args.test_end = window_end
        window_args.encoder_retrain_output_dir = str(checkpoints_dir / f"{window_start}-{window_end}")
        window_summary_path = windows_dir / f"{window_index:03d}_{window_start}-{window_end}.json"

        try:
            pool_data = load_pool_data(window_args, paths, window_start, window_end)
            pool_features = encode_features(window_args, encoder, pool_data["X_pool"])
            pool_state = build_pool_state(pool_data, pool_features)
            result = run_window_update(
                window_args,
                paths,
                pool_data,
                model_state,
                train_state,
                pool_state,
                classifier,
                encoder,
                window_summary_path,
                mode="monthly-window",
                retrain_index_start=retrain_index,
            )
            classifier = result["classifier"]
            encoder = result["encoder"]
            retrain_index = result["retrain_index"]
            summary = result["summary"]
            summary["window_index"] = window_index
            summary["ratio_source"] = ratio_source
            summary["monthly_run_dir"] = str(run_dir)
            write_json_summary(window_summary_path, summary)
            window_summaries.append(summary)
            print(
                f"  window {window_index}/{len(windows)} {window_start}-{window_end}: "
                f"selected={summary['selected_counts']['total']} "
                f"train={summary['sizes']['initial_train']}->{summary['sizes']['updated_train']} "
                f"remaining_pool={summary['sizes']['remaining_pool']} "
                f"{format_pre_metrics_for_log(summary['pre_update_metrics'])}"
            )
        except Exception as exc:
            error = {
                "window_index": window_index,
                "window_start": window_start,
                "window_end": window_end,
                "error": f"{type(exc).__name__}: {exc}",
            }
            errors.append(error)
            if not args.continue_on_window_error:
                write_json_summary(run_dir / "summary.json", {
                    "status": "failed",
                    "args": vars(args),
                    "ratio_source": ratio_source,
                    "selected_ratio": float(args.best_ratio),
                    "tuning_summary": compact_tuning_summary(tuning_summary),
                    "completed_windows": len(window_summaries),
                    "errors": errors,
                    "artifact_dir": str(run_dir),
                    "windows_dir": str(windows_dir),
                })
                raise

    pre_metric_list = [summary["pre_update_metrics"] for summary in window_summaries]
    compact_tuning = compact_tuning_summary(tuning_summary)
    overall_summary = {
        "status": "ok" if not errors else "partial",
        "args": vars(args),
        "ratio_source": ratio_source,
        "selected_ratio": float(args.best_ratio),
        "tuning_summary": compact_tuning,
        "num_windows": len(window_summaries),
        "requested_windows": [{"start": start, "end": end} for start, end in windows],
        "window_summaries": [
            {
                "window_index": summary["window_index"],
                "window_start": summary["window_start"],
                "window_end": summary["window_end"],
                "summary_path": str(windows_dir / f"{summary['window_index']:03d}_{summary['window_start']}-{summary['window_end']}.json"),
                "pre_update_metrics": summary["pre_update_metrics"],
                "selected_counts": summary["selected_counts"],
                "sizes": summary["sizes"],
            }
            for summary in window_summaries
        ],
        "average_pre_update_metrics": average_metric_list(pre_metric_list),
        "primary_average_metrics_source": "pre_update_metrics",
        "artifact_dir": str(run_dir),
        "windows_dir": str(windows_dir),
        "checkpoints_dir": str(checkpoints_dir),
        "errors": errors,
        "runtime_seconds": float(time.time() - run_start),
    }
    write_json_summary(run_dir / "summary.json", overall_summary)
    print("Monthly ALPHA run summary:")
    print(f"  completed windows: {overall_summary['num_windows']}")
    print(f"  summary path: {run_dir / 'summary.json'}")
    return 0
