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

"""Model construction, feature encoding, and classifier fit helpers."""

from collections import Counter
import logging
from pathlib import Path

from alpha_io import PROJECT_ROOT, require_module


def class_count_dict(y):
    return {str(label): int(count) for label, count in Counter(list(y)).items()}


def require_two_svc_classes(y, context):
    counts = class_count_dict(y)
    logging.debug("%s SVC class counts before fit: %s", context, counts)
    if len(counts) < 2:
        raise ValueError(
            f"{context} SVC fit requires at least two classes; got class counts {counts}. "
            "Increase/remove debug slicing or choose a slice containing both classes."
        )
    return counts


def model_dir_for(args, paths):
    run_tag = "_".join(args.data.split("_")[3:])
    if args.train_start != args.train_end:
        train_dataset_name = f"{args.train_start}to{args.train_end}"
    else:
        train_dataset_name = f"{args.train_start}"
    return paths["model_root"] / train_dataset_name / run_tag / str(args.seed)


def model_dir_for_root(args, model_root):
    run_tag = "_".join(args.data.split("_")[3:])
    if args.train_start != args.train_end:
        train_dataset_name = f"{args.train_start}to{args.train_end}"
    else:
        train_dataset_name = f"{args.train_start}"
    return Path(model_root) / train_dataset_name / run_tag / str(args.seed)


def dims_str(dims):
    return str(dims).replace(" ", "").replace(",", "-").replace("[", "").replace("]", "")


def encoder_checkpoint_path(args, model_dir, encoder_name, enc_dims=None, mlp_dims=None):
    if args.encoder == "mlp":
        mlp_dims_text = dims_str(mlp_dims)
        return model_dir / (
            f"MLP_{mlp_dims_text}_feat_{args.cls_feat}"
            f"_dropout{args.mlp_dropout}"
            f"_{args.optimizer}_{args.scheduler}"
            f"_lr{args.mlp_lr}"
            f"_b{args.mlp_batch_size}_e{args.mlp_epochs}_mdate{args.mdate}.pth"
        )

    enc_dims_text = dims_str(enc_dims)
    return model_dir / (
        f"{encoder_name}_{enc_dims_text}_{args.loss_func}"
        f"_{args.sampler}_b{args.bsize}_e{args.epochs}_mdate{args.mdate}.pth"
    )


def uses_raw_features(args):
    return args.cls_feat in ("raw", "input") or args.encoder in (None, "none")


def require_raw_matrix(X, context):
    if not hasattr(X, "shape") or len(X.shape) != 2:
        raise ValueError(
            f"{context} raw feature mode requires a 2D feature matrix; "
            f"got shape={getattr(X, 'shape', None)}"
        )


def normalized_lr_decay_epochs(args):
    if not isinstance(args.lr_decay_epochs, str):
        return args.lr_decay_epochs
    start_epoch, end_epoch, step = args.lr_decay_epochs.split(",")
    return list(range(int(start_epoch), int(end_epoch), int(step)))


def initial_encoder_train_path(args, paths, encoder_name, enc_dims=None, mlp_dims=None):
    root = getattr(args, "initial_model_root", None)
    if root is None:
        root = PROJECT_ROOT / "alpha_refactor_runs" / "initial_models"
    model_dir = model_dir_for_root(args, Path(root).expanduser().resolve())
    return encoder_checkpoint_path(args, model_dir, encoder_name, enc_dims=enc_dims, mlp_dims=mlp_dims)


def train_initial_encoder(args, encoder, optimizer, enc_model_path, X_train, y_train, y_train_binary):
    train_mod = require_module("hcc_wrappers.train")
    utils_mod = require_module("hcc_wrappers.utils")
    np_mod = require_module("numpy")

    X_train_final = X_train
    y_train_final = y_train
    y_train_binary_final = y_train_binary

    if args.encoder == "simple-enc-mlp":
        counted_y_train = Counter(y_train)
        singleton_families = [family for family, count in counted_y_train.items() if count == 1]
        if singleton_families:
            keep_indices = [
                index for index, family in enumerate(y_train)
                if family not in singleton_families
            ]
            X_train_final = np_mod.array([X_train[index] for index in keep_indices])
            y_train_final = np_mod.array([y_train[index] for index in keep_indices])
            y_train_binary_final = np_mod.array([y_train_binary[index] for index in keep_indices])
            logging.info(
                "Initial encoder training removed %d singleton-family rows; train shape is now %s",
                len(y_train) - len(y_train_final),
                getattr(X_train_final, "shape", None),
            )

    enc_model_path.parent.mkdir(parents=True, exist_ok=True)
    logging.info("Training missing initial encoder checkpoint: %s", enc_model_path)
    original_lr_decay_epochs = args.lr_decay_epochs
    args.lr_decay_epochs = normalized_lr_decay_epochs(args)
    try:
        encoder = train_mod.train_encoder(
            args,
            encoder,
            X_train_final,
            y_train_final,
            y_train_binary_final,
            optimizer,
            args.epochs,
            str(enc_model_path),
            adjust=True,
            save_best_loss=False,
            save_snapshot=args.snapshot,
        )
    finally:
        args.lr_decay_epochs = original_lr_decay_epochs
    utils_mod.save_model(encoder, optimizer, args, args.epochs, str(enc_model_path))
    logging.info("Saved initial encoder checkpoint: %s", enc_model_path)
    return encoder


def build_or_load_model(args, paths, data_state):
    svm_mod = require_module("sklearn.svm")

    X_train = data_state["X_train"]
    y_train = data_state["y_train"]
    y_train_binary = data_state["y_train_binary"]
    require_raw_matrix(X_train, "initial")

    if uses_raw_features(args):
        if args.encoder == "none":
            logging.info("Raw feature mode: skipping encoder construction and checkpoint loading.")
        X_train_feat = X_train
        if args.classifier != "svm":
            raise NotImplementedError("Raw feature mode currently supports the canonical SVM classifier path only.")
        fit_class_counts = require_two_svc_classes(y_train_binary, "initial")
        classifier = svm_mod.SVC(
            kernel="linear", C=args.svm_c, gamma="scale", probability=True, random_state=args.seed
        ).fit(X_train_feat, y_train_binary)
        return {
            "encoder": None,
            "classifier": classifier,
            "encoder_path": None,
            "X_train_feat": X_train_feat,
            "fit_class_counts": fit_class_counts,
            "feature_space": "raw",
        }

    model_mod = require_module("hcc_wrappers.model")
    utils_mod = require_module("hcc_wrappers.utils")
    torch_mod = require_module("torch")

    num_features = X_train.shape[1]
    num_classes = len(set(y_train.tolist()))
    bin_num_classes = 2

    if args.encoder == "simple-enc-mlp":
        enc_dims = utils_mod.get_model_dims("Encoder", num_features, args.enc_hidden, num_classes)
        mlp_dims = utils_mod.get_model_dims("MLP", enc_dims[-1], args.mlp_hidden, bin_num_classes)
        encoder = model_mod.SimpleEncClassifier(enc_dims, mlp_dims)
        encoder_name = "simple_enc_classifier"
    elif args.encoder == "cae":
        enc_dims = utils_mod.get_model_dims("Encoder", num_features, args.enc_hidden, num_classes)
        encoder = model_mod.CAE(enc_dims)
        encoder_name = "cae"
    elif args.encoder == "enc":
        enc_dims = utils_mod.get_model_dims("Encoder", num_features, args.enc_hidden, num_classes)
        encoder = model_mod.Enc(enc_dims)
        encoder_name = "enc"
    elif args.encoder == "mlp":
        mlp_dims = utils_mod.get_model_dims("MLP", num_features, args.mlp_hidden, num_classes)
        enc_dims = mlp_dims[:-1]
        encoder = model_mod.MLPClassifier(mlp_dims)
        encoder_name = "MLP"
    else:
        raise ValueError(f"Unsupported encoder for selection dry-run: {args.encoder}")

    model_dir = model_dir_for(args, paths)
    enc_model_path = encoder_checkpoint_path(
        args, model_dir, encoder_name, enc_dims=enc_dims, mlp_dims=mlp_dims if args.encoder == "mlp" else None
    )

    if not enc_model_path.exists():
        can_train_initial = bool(args.retrain_first or args.encoder_retrain) and not args.selection_dry_run
        train_model_path = initial_encoder_train_path(
            args, paths, encoder_name, enc_dims=enc_dims, mlp_dims=mlp_dims if args.encoder == "mlp" else None
        )
        if train_model_path.exists():
            logging.info("Using refactor-trained initial encoder checkpoint: %s", train_model_path)
            enc_model_path = train_model_path
        elif can_train_initial:
            if args.optimizer == "adam":
                optimizer = torch_mod.optim.Adam(encoder.parameters(), lr=args.learning_rate)
            elif args.optimizer == "sgd":
                optimizer = torch_mod.optim.SGD(encoder.parameters(), lr=args.learning_rate)
            else:
                raise ValueError(f"Unsupported optimizer for initial encoder training: {args.optimizer}")
            encoder = train_initial_encoder(
                args, encoder, optimizer, train_model_path, X_train, y_train, y_train_binary
            )
            enc_model_path = train_model_path
        else:
            raise FileNotFoundError(
                "Encoder checkpoint required for selection dry-run was not found: "
                f"{enc_model_path}. Pass --encoder-retrain or --retrain-first outside selection dry-run "
                "to train a refactor-local initial encoder checkpoint."
            )

    state_dict = torch_mod.load(str(enc_model_path), map_location="cpu")
    encoder.load_state_dict(state_dict["model"])

    X_train_feat = encode_features(args, encoder, X_train)
    if args.classifier != "svm":
        raise NotImplementedError("Selection dry-run currently supports the canonical SVM classifier path only.")

    fit_class_counts = require_two_svc_classes(y_train_binary, "initial")
    classifier = svm_mod.SVC(
        kernel="linear", C=args.svm_c, gamma="scale", probability=True, random_state=args.seed
    ).fit(X_train_feat, y_train_binary)

    return {
        "encoder": encoder,
        "classifier": classifier,
        "encoder_path": enc_model_path,
        "X_train_feat": X_train_feat,
        "fit_class_counts": fit_class_counts,
        "feature_space": "encoded",
    }


def encode_features(args, encoder, X):
    if uses_raw_features(args):
        require_raw_matrix(X, "encode")
        return X
    if encoder is None:
        raise ValueError("Encoder is required unless --cls-feat raw/input or --encoder none is used.")
    torch_mod = require_module("torch")
    X_tensor = torch_mod.from_numpy(X).float()
    encoder.eval()
    with torch_mod.no_grad():
        if torch_mod.cuda.is_available():
            X_tensor = X_tensor.cuda()
            Z = encoder.cuda().encode(X_tensor).cpu().numpy()
        else:
            Z = encoder.encode(X_tensor).numpy()
    return Z


def recompute_train_features(args, encoder, train_state):
    if not uses_raw_features(args):
        train_state["X_train_feat"] = encode_features(args, encoder, train_state["X_train"])
    else:
        require_raw_matrix(train_state["X_train"], "train recompute")
        train_state["X_train_feat"] = train_state["X_train"]
    return train_state["X_train_feat"]


def recompute_encoded_features(args, encoder, train_state, pool_state):
    before = {
        "train": list(train_state["X_train_feat"].shape),
        "pool": list(pool_state["X_pool_feat"].shape),
    }
    if not uses_raw_features(args):
        train_state["X_train_feat"] = encode_features(args, encoder, train_state["X_train"])
        pool_state["X_pool_feat"] = encode_features(args, encoder, pool_state["X_pool"])
    else:
        require_raw_matrix(train_state["X_train"], "train recompute")
        require_raw_matrix(pool_state["X_pool"], "pool recompute")
        train_state["X_train_feat"] = train_state["X_train"]
        pool_state["X_pool_feat"] = pool_state["X_pool"]
    after = {
        "train": list(train_state["X_train_feat"].shape),
        "pool": list(pool_state["X_pool_feat"].shape),
    }
    return {"before": before, "after": after}


def refit_classifier(args, classifier, train_state, sample_weight=None, context="refit"):
    counts = require_two_svc_classes(train_state["y_train_binary"], context)
    if sample_weight is None:
        classifier.fit(train_state["X_train_feat"], train_state["y_train_binary"])
    else:
        classifier.fit(
            train_state["X_train_feat"],
            train_state["y_train_binary"],
            sample_weight=sample_weight,
        )
    return classifier, counts
