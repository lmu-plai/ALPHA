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

"""Data loading and first-window helpers for the experiment-only ALPHA runner."""

from alpha_io import require_module


def first_test_window(args):
    year, month = [int(part) for part in args.test_start.split("-")]
    month += args.time_window - 1
    year += (month - 1) // 12
    month = ((month - 1) % 12) + 1
    return args.test_start, f"{year:04d}-{month:02d}"


def month_to_int(month_text):
    year, month = [int(part) for part in month_text.split("-")]
    return year * 12 + month


def int_to_month(value):
    year = (value - 1) // 12
    month = ((value - 1) % 12) + 1
    return f"{year:04d}-{month:02d}"


def month_window_end(start_month, time_window):
    start_value = month_to_int(start_month)
    return int_to_month(start_value + int(time_window) - 1)


def iter_test_windows(args):
    start = month_to_int(args.test_start)
    end = month_to_int(args.test_end)
    cur = start
    while cur <= end:
        window_end_value = cur + int(args.time_window) - 1
        if window_end_value > end:
            break
        yield int_to_month(cur), int_to_month(window_end_value)
        if args.first_window_only:
            break
        cur += int(args.time_window)


def limit_rows(X, y, family=None, max_samples=None):
    if max_samples is None:
        return X, y, family
    n = min(int(max_samples), X.shape[0])
    X_limited = X[:n]
    y_limited = y[:n]
    if family is None:
        return X_limited, y_limited, None
    fam_n = min(n, family.shape[0])
    return X_limited, y_limited, family[:fam_n]


def with_benign_family_rows(X, family):
    """Mirror relabel.py: append 'benign' family rows for benign samples."""
    np_mod = require_module("numpy")
    family = np_mod.asarray(family)
    if family.shape[0] > X.shape[0]:
        family = family[:X.shape[0]]
    benign_len = X.shape[0] - family.shape[0]
    if benign_len <= 0:
        return family
    benign_family = np_mod.full(benign_len, "benign")
    return np_mod.concatenate((family, benign_family), axis=0)


def load_data(args, paths):
    data_mod = require_module("hcc_wrappers.data")
    np_mod = require_module("numpy")

    data_folder = str(paths["data_root"])
    suffix = "selected" if args.redistribute is False else "nondistribute"

    X_train, y_train, y_train_family = data_mod.load_range_dataset_w_benign(
        args.data, args.train_start, args.train_end, folder=data_folder, suffix=suffix
    )
    pool_start, pool_end = first_test_window(args)
    X_pool, y_pool, y_pool_family = data_mod.load_range_dataset_w_benign(
        args.data, pool_start, pool_end, folder=data_folder, suffix=suffix
    )

    X_train, y_train, y_train_family = limit_rows(
        X_train, y_train, y_train_family, args.max_train_samples
    )
    X_pool, y_pool, y_pool_family = limit_rows(
        X_pool, y_pool, y_pool_family, args.max_pool_samples
    )

    y_train_binary = np_mod.array([1 if item != 0 else 0 for item in y_train])
    y_pool_binary = np_mod.array([1 if item != 0 else 0 for item in y_pool])
    all_train_family = with_benign_family_rows(X_train, y_train_family)
    all_pool_family = with_benign_family_rows(X_pool, y_pool_family)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "y_train_binary": y_train_binary,
        "y_train_family": y_train_family,
        "all_train_family": all_train_family,
        "X_pool": X_pool,
        "y_pool": y_pool,
        "y_pool_binary": y_pool_binary,
        "y_pool_family": y_pool_family,
        "all_pool_family": all_pool_family,
        "pool_start": pool_start,
        "pool_end": pool_end,
    }


def load_train_data(args, paths):
    data_mod = require_module("hcc_wrappers.data")
    np_mod = require_module("numpy")

    data_folder = str(paths["data_root"])
    suffix = "selected" if args.redistribute is False else "nondistribute"

    X_train, y_train, y_train_family = data_mod.load_range_dataset_w_benign(
        args.data, args.train_start, args.train_end, folder=data_folder, suffix=suffix
    )
    X_train, y_train, y_train_family = limit_rows(
        X_train, y_train, y_train_family, args.max_train_samples
    )

    y_train_binary = np_mod.array([1 if item != 0 else 0 for item in y_train])
    all_train_family = with_benign_family_rows(X_train, y_train_family)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "y_train_binary": y_train_binary,
        "y_train_family": y_train_family,
        "all_train_family": all_train_family,
    }


def load_pool_data(args, paths, pool_start, pool_end):
    data_mod = require_module("hcc_wrappers.data")
    np_mod = require_module("numpy")

    data_folder = str(paths["data_root"])
    suffix = "selected" if args.redistribute is False else "nondistribute"

    X_pool, y_pool, y_pool_family = data_mod.load_range_dataset_w_benign(
        args.data, pool_start, pool_end, folder=data_folder, suffix=suffix
    )
    X_pool, y_pool, y_pool_family = limit_rows(
        X_pool, y_pool, y_pool_family, args.max_pool_samples
    )

    y_pool_binary = np_mod.array([1 if item != 0 else 0 for item in y_pool])
    all_pool_family = with_benign_family_rows(X_pool, y_pool_family)
    return {
        "X_pool": X_pool,
        "y_pool": y_pool,
        "y_pool_binary": y_pool_binary,
        "y_pool_family": y_pool_family,
        "all_pool_family": all_pool_family,
        "pool_start": pool_start,
        "pool_end": pool_end,
    }
