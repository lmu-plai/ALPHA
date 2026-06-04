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

"""Lightweight evaluation helpers for the experiment-only ALPHA runner."""

from alpha_io import require_module


def metric_summary(classifier, X, y):
    metrics_mod = require_module("sklearn.metrics")
    if X.shape[0] == 0:
        return {
            "total": 0,
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tpr": None,
            "tnr": None,
            "fpr": None,
            "fnr": None,
            "accuracy": None,
            "precision": None,
            "f1": None,
        }

    y_pred = classifier.predict(X)
    tn, fp, fn, tp = metrics_mod.confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    total = int(X.shape[0])

    def safe_div(num, den):
        return float(num / den) if den else 0.0

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {
        "total": total,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tpr": recall,
        "tnr": safe_div(tn, tn + fp),
        "fpr": safe_div(fp, fp + tn),
        "fnr": safe_div(fn, fn + tp),
        "accuracy": safe_div(tp + tn, total),
        "precision": precision,
        "f1": f1,
    }
