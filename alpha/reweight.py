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

import logging

import numpy as np
from adapt.instance_based import NearestNeighborsWeighting


class Reweight():
    def __init__(self, num_neighbors, algorithm="NNW",
                 w_min=0.1, w_max=10.0, lam=0.2, max_ratio=10.0):
        self.algorithm = algorithm
        self.w_min = w_min
        self.w_max = w_max
        self.lam = lam
        self.max_ratio = max_ratio
        self.num_neighbors = num_neighbors

    def reweighting(self, train_features, test_features):

        if self.algorithm == "NNW":
            reweighter = NearestNeighborsWeighting(n_neighbors=self.num_neighbors, verbose=0)
        else:
            raise Exception("Error: unknown reweighting algorithm!")

        reweighter.fit(train_features.X, train_features.Y, test_features.X)
        w = np.asarray(reweighter.weights_, dtype=float)

        y = np.asarray(train_features.Y).ravel()
        nonzero = w > 0
        unique_nonzero = np.unique(y[nonzero])
        if len(unique_nonzero) == 1:
            cls = unique_nonzero[0]
            logging.warning(
                "Reweight fallback: only class %s has non-zero weights (%d / %d samples). "
                "Using smoothed weights.",
                cls,
                nonzero.sum(),
                len(w),
            )
            w = np.ones_like(w, dtype=float)
        w[w <= 0] = 1e-6
        w = np.clip(w, self.w_min, self.w_max)
        w = w / np.mean(w)

        classes = np.unique(y)
        sum_per_class = {c: float(w[y == c].sum()) for c in classes}

        for c in classes:
            if sum_per_class[c] <= 0:
                mask_c = (y == c)
                w[mask_c] = 1.0

        sum_per_class = {c: float(w[y == c].sum()) for c in classes}
        min_sum = min(sum_per_class.values())
        max_sum = max(sum_per_class.values())

        if max_sum > self.max_ratio * min_sum:

            for c in classes:
                if sum_per_class[c] == max_sum:
                    factor = (self.max_ratio * min_sum) / max_sum
                    w[y == c] *= factor

            w = w / np.mean(w)

        if self.lam > 0:
            w = (1.0 - self.lam) * w + self.lam * np.ones_like(w)

        return w
