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


import numpy as np


class Dataset:
    """
    Binary classification dataset.

    X -- Examples matrix (each row is a vector of features)
    Y -- Label vector
    """
    def __init__(self, X=None, Y=None):
        self.X = X
        self.Y = Y

    def get_nb_examples(self):
        """Return the number of examples of the dataset."""
        if self.X is None:
            return 0
        return np.size(self.X, 0)

    def get_nb_features(self):
        """Return the number of features of each example."""
        if self.X is None:
            return 0
        return np.size(self.X, 1)

    def select_examples(self, indices):
        """Select the examples of specified indices and discard others."""
        self.X = self.X[indices]
        self.Y = self.Y[indices]

    def reshape_features(self, new_nb_features):
        """Add or remove elements to feature vectors."""
        diff_features = new_nb_features - self.get_nb_features()
        if diff_features < 0:
            self.X = self.X[:, :diff_features]
        elif diff_features > 0:
            nb_examples = self.get_nb_examples()
            self.X = np.hstack((self.X, np.zeros([nb_examples, diff_features])))
