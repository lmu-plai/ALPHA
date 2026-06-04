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
import os
import time

import numpy as np
import psutil
import torch

from .disagreement import Disagreement
from .oos import OOSRelabel
from .reweight import Reweight
from .types import Dataset

_proc = psutil.Process(os.getpid())


def rss_mb():
    return _proc.memory_info().rss / (1024**2)


def gpu_peak_mb():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024**2)
    return 0.0


class AlphaSelector:
    def __init__(self, classifier, encoder, svm_c, seed, pca_dim, kde_bw, num_neighbors):
        self.classifier = classifier
        self.encoder = encoder
        self.svm_c = svm_c
        self.train_features = None
        self.test_features = None
        self.seed = seed
        self.pca_dim = pca_dim
        self.kde_bw = kde_bw
        self.num_neighbors = num_neighbors
        return

    def _encode(self, X):
        X_t = torch.from_numpy(X).float().cuda()
        enc = self.encoder.cuda()
        enc.eval()
        with torch.no_grad():
            Z = enc.encode(X_t).cpu().numpy()
        return Z

    def select_samples(self, X_train, y_train,
                    X_test, y_test,
                    budget, ratio=None, choice='all', quota=None,
                    oos_mode="theory", quantile=0.05,  dis_mode="closed_form", B=20, bootstrap_frac=0.7):

        X_train_feat = self._encode(X_train)
        X_test_feat = self._encode(X_test)
        train_features = Dataset(X=X_train_feat, Y=y_train)
        test_features = Dataset(X=X_test_feat, Y=y_test)
        if(choice == "oos"):
            assert(ratio is not None, "Ratio cannot be none!")
            num_val = int(test_features.X.shape[0])
            curr_budget = int(num_val * 0.95) if budget > num_val else budget
            curr_budget = max(0, curr_budget)
            relabeled = min(curr_budget, max(0, int(round(curr_budget * float(ratio)))))
            quota = curr_budget - relabeled
            relabel_mask = np.zeros(test_features.X.shape[0], dtype=bool)
            sel_t0 = time.perf_counter()
            rss0 = rss_mb()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            if relabeled > 0:
                oosr = OOSRelabel(algorithm="kmeans", count=relabeled, mode=oos_mode, q=quantile, seed=self.seed, pca_dim=self.pca_dim, kde_bw=self.kde_bw)
                relabel_mask = oosr.relabel(source_data=train_features, target_data=test_features)
                actual_relab = int(np.sum(relabel_mask))
                quota = curr_budget - actual_relab
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sel_time = time.perf_counter() - sel_t0
            rss1 = rss_mb()
            gpu_peak = gpu_peak_mb()
            logging.info(f"[PROFILE][oos_selection]"
             f"time={sel_time:.3f}s rss_delta={rss1-rss0:.1f}MB rss={rss1:.1f}MB gpu_peak={gpu_peak:.1f}MB")
            return relabel_mask, quota

        if(choice == "disagreement"):
            # self.classifier.fit(X_train_feat, y_train)
            assert(quota is not None, "quota should not be None for disagreement relabeling")
            # if train_features.X.shape[0] > 0:
            #     self.classifier = SVC(kernel="linear", C=svm_c, gamma='scale').fit(train_features.X, train_features.Y)
            relabel_mask = np.zeros(test_features.X.shape[0], dtype=bool)
            sel_t0 = time.perf_counter()
            rss0 = rss_mb()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            if quota > 0 and test_features.X.shape[0] > 0 and train_features.X.shape[0] > 0:
                disagreement = Disagreement(self.classifier, quota=quota,  mode=dis_mode, B=B, bootstrap_frac=bootstrap_frac, random_state=self.seed)
                relabel_mask = disagreement.relabel_by_disagreement(test_features, train_features)
                # X_train, Y_train, X_test, Y_test = self._get_relabelled_sets(X_train, y_train, X_test, y_test, relabel_mask)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sel_time = time.perf_counter() - sel_t0
            rss1 = rss_mb()
            gpu_peak = gpu_peak_mb()
            logging.info(f"[PROFILE][dis_selection]"
             f"time={sel_time:.3f}s rss_delta={rss1-rss0:.1f}MB rss={rss1:.1f}MB gpu_peak={gpu_peak:.1f}MB")
            return relabel_mask

        if(choice == "reweight"):
            sel_t0 = time.perf_counter()
            rss0 = rss_mb()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            if train_features.X.shape[0] > 0:
                reweight = Reweight(algorithm="NNW", num_neighbors=self.num_neighbors)
                weights = reweight.reweighting(train_features, test_features)
                self.classifier.fit(
                    train_features.X, train_features.Y, sample_weight=weights
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sel_time = time.perf_counter() - sel_t0
            rss1 = rss_mb()
            gpu_peak = gpu_peak_mb()
            logging.info(f"[PROFILE][nnw_selection]"
             f"time={sel_time:.3f}s rss_delta={rss1-rss0:.1f}MB rss={rss1:.1f}MB gpu_peak={gpu_peak:.1f}MB")
            self.train_features = train_features
            self.test_features = test_features
            return self.classifier
