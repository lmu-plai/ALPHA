#! /usr/bin/env python

import torch
import torch.nn.functional as F
from torch import nn
import numpy as np
import logging

class SimpleEncClassifier(nn.Module):
    def __init__(self, enc_dims, mlp_dims, dropout=0.2, verbose=1):
        super().__init__()
        self.enc_dims = enc_dims
        self.mlp_dims = mlp_dims
        self.encoder_model = None
        self.mlp_model = None
        self.encoded = None
        self.mlp_out = None
        self.encoder_modules = []
        self.mlp_modules = []
        self.verbose = verbose
        # encoder
        n_stacks = len(self.enc_dims) - 1
        # internal layers in encoder
        for i in range(n_stacks - 1):
            self.encoder_modules.append(nn.Linear(self.enc_dims[i], self.enc_dims[i + 1]))
            self.encoder_modules.append(nn.ReLU())
        # encoded features layer. no activation.
        self.encoder_modules.append(nn.Linear(self.enc_dims[-2], self.enc_dims[-1]))

        # encoder model
        self.encoder_model = nn.Sequential(*(self.encoder_modules))

        # MLP
        m_stacks = len(self.mlp_dims) - 1
        for i in range(m_stacks - 1):
            self.mlp_modules.append(nn.Linear(self.mlp_dims[i], self.mlp_dims[i + 1]))
            self.mlp_modules.append(nn.ReLU())
            if dropout > 0:
                self.mlp_modules.append(nn.Dropout(p=dropout))
        # mlp output
        self.mlp_modules.append(nn.Linear(self.mlp_dims[-2], self.mlp_dims[-1]))
        self.mlp_modules.append(nn.Softmax(dim=1))
        self.mlp_model = nn.Sequential(*(self.mlp_modules))

        if self.verbose:
            logging.debug("SimpleEncClassifier encoder:\n%s", self.encoder_model)
            logging.debug("SimpleEncClassifier MLP:\n%s", self.mlp_model)
        return

    def update_mlp_head(self, dropout=0.2):
        self.mlp_out = None
        self.mlp_modules = []

        # MLP
        m_stacks = len(self.mlp_dims) - 1
        for i in range(m_stacks - 1):
            self.mlp_modules.append(nn.Linear(self.mlp_dims[i], self.mlp_dims[i + 1]))
            self.mlp_modules.append(nn.ReLU())
            if dropout > 0:
                self.mlp_modules.append(nn.Dropout(p=dropout))
        # mlp output
        self.mlp_modules.append(nn.Linear(self.mlp_dims[-2], self.mlp_dims[-1]))
        self.mlp_modules.append(nn.Softmax(dim=1))
        self.mlp_model = nn.Sequential(*(self.mlp_modules))

        if self.verbose:
            logging.debug("SimpleEncClassifier encoder:\n%s", self.encoder_model)
            logging.debug("SimpleEncClassifier MLP:\n%s", self.mlp_model)
        return

    def forward(self, x):
        self.encoded = self.encoder_model(x)
        self.out = self.mlp_model(self.encoded)
        return self.encoded, self.encoded, self.out
    
    def predict_proba(self, x):
        _, _, mlp_out = self.forward(x)
        return mlp_out
    
    def predict(self, x):
        self.encoded = self.encoder_model(x)
        self.out = self.mlp_model(self.encoded)
        preds = self.out.max(1)[1]
        return preds
    
    def encode(self, x):
        self.encoded = self.encoder_model(x)
        return self.encoded

class Enc(nn.Module):
    def __init__(self, enc_dims, verbose=1):
        super().__init__()
        self.enc_dims = enc_dims
        self.encoder_model = None
        self.encoded = None
        self.encoder_modules = []
        self.verbose = verbose
        # encoder
        n_stacks = len(self.enc_dims) - 1
        # internal layers in encoder
        for i in range(n_stacks - 1):
            self.encoder_modules.append(nn.Linear(self.enc_dims[i], self.enc_dims[i + 1]))
            self.encoder_modules.append(nn.ReLU())
        # encoded features layer. no activation.
        self.encoder_modules.append(nn.Linear(self.enc_dims[-2], self.enc_dims[-1]))
        # encoder model
        self.encoder_model = nn.Sequential(*(self.encoder_modules))

        if self.verbose:
            logging.debug("Enc model:\n%s", self.encoder_model)
        return

    def forward(self, x):
        self.encoded = self.encoder_model(x)
        return self.encoded
    
    def encode(self, x):
        self.encoded = self.encoder_model(x)
        return self.encoded

class CAE(nn.Module):
    def __init__(self, enc_dims, verbose=1):
        super().__init__()
        self.enc_dims = enc_dims
        self.encoder_model = None
        self.decoder_model = None
        self.encoded = None
        self.decoded = None
        self.encoder_modules = []
        self.decoder_modules = []
        self.verbose = verbose
        # encoder
        n_stacks = len(self.enc_dims) - 1
        # internal layers in encoder
        for i in range(n_stacks - 1):
            self.encoder_modules.append(nn.Linear(self.enc_dims[i], self.enc_dims[i + 1]))
            self.encoder_modules.append(nn.ReLU())
        # encoded features layer. no activation.
        self.encoder_modules.append(nn.Linear(self.enc_dims[-2], self.enc_dims[-1]))
        # encoder model
        self.encoder_model = nn.Sequential(*(self.encoder_modules))
        self.encoder_model.apply(self.init_weights)

        # decoder
        # internal layers in decoder
        for i in range(n_stacks - 1, 0, -1):
            self.decoder_modules.append(nn.Linear(self.enc_dims[i + 1], self.enc_dims[i]))
            self.decoder_modules.append(nn.ReLU())
        # decoded output. no activation.
        self.decoder_modules.append(nn.Linear(self.enc_dims[1], self.enc_dims[0]))
        # decoder model
        self.decoder_model = nn.Sequential(*(self.decoder_modules))
        self.decoder_model.apply(self.init_weights)

        if self.verbose:
            logging.debug("CAE encoder:\n%s", self.encoder_model)
            logging.debug("CAE decoder:\n%s", self.decoder_model)
        return

    def init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.01)
        return

    def forward(self, x):
        self.encoded = self.encoder_model(x)
        self.decoded = self.decoder_model(self.encoded)
        return self.encoded, self.decoded
    
    def encode(self, x):
        self.encoded = self.encoder_model(x)
        return self.encoded

class MLPClassifier(nn.Module):
    def __init__(self, mlp_dims, dropout=0.2, verbose=1):
        super().__init__()
        self.init_kwargs = dict(
            mlp_dims=list(mlp_dims),
            dropout=dropout,
            verbose=verbose,
        )
        self.mlp_dims = mlp_dims
        self.mlp_model = None
        self.mlp_out = None
        self.mlp_modules = []
        self.verbose = verbose

        # MLP
        m_stacks = len(self.mlp_dims) - 1
        for i in range(m_stacks - 1):
            self.mlp_modules.append(nn.Linear(self.mlp_dims[i], self.mlp_dims[i + 1]))
            self.mlp_modules.append(nn.ReLU())
            if dropout > 0:
                self.mlp_modules.append(nn.Dropout(p=dropout))
        # mlp output
        self.mlp_modules.append(nn.Linear(self.mlp_dims[-2], self.mlp_dims[-1]))
        self.mlp_modules.append(nn.Softmax(dim=1))
        self.mlp_model = nn.Sequential(*(self.mlp_modules))

        return

    def forward(self, x):
        x = torch.tensor(x, dtype=torch.float32)
        self.mlp_out = self.mlp_model(x)
        return self.mlp_out

    
    def predict_proba(self, x):
        x = torch.tensor(x, dtype=torch.float32)
        out = self.forward(x)
        return out
    
    def predict(self, x):
        x = torch.tensor(x, dtype=torch.float32)
        self.mlp_out = self.mlp_model(x)
        preds = self.mlp_out.max(1)[1]
        return preds
    
    def encode(self, x):
        x = torch.tensor(x, dtype=torch.float32)
        self.encoded = self.mlp_model[:-2](x)
        return self.encoded

    @torch.no_grad()
    def _check_inputs(self, X, y, sample_weight):
        device = next(self.parameters()).device

        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X)
        elif not torch.is_tensor(X):
            raise TypeError("X must be a numpy array or a torch Tensor.")
        if X.ndim != 2:
            raise ValueError("X must have shape (N, D).")
        X = X.to(device).float()

        if isinstance(y, np.ndarray):
            y = torch.from_numpy(y)
        elif not torch.is_tensor(y):
            raise TypeError("y must be a numpy array or a torch Tensor.")
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError("y must have shape (N,).")
        y = y.to(device).float() 

        if sample_weight is None:
            sample_weight = torch.ones(X.shape[0], device=device)
        else:
            if isinstance(sample_weight, np.ndarray):
                sample_weight = torch.from_numpy(sample_weight)
            elif not torch.is_tensor(sample_weight):
                raise TypeError("sample_weight must be a numpy array or a torch Tensor.")
            if sample_weight.ndim != 1 or sample_weight.shape[0] != X.shape[0]:
                raise ValueError("sample_weight must have shape (N,).")
            sample_weight = sample_weight.to(device).float()

        return X, y, sample_weight, device

    def fit(self, X, y, sample_weight=None, epochs=20, lr=1e-3, batch_size=256):
        X,y,sample_weight, device = self._check_inputs(X, y, sample_weight)
        if sample_weight is None:
            sample_weight = torch.ones(X.shape[0], device=device)
        else:
            sample_weight = sample_weight.to(device).float()
        self.train()

        opt = torch.optim.Adam(self.parameters(), lr=lr)
        eps = 1e-12
        N = X.shape[0]

        for _ in range(epochs):
            perm = torch.randperm(N, device=X.device)
            for s in range(0, N, batch_size):
                idx = perm[s:s+batch_size]
                xb, yb, wb = X[idx], y[idx], sample_weight[idx]
                yb = yb.float()

                y_pred = self.predict_proba(xb)[:, 1]
                loss_ele = F.binary_cross_entropy(y_pred, yb, reduction="none")
                loss = (loss_ele * wb).mean()

                opt.zero_grad()
                loss.backward()
                opt.step()


        return self
