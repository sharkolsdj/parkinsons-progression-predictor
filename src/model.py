"""
PyTorch models for Parkinson's disease progression prediction from PPMI data.

Two architectures for two complementary tasks:
  - BiomarkerMLP: cross-sectional classification (PD vs HC at baseline)
  - ProgressionLSTM: longitudinal regression (UPDRS-III trajectory prediction)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BiomarkerMLP(nn.Module):
    """
    MLP for cross-sectional classification of PD diagnostic category.

    Input: tabular vector of baseline biomarkers (UPDRS, CSF α-syn,
    DAT-SPECT, NfL, genetic risk scores, cognitive scores, etc.)

    Used for Task 1: PD vs HC vs prodromal vs genetic carrier classification.

    Parameters
    ----------
    n_features : int
        Number of input biomarker features (after imputation and scaling).
    n_classes : int
        Number of diagnostic classes (2 for binary, 4 for multiclass).
    hidden_sizes : list of int
        Sizes of hidden layers. Default: [256, 128, 64].
    dropout : float
        Dropout rate between hidden layers.
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int = 4,
        hidden_sizes: list[int] = None,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if hidden_sizes is None:
            hidden_sizes = [256, 128, 64]

        layers = [nn.BatchNorm1d(n_features)]
        in_dim = n_features
        for h in hidden_sizes:
            layers += [
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_dim = h
        layers.append(nn.Linear(in_dim, n_classes))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch, n_features)

        Returns
        -------
        logits : torch.Tensor, shape (batch, n_classes)
        """
        return self.net(x)


class ProgressionLSTM(nn.Module):
    """
    LSTM for longitudinal prediction of motor progression (UPDRS-III).

    Encodes a sequence of clinical visits and predicts UPDRS-III score
    change at a future time point.

    Input: sequence of visit feature vectors
      (baseline + follow-up biomarkers at each time point)
    Output: predicted UPDRS-III change (regression) or progression class
      (classification: slow/moderate/fast progressor)

    Parameters
    ----------
    n_features : int
        Number of features per visit (tabular biomarkers + time delta).
    hidden_size : int
        LSTM hidden state dimensionality.
    n_layers : int
        Number of stacked LSTM layers.
    output_size : int
        1 for regression (UPDRS change), >1 for classification.
    dropout : float
        Dropout between LSTM layers (applied if n_layers > 1).
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        n_layers: int = 2,
        output_size: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_size),
        )

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor, shape (batch, seq_len, n_features)
            Padded sequence of visit feature vectors.
        lengths : torch.Tensor, shape (batch,), optional
            Actual sequence lengths for packed-sequence handling.

        Returns
        -------
        output : torch.Tensor, shape (batch, output_size)
            UPDRS-III change prediction from the last valid hidden state.
        """
        if lengths is not None:
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            lstm_out, (h_n, _) = self.lstm(x)
        else:
            _, (h_n, _) = self.lstm(x)

        # Use last layer hidden state
        last_hidden = h_n[-1]  # (batch, hidden_size)
        return self.head(last_hidden)
