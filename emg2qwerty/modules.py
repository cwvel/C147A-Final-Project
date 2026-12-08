# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from collections.abc import Sequence

import torch
from torch import nn


class SpectrogramNorm(nn.Module):
    """A `torch.nn.Module` that applies 2D batch normalization over spectrogram
    per electrode channel per band. Inputs must be of shape
    (T, N, num_bands, electrode_channels, frequency_bins).

    With left and right bands and 16 electrode channels per band, spectrograms
    corresponding to each of the 2 * 16 = 32 channels are normalized
    independently using `nn.BatchNorm2d` such that stats are computed
    over (N, freq, time) slices.

    Args:
        channels (int): Total number of electrode channels across bands
            such that the normalization statistics are calculated per channel.
            Should be equal to num_bands * electrode_chanels.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

        self.batch_norm = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T, N, bands, C, freq = inputs.shape  # (T, N, bands=2, C=16, freq)
        assert self.channels == bands * C

        x = inputs.movedim(0, -1)  # (N, bands=2, C=16, freq, T)
        x = x.reshape(N, bands * C, freq, T)
        x = self.batch_norm(x)
        x = x.reshape(N, bands, C, freq, T)
        return x.movedim(-1, 0)  # (T, N, bands=2, C=16, freq)


class RotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that takes an input tensor of shape
    (T, N, electrode_channels, ...) corresponding to a single band, applies
    an MLP after shifting/rotating the electrodes for each positional offset
    in ``offsets``, and pools over all the outputs.

    Returns a tensor of shape (T, N, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input of
            shape (T, N, C, ...), this should be equal to C * ... (that is,
            the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
    ) -> None:
        super().__init__()

        assert len(mlp_features) > 0
        mlp: list[nn.Module] = []
        for out_features in mlp_features:
            mlp.extend(
                [
                    nn.Linear(in_features, out_features),
                    nn.ReLU(),
                ]
            )
            in_features = out_features
        self.mlp = nn.Sequential(*mlp)

        assert pooling in {"max", "mean"}, f"Unsupported pooling: {pooling}"
        self.pooling = pooling

        self.offsets = offsets if len(offsets) > 0 else (0,)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # (T, N, C, ...)

        # Create a new dim for band rotation augmentation with each entry
        # corresponding to the original tensor with its electrode channels
        # shifted by one of ``offsets``:
        # (T, N, C, ...) -> (T, N, rotation, C, ...)
        x = torch.stack([x.roll(offset, dims=2) for offset in self.offsets], dim=2)

        # Flatten features and pass through MLP:
        # (T, N, rotation, C, ...) -> (T, N, rotation, mlp_features[-1])
        x = self.mlp(x.flatten(start_dim=3))

        # Pool over rotations:
        # (T, N, rotation, mlp_features[-1]) -> (T, N, mlp_features[-1])
        if self.pooling == "max":
            return x.max(dim=2).values
        else:
            return x.mean(dim=2)


class MultiBandRotationInvariantMLP(nn.Module):
    """A `torch.nn.Module` that applies a separate instance of
    `RotationInvariantMLP` per band for inputs of shape
    (T, N, num_bands, electrode_channels, ...).

    Returns a tensor of shape (T, N, num_bands, mlp_features[-1]).

    Args:
        in_features (int): Number of input features to the MLP. For an input
            of shape (T, N, num_bands, C, ...), this should be equal to
            C * ... (that is, the flattened size from the channel dim onwards).
        mlp_features (list): List of integers denoting the number of
            out_features per layer in the MLP.
        pooling (str): Whether to apply mean or max pooling over the outputs
            of the MLP corresponding to each offset. (default: "mean")
        offsets (list): List of positional offsets to shift/rotate the
            electrode channels by. (default: ``(-1, 0, 1)``).
        num_bands (int): ``num_bands`` for an input of shape
            (T, N, num_bands, C, ...). (default: 2)
        stack_dim (int): The dimension along which the left and right data
            are stacked. (default: 2)
    """

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        pooling: str = "mean",
        offsets: Sequence[int] = (-1, 0, 1),
        num_bands: int = 2,
        stack_dim: int = 2,
    ) -> None:
        super().__init__()
        self.num_bands = num_bands
        self.stack_dim = stack_dim

        # One MLP per band
        self.mlps = nn.ModuleList(
            [
                RotationInvariantMLP(
                    in_features=in_features,
                    mlp_features=mlp_features,
                    pooling=pooling,
                    offsets=offsets,
                )
                for _ in range(num_bands)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        assert inputs.shape[self.stack_dim] == self.num_bands

        inputs_per_band = inputs.unbind(self.stack_dim)
        outputs_per_band = [
            mlp(_input) for mlp, _input in zip(self.mlps, inputs_per_band)
        ]
        return torch.stack(outputs_per_band, dim=self.stack_dim)


class TDSConv2dBlock(nn.Module):
    """A 2D temporal convolution block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        channels (int): Number of input and output channels. For an input of
            shape (T, N, num_features), the invariant we want is
            channels * width = num_features.
        width (int): Input width. For an input of shape (T, N, num_features),
            the invariant we want is channels * width = num_features.
        kernel_width (int): The kernel size of the temporal convolution.
    """

    def __init__(self, channels: int, width: int, kernel_width: int) -> None:
        super().__init__()
        self.channels = channels
        self.width = width

        self.conv2d = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(1, kernel_width),
        )
        self.relu = nn.ReLU()
        self.layer_norm = nn.LayerNorm(channels * width)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        T_in, N, C = inputs.shape  # TNC

        # TNC -> NCT -> NcwT
        x = inputs.movedim(0, -1).reshape(N, self.channels, self.width, T_in)
        x = self.conv2d(x)
        x = self.relu(x)
        x = x.reshape(N, C, -1).movedim(-1, 0)  # NcwT -> NCT -> TNC

        # Skip connection after downsampling
        T_out = x.shape[0]
        x = x + inputs[-T_out:]

        # Layer norm over C
        return self.layer_norm(x)  # TNC


class TDSFullyConnectedBlock(nn.Module):
    """A fully connected block as per "Sequence-to-Sequence Speech
    Recognition with Time-Depth Separable Convolutions, Hannun et al"
    (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
    """

    def __init__(self, num_features: int) -> None:
        super().__init__()

        self.fc_block = nn.Sequential(
            nn.Linear(num_features, num_features),
            nn.ReLU(),
            nn.Linear(num_features, num_features),
        )
        self.layer_norm = nn.LayerNorm(num_features)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs  # TNC
        x = self.fc_block(x)
        x = x + inputs
        return self.layer_norm(x)  # TNC


class TDSConvEncoder(nn.Module):
    """A time depth-separable convolutional encoder composing a sequence
    of `TDSConv2dBlock` and `TDSFullyConnectedBlock` as per
    "Sequence-to-Sequence Speech Recognition with Time-Depth Separable
    Convolutions, Hannun et al" (https://arxiv.org/abs/1904.02619).

    Args:
        num_features (int): ``num_features`` for an input of shape
            (T, N, num_features).
        block_channels (list): A list of integers indicating the number
            of channels per `TDSConv2dBlock`.
        kernel_width (int): The kernel size of the temporal convolutions.
    """

    def __init__(
        self,
        num_features: int,
        block_channels: Sequence[int] = (24, 24, 24, 24),
        kernel_width: int = 32,
    ) -> None:
        super().__init__()

        assert len(block_channels) > 0
        tds_conv_blocks: list[nn.Module] = []
        for channels in block_channels:
            assert (
                num_features % channels == 0
            ), "block_channels must evenly divide num_features"
            tds_conv_blocks.extend(
                [
                    TDSConv2dBlock(channels, num_features // channels, kernel_width),
                    TDSFullyConnectedBlock(num_features),
                ]
            )
        self.tds_conv_blocks = nn.Sequential(*tds_conv_blocks)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.tds_conv_blocks(inputs)  # (T, N, num_features)


class Conformer_FFN(nn.Module):
    """Feed forward module of a conformer (pre-norm, Swish, dropout).
    Input and output are (..., d_model).
    """

    def __init__(self, d_model: int, expansion: int, dropout: float) -> None:
        super().__init__()
        self.FFN = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * expansion),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * expansion, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.FFN(inputs)


class Conformer_Chunked_Multiheaded_Attention(nn.Module):
    """Attention module of the conformer, using chunked attention: the sequence
    is split into non-overlapping chunks of ``chunk_size`` frames (counted from
    t = 0), and each frame attends only to the unpadded frames of its own chunk.

    Inputs are (N, T, d_model) with ``padding_mask`` (N, T), True at padded
    frames. Returns (N, T, d_model), zero at padded frames.
    """

    def __init__(
        self, d_model: int, num_heads: int, chunk_size: int, dropout: float
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "num_heads must divide d_model"
        self.chunk_size = chunk_size
        # Used as a container for the in/out projection weights and dropout;
        # the attention itself is computed in `attend`.
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(
        self, inputs: torch.Tensor, padding_mask: torch.Tensor
    ) -> torch.Tensor:
        N, T, D = inputs.shape
        C = self.chunk_size

        # Pad T up to a multiple of the chunk size
        pad = (C - T % C) % C
        x = nn.functional.pad(inputs, (0, 0, 0, pad))  # (N, T_pad, D)
        T_pad = x.shape[1]
        num_chunks = T_pad // C

        # keep[b, j] is True if frame j of chunk b may be attended to
        keep = torch.zeros(N, T_pad, dtype=torch.bool, device=inputs.device)
        keep[:, :T] = ~padding_mask
        keep = keep.reshape(N * num_chunks, C)
        # A chunk made only of padding has no frame to attend to, and a softmax
        # over an all-masked row gives NaN, which reaches the gradients. Let
        # such chunks attend to all their frames: they are padding, and their
        # outputs are zeroed below.
        keep = keep | ~keep.any(dim=-1, keepdim=True)

        x = x.reshape(N * num_chunks, C, D)
        x = self.attend(x, keep)  # (N * num_chunks, C, D)
        x = x.reshape(N, T_pad, D)[:, :T]

        return x.masked_fill(padding_mask.unsqueeze(-1), 0.0)

    def attend(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        B, C, D = x.shape
        num_heads = self.attention.num_heads
        head_dim = D // num_heads

        qkv = nn.functional.linear(
            x, self.attention.in_proj_weight, self.attention.in_proj_bias
        )  # (B, C, 3 * D)

        # (B, C, D) -> (B, num_heads, C, head_dim) for each of q, k, v
        q, k, v = (
            i.reshape(B, C, num_heads, head_dim).transpose(1, 2)
            for i in qkv.chunk(3, dim=-1)
        )

        x = nn.functional.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=keep.reshape(B, 1, 1, C), 
            dropout_p=self.attention.dropout if self.training else 0.0,
        )

        x = x.transpose(1, 2).reshape(B, C, D)

        return nn.functional.linear(
            x, self.attention.out_proj.weight, self.attention.out_proj.bias
        )


class ConformerConv(nn.Module):
    """Convolution module of the conformer. Inputs are (N, T, d_model) with
    ``padding_mask`` (N, T), True at padded frames. Returns (N, T, d_model).
    """

    def __init__(self, d_model: int, kernel_size: int, dropout: float) -> None:
        super().__init__()

        assert kernel_size % 2 == 1  # odd kernel keeps T unchanged

        self.layer_norm1 = nn.LayerNorm(d_model)
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, inputs: torch.Tensor, padding_mask: torch.Tensor
    ) -> torch.Tensor:
        x = self.layer_norm1(inputs)  # (N, T, D)
        x = x.transpose(1, 2)  # (N, D, T)

        x = nn.functional.glu(self.pointwise_conv1(x), dim=1)

        x = x.masked_fill(padding_mask.unsqueeze(1), 0.0)

        x = self.depthwise_conv(x)
        x = nn.functional.silu(self.batch_norm(x))
        x = self.pointwise_conv2(x)
        x = self.dropout(x)

        return x.transpose(1, 2)  # (N, T, D)


class ConformerBlock(nn.Module):
    """A conformer block (Gulati et al, https://arxiv.org/abs/2005.08100):
    half-step FFN, chunked self-attention, convolution, half-step FFN, then a
    final LayerNorm. Inputs and outputs are (N, T, d_model).
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        expansion: int,
        kernel_size: int,
        chunk_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.ffn1 = Conformer_FFN(d_model, expansion, dropout)
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = Conformer_Chunked_Multiheaded_Attention(
            d_model, num_heads, chunk_size, dropout
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.conv = ConformerConv(d_model, kernel_size, dropout)
        self.ffn2 = Conformer_FFN(d_model, expansion, dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(
        self, inputs: torch.Tensor, padding_mask: torch.Tensor
    ) -> torch.Tensor:
        x = inputs + 0.5 * self.ffn1(inputs)

        x = x + self.attention_dropout(
            self.attention(self.attention_norm(x), padding_mask)
        )

        x = x + self.conv(x, padding_mask)

        x = x + 0.5 * self.ffn2(x)

        return self.layer_norm(x)


class ConformerEncoder(nn.Module):
    """A stack of `ConformerBlock`s over a linear input projection.

    Inputs are (T, N, num_features) with ``lengths`` (N,), the unpadded length
    of each batch entry. Returns (T - crop_left, N, d_model): the first
    ``crop_left`` frames are dropped, which the CTC module accounts for when
    computing emission lengths.

    ``conv_first``, ``left_chunks`` and ``rel_pos_bias`` are not implemented
    yet and must be left at their defaults.
    """

    def __init__(
        self,
        num_features: int,
        d_model: int = 256,
        num_blocks: int = 3,
        num_heads: int = 4,
        ffn_expansion: int = 4,
        conv_kernel_size: int = 31,
        chunk_size: int = 256,
        dropout: float = 0.1,
        crop_left: int = 124,
        conv_first: bool = False,
        left_chunks: int = 0,
        rel_pos_bias: bool = False,
    ) -> None:
        super().__init__()

        if conv_first or left_chunks or rel_pos_bias:
            raise NotImplementedError(
                "conv_first, left_chunks and rel_pos_bias are not implemented"
            )

        self.crop_left = crop_left
        self.proj = nn.Linear(num_features, d_model)
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    expansion=ffn_expansion,
                    kernel_size=conv_kernel_size,
                    chunk_size=chunk_size,
                    dropout=dropout,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(
        self, inputs: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        T, N, _ = inputs.shape
        if lengths is None:
            padding_mask = torch.zeros(N, T, dtype=torch.bool, device=inputs.device)
        else:
            padding_mask = (
                torch.arange(T, device=inputs.device)[None, :]
                >= lengths.to(inputs.device)[:, None]
            )  # (N, T), True at padded frames

        x = self.proj(inputs)  # (T, N, d_model)
        x = x.transpose(0, 1)  # (N, T, d_model)
        for block in self.blocks:
            x = block(x, padding_mask)
        x = x.transpose(0, 1)  # (T, N, d_model)
        return x[self.crop_left :]
