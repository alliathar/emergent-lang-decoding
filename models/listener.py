"""The listener: reads the message, looks at K candidates, and scores each one.

Message -> embeddings -> GRU or LSTM -> one "meaning" vector m.
Each candidate (image or attribute vector) -> the listener's own encoder -> vector c_k.
Score_k = m . c_k, and a softmax over the K scores gives the choice.
The dot product means the listener must learn to put the message and the
matching image close together in the same vector space.
"""

from __future__ import annotations

import torch
from torch import nn

from models.speaker import STOP
from models.vision import build_encoder


class Listener(nn.Module):
    def __init__(
        self,
        vocab_size: int = 10,
        feature_dim: int = 128,
        hidden_dim: int = 128,
        rnn: str = "gru",
        encoder: str = "small",
        input_shape: tuple[int, ...] = (3, 64, 64),
        variable_length: bool = False,
        output_sigmoid: bool = False,
    ) -> None:
        super().__init__()
        if rnn not in ("gru", "lstm"):
            raise ValueError(f"rnn must be 'gru' or 'lstm', got {rnn!r}")
        self.variable_length = variable_length
        self.encoder = build_encoder(encoder, feature_dim, tuple(input_shape), output_sigmoid)
        # Linear on one-hots (instead of nn.Embedding on integers) so gradients reach the speaker.
        self.symbol_embed = nn.Linear(vocab_size, hidden_dim, bias=False)
        # Separate attribute names keep Level 1 checkpoints (which have `gru`) loadable.
        self.rnn_kind = rnn
        if rnn == "gru":
            self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        else:
            self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.to_feature = nn.Linear(hidden_dim, feature_dim)

    def encode_message(self, onehots: torch.Tensor) -> torch.Tensor:
        """onehots: (B, L, V) -> (B, feature_dim).

        With variable_length, the message ends at the first stop symbol (0): the RNN state is
        read right after it, so the padding that follows has no effect.
        """
        rnn = self.gru if self.rnn_kind == "gru" else self.lstm
        outputs, state = rnn(self.symbol_embed(onehots))
        if not self.variable_length:
            h = state[0] if isinstance(state, tuple) else state  # the LSTM returns (h, c)
            return self.to_feature(h[-1])
        is_stop = onehots.argmax(dim=-1) == STOP
        last = torch.where(is_stop.any(dim=1), is_stop.float().argmax(dim=1), onehots.shape[1] - 1)
        return self.to_feature(outputs[torch.arange(len(outputs), device=outputs.device), last])

    def forward(self, onehots: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """onehots: (B, L, V); candidates: (B, K, *input_shape) -> logits (B, K)."""
        message = self.encode_message(onehots)
        images = self.encoder(candidates)
        return torch.einsum("bd,bkd->bk", message, images)
