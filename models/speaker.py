"""The speaker: looks at the target image and emits L discrete symbols.

The hard part of emergent communication is that symbols are *discrete*: you
cannot backpropagate through "pick symbol 7". We support two standard fixes:

- gumbel (Havrylov & Titov 2017): straight-through Gumbel-softmax. The forward
  pass sends a true one-hot symbol, but the backward pass pretends we sent the
  soft probabilities, so gradients still reach the speaker.
- reinforce: sample symbols and treat the listener's success as a reward.
  No gradient flows through the message; the speaker learns from the policy
  gradient (log-prob of what it said) * (how well it went - baseline).
- paper: Lazaridou et al. 2018. The speaker samples exactly as in `reinforce`; the
  difference is in training (train.py): the listener is a policy too, and both learn
  by REINFORCE from a 0/1 reward.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from models.vision import build_encoder

MODES = ("gumbel", "reinforce", "paper")
# With variable_length, symbol 0 means "end of message" (the paper's stop symbol): the speaker may
# stop before msg_len, and every position after the stop is padded with 0. The alphabet of
# vocab_size symbols includes it.
STOP = 0
RNNS = ("gru", "lstm")


@dataclass
class Message:
    """What the speaker produced for a batch.

    symbols:   (B, L) integer symbols in [0, V). With variable_length, padded with STOP after the stop.
    onehots:   (B, L, V) one-hot symbols. In gumbel training mode these carry
               straight-through gradients; otherwise they are constants.
    log_probs: (B,) log-probability of the whole message (sum over positions), for REINFORCE.
    entropy:   (B,) mean per-position entropy of the speaker's distribution (over the positions
               actually spoken, up to and including the stop symbol).
    """

    symbols: torch.Tensor
    onehots: torch.Tensor
    log_probs: torch.Tensor
    entropy: torch.Tensor


def gumbel_softmax_st(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Straight-through Gumbel-softmax, written out so each step is visible.

    1. Add Gumbel noise to the logits: argmax(logits + g) is an exact sample
       from softmax(logits) (the "Gumbel-max trick").
    2. soft = softmax((logits + g) / temperature) is a differentiable
       approximation of that sample; lower temperature = closer to one-hot.
    3. Return hard + (soft - soft.detach()): numerically equal to the hard
       one-hot, but its gradient is the gradient of `soft`.
    """
    uniform = torch.rand_like(logits).clamp_(1e-10, 1.0 - 1e-10)
    gumbel = -torch.log(-torch.log(uniform))
    soft = F.softmax((logits + gumbel) / temperature, dim=-1)
    hard = F.one_hot(soft.argmax(dim=-1), logits.shape[-1]).to(soft.dtype)
    return hard + soft - soft.detach()


class Speaker(nn.Module):
    """Encoder features -> initial RNN state -> one symbol per step, fed back as the next input.

    rnn="lstm" is the paper's single-layer LSTM (its cell state starts at zero); "gru" is Level 1's.
    """

    def __init__(
        self,
        vocab_size: int = 10,
        msg_len: int = 3,
        feature_dim: int = 128,
        hidden_dim: int = 128,
        mode: str = "gumbel",
        temperature: float = 1.0,
        rnn: str = "gru",
        encoder: str = "small",
        input_shape: tuple[int, ...] = (3, 64, 64),
        variable_length: bool = False,
        output_sigmoid: bool = False,
    ) -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if rnn not in RNNS:
            raise ValueError(f"rnn must be one of {RNNS}, got {rnn!r}")
        self.vocab_size, self.msg_len = vocab_size, msg_len
        self.mode, self.temperature, self.rnn = mode, temperature, rnn
        self.variable_length = variable_length
        self.encoder = build_encoder(encoder, feature_dim, tuple(input_shape), output_sigmoid)
        self.init_hidden = nn.Linear(feature_dim, hidden_dim)
        # A linear map from one-hot to embedding, so straight-through gradients can pass through it.
        self.symbol_embed = nn.Linear(vocab_size, hidden_dim, bias=False)
        self.start = nn.Parameter(torch.zeros(hidden_dim))  # learned "begin message" input
        # Separate attribute names keep Level 1 checkpoints (which have `gru`) loadable.
        if rnn == "gru":
            self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        else:
            self.lstm = nn.LSTMCell(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def forward(self, images: torch.Tensor) -> Message:
        """images: (B, *input_shape). In eval mode the speaker is greedy (argmax) and deterministic."""
        h = torch.tanh(self.init_hidden(self.encoder(images)))
        c = torch.zeros_like(h)  # LSTM cell state (unused by the GRU)
        x = self.start.expand(images.shape[0], -1)
        symbols, onehots, log_probs, entropies, valid = [], [], [], [], []
        alive = torch.ones(images.shape[0], dtype=torch.bool, device=h.device)  # no stop symbol yet
        stop_onehot = F.one_hot(torch.zeros_like(alive, dtype=torch.long), self.vocab_size).float()
        for _ in range(self.msg_len):
            if self.rnn == "gru":
                h = self.gru(x, h)
            else:
                h, c = self.lstm(x, (h, c))
            logits = self.out(h)
            dist = Categorical(logits=logits)
            if not self.training:
                sym = logits.argmax(dim=-1)
                onehot = F.one_hot(sym, self.vocab_size).float()
            elif self.mode == "gumbel":
                onehot = gumbel_softmax_st(logits, self.temperature)
                sym = onehot.argmax(dim=-1)
            else:
                sym = dist.sample()
                onehot = F.one_hot(sym, self.vocab_size).float()
            if self.variable_length:
                # After the stop symbol the message is over: pad with STOP, which costs no
                # log-probability and adds no entropy, so REINFORCE ignores those positions.
                sym = torch.where(alive, sym, STOP)
                onehot = torch.where(alive[:, None], onehot, stop_onehot)
            mask = alive.float()
            symbols.append(sym)
            onehots.append(onehot)
            log_probs.append(dist.log_prob(sym) * mask)
            entropies.append(dist.entropy() * mask)
            valid.append(mask)
            if self.variable_length:
                alive = alive & (sym != STOP)
            x = self.symbol_embed(onehot)
        n_valid = torch.stack(valid, dim=1).sum(dim=1)
        return Message(
            symbols=torch.stack(symbols, dim=1),
            onehots=torch.stack(onehots, dim=1),
            log_probs=torch.stack(log_probs, dim=1).sum(dim=1),
            entropy=torch.stack(entropies, dim=1).sum(dim=1) / n_valid,
        )
