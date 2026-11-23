"""Block C: a small GRU that predicts the next event of a sequence (pitch or inter-onset interval).

One network per stream (pitch or rhythm), like IDyOM's cpitch and bioi models (D11).
Input at step t: event t-1 (a start symbol at t = 0). Output: a distribution over event t.
The network therefore only sees the past (no odd shifts; this is checked in tests/test_nn.py).
"""
import numpy as np
import torch
from torch import nn

VOCAB = {"pitch": 128, "rhythm": 193,      # MIDI pitches 0-127; intervals 0-192 (1/24 of a quarter note)
         "interval": 61}                    # D18: pitch intervals -30..+30 semitones, stored as 0..60
IGNORE = -100                               # target padding (excluded from the loss)


class SeqGRU(nn.Module):
    def __init__(self, vocab, emb=32, hidden=64, dropout=0.2):
        super().__init__()
        self.start = vocab                      # index of the start symbol
        self.emb = nn.Embedding(vocab + 1, emb)
        self.gru = nn.GRU(emb, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, x):
        """x: [batch, T] input indices -> logits [batch, T, vocab]."""
        h, _ = self.gru(self.emb(x))
        return self.out(self.drop(h))


def make_batch(seqs, start):
    """Variable-length sequences -> (inputs, targets), padded at the end.
    Input = start + seq[:-1]; target = seq. Padding comes after the real data, and since the
    GRU only looks backwards it does not affect the predictions for real events."""
    T = max(len(s) for s in seqs)
    x = torch.zeros(len(seqs), T, dtype=torch.long)
    y = torch.full((len(seqs), T), IGNORE, dtype=torch.long)
    for i, s in enumerate(seqs):
        s = torch.as_tensor(s, dtype=torch.long)
        x[i, 0] = start
        x[i, 1:len(s)] = s[:-1]
        y[i, :len(s)] = s
    return x, y


@torch.no_grad()
def surprisal(model, seq):
    """Surprisal (-log2 P) and entropy (bits) of every event in a complete sequence."""
    model.eval()
    x, y = make_batch([seq], model.start)
    logp = torch.log_softmax(model(x)[0], dim=-1)
    ic = -logp[torch.arange(len(seq)), y[0]] / np.log(2)
    h = -(logp.exp() * logp).sum(-1) / np.log(2)
    return ic.numpy(), h.numpy()
