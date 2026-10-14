"""Bloque C: GRU pequeña que predice el siguiente evento de una secuencia (altura o intervalo).

Una red por flujo (altura o ritmo), como los modelos cpitch y bioi de IDyOM (D11).
Entrada en el paso t: el evento t−1 (en t = 0, un símbolo de inicio). Salida: distribución
sobre el evento t. Así la red solo ve el pasado (sin desplazamientos raros: se comprueba en
tests/test_nn.py).
"""
import numpy as np
import torch
from torch import nn

VOCAB = {"pitch": 128, "rhythm": 193}      # alturas MIDI 0–127; intervalos 0–192 (1/24 de negra)
IGNORE = -100                               # relleno de los objetivos (no cuenta en la pérdida)


class SeqGRU(nn.Module):
    def __init__(self, vocab, emb=32, hidden=64, dropout=0.2):
        super().__init__()
        self.start = vocab                      # índice del símbolo de inicio
        self.emb = nn.Embedding(vocab + 1, emb)
        self.gru = nn.GRU(emb, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, x):
        """x: [lote, T] de índices de entrada -> logits [lote, T, vocab]."""
        h, _ = self.gru(self.emb(x))
        return self.out(self.drop(h))


def make_batch(seqs, start):
    """Secuencias de longitud variable -> (entradas, objetivos) con relleno al final.
    Entrada = inicio + seq[:-1]; objetivo = seq. El relleno va detrás de los datos reales, y
    como la GRU solo mira hacia atrás, no afecta a las predicciones de los eventos reales."""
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
    """Surprisal (−log2 P) y entropía (bits) de cada evento de una secuencia completa."""
    model.eval()
    x, y = make_batch([seq], model.start)
    logp = torch.log_softmax(model(x)[0], dim=-1)
    ic = -logp[torch.arange(len(seq)), y[0]] / np.log(2)
    h = -(logp.exp() * logp).sum(-1) / np.log(2)
    return ic.numpy(), h.numpy()
