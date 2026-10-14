"""Pruebas del bloque C (sin datos de EEG ni de Bach).   Uso: python tests/test_nn.py"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import nn_data as D  # noqa: E402
import train_nn  # noqa: E402
from nn_model import IGNORE, SeqGRU, make_batch, surprisal  # noqa: E402

torch.manual_seed(0)


def test_shift_and_padding_targets():
    x, y = make_batch([np.array([5, 6, 7]), np.array([9])], start=10)
    assert x[0].tolist() == [10, 5, 6] and y[0].tolist() == [5, 6, 7]       # entrada = inicio + pasado
    assert x[1, 0] == 10 and y[1].tolist() == [9, IGNORE, IGNORE]           # el relleno no cuenta


def test_no_peeking_at_the_future():
    m = SeqGRU(20).eval()
    a, b = np.array([1, 2, 3, 4, 5]), np.array([1, 2, 3, 9, 9])
    la, lb = (m(make_batch([s], m.start)[0])[0] for s in (a, b))
    assert torch.allclose(la[:4], lb[:4])          # la predicción del evento t no depende de t ni del futuro
    assert not torch.allclose(la[4], lb[4])


def test_padding_does_not_change_predictions():
    m = SeqGRU(20).eval()
    s, long = np.array([3, 1, 4]), np.array([1, 5, 9, 2, 6, 5])
    alone = m(make_batch([s], m.start)[0])[0]
    padded = m(make_batch([s, long], m.start)[0])[0, :3]
    assert torch.allclose(alone, padded, atol=1e-6)


def test_surprisal_in_bits():
    m = SeqGRU(20).eval()
    s = np.array([3, 1, 4, 1, 5])
    ic, h = surprisal(m, s)
    logits = m(make_batch([s], m.start)[0])[0]
    p = torch.softmax(logits, -1)[torch.arange(5), torch.as_tensor(s)]
    assert np.allclose(ic, -np.log2(p.detach().numpy()), atol=1e-5)
    assert (h <= np.log2(20) + 1e-5).all() and (h >= 0).all()


def test_learns_a_simple_pattern():
    seqs = [np.array([1, 2, 3] * 10)] * 40
    m, epoch, val_bits, _, _ = train_nn.train(seqs, seqs[:5], "pitch", hidden=16, seed=0)
    print(f"  patrón repetido: validación {val_bits:.3f} bits/evento (época {epoch})")
    assert val_bits < 0.3


def test_split_has_no_overlap_and_augments_only_training():
    corpus = D.load_train()
    tr, va = train_nn.split(list(corpus))
    assert not set(tr) & set(va) and len(tr) + len(va) == len(corpus) == 947
    assert len(train_nn.sequences(corpus, tr, "pitch", True)) == 12 * len(tr)
    assert not any("audio" in n for n in corpus)                    # ninguna pieza de Bach
    print(f"  {len(tr)} melodías de entrenamiento / {len(va)} de validación")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            print(name)
            fn()
    print("OK")
