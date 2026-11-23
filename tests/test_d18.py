"""D18 tests: chunking and interval encoding (no EEG data needed).   Usage: python tests/test_d18.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import d18_intervals as M  # noqa: E402
from nn_model import VOCAB  # noqa: E402


def test_chunks_rebuild_the_sequence_without_overlap():
    rng = np.random.default_rng(0)
    seq = np.arange(1000)
    chunks = M.chunk(seq, np.array([8, 40, 44, 185]), rng)
    assert np.array_equal(np.concatenate(chunks), seq)                 # nothing lost, nothing repeated
    assert all(len(c) >= M.MIN_LEN for c in chunks)                     # short remainder joined


def test_chunk_lengths_follow_the_given_lengths():
    rng = np.random.default_rng(1)
    chunks = M.chunk(np.arange(10000), np.array([20, 60]), rng)
    assert set(map(len, chunks[:-1])) <= {20, 60}                      # only the last can differ


def test_short_sequence_is_one_chunk():
    assert len(M.chunk(np.arange(5), np.array([40]), np.random.default_rng(0))) == 1


def test_intervals_are_transposition_invariant_and_in_vocabulary():
    p = np.array([60, 62, 64, 59, 71, 41])
    iv = M.to_intervals(p)
    assert np.array_equal(iv, M.to_intervals(p + 7))
    assert np.array_equal(iv - M.IV_MAX, np.diff(p))
    assert iv.min() >= 0 and iv.max() < VOCAB["interval"]


def test_matched_chunking_is_deterministic_and_whole_when_not_matched():
    seqs = {"b": np.arange(300), "a": np.arange(200)}
    lengths = np.array([30, 50])
    one = M.as_chunks(seqs, "Flamenco automatic", True, lengths)
    two = M.as_chunks(seqs, "Flamenco automatic", True, lengths)
    assert all(len(one[k]) == len(two[k]) and all(np.array_equal(x, y) for x, y in zip(one[k], two[k])) for k in seqs)
    whole = M.as_chunks(seqs, "Flamenco automatic", False, lengths)
    assert all(len(v) == 1 for v in whole.values())
    assert all(len(v) == 1 for v in M.as_chunks(seqs, "Western", True, lengths).values())   # Western never cut


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
