"""Checks, unpacks and organises the Dryad files (Di Liberto et al. 2020).

Dataset: doi:10.5061/dryad.g1jwstqmh (licence CC0-1.0).
Usage (from the project folder):  python3 src/prepare_data.py

1. Looks for the 3 files in data/raw/ (or in ~/Downloads, and moves them).
2. Checks their SHA-256 fingerprints against the ones published by Dryad.
3. Unpacks the zip files and deletes the large EEG zip (only if everything went well).
4. Compares the Dryad MIDI files with the copies shipped with IDyOMpy (stimuli/eLife).
"""
import hashlib
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DOWNLOADS = Path.home() / "Downloads"
IDYOMPY_STIMULI = ROOT / "IDyOMpy" / "stimuli" / "eLife"

# SHA-256 fingerprints published by the Dryad API (version 143854)
EXPECTED = {
    "readme_DiliBach_EEG.txt": "0ec5f0cdc206020f2d837850c4d679828b741616eddea635bebe26336eb2b908",
    "diliBach_midi_4dryad.zip": "647b9c5b0ec924d83543198c6f24605ba95a720b1e57dbbd0ef66fa66ba69403",
    "diliBach_4dryad_CND.zip": "92997ed29a72b404d8d2283cf8b23e4421a690661a64d5b29979eec39c829d9e",
}
BIG_ZIP = "diliBach_4dryad_CND.zip"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_and_move(name):
    """Returns the path in data/raw; if the file is in Downloads, moves it there first."""
    target = RAW / name
    if not target.exists() and (DOWNLOADS / name).exists():
        shutil.move(DOWNLOADS / name, target)
        print(f"  moved from Downloads: {name}")
    return target


def unzip(zip_path, out_dir):
    with zipfile.ZipFile(zip_path) as z:
        needed = sum(i.file_size for i in z.infolist())
        free = shutil.disk_usage(RAW).free
        print(f"  {zip_path.name}: {needed / 1e9:.2f} GB once unpacked, {free / 1e9:.1f} GB free")
        if needed > free - 2e9:  # keep at least 2 GB spare
            raise SystemExit("  ✗ Not enough disk space. Not unpacking.")
        z.extractall(out_dir)


def main():
    RAW.mkdir(parents=True, exist_ok=True)

    print("1) Finding and checking files")
    for name, expected in EXPECTED.items():
        path = find_and_move(name)
        if not path.exists():
            if name == BIG_ZIP and (RAW / "cnd").exists():
                print(f"  ✓ {name}: already unpacked")
                continue
            raise SystemExit(f"  ✗ {name} is missing (neither in data/raw nor in Downloads)")
        ok = sha256(path) == expected
        print(f"  {'✓' if ok else '✗'} {name}")
        if not ok:
            raise SystemExit("  Fingerprint mismatch: the file is incomplete or a different file.")

    print("2) Unpacking")
    unzip(RAW / "diliBach_midi_4dryad.zip", RAW / "midi")
    if (RAW / BIG_ZIP).exists():
        unzip(RAW / BIG_ZIP, RAW / "cnd")
        (RAW / BIG_ZIP).unlink()
        print(f"  ✓ {BIG_ZIP} deleted after unpacking")

    print("3) Dryad MIDI vs. IDyOMpy MIDI (stimuli/eLife)")
    for mine in sorted(IDYOMPY_STIMULI.glob("*.mid")):
        matches = list((RAW / "midi").rglob(mine.name))
        if not matches:
            print(f"  ? {mine.name}: not in the Dryad zip")
            continue
        same = sha256(matches[0]) == sha256(mine)
        print(f"  {'✓ identical' if same else '✗ DIFFERENT'}: {mine.name}")

    print("\nContents of data/raw:")
    for p in sorted(RAW.rglob("*")):
        if p.is_file():
            print(f"  {p.stat().st_size / 1e6:9.2f} MB  {p.relative_to(RAW)}")


if __name__ == "__main__":
    main()
