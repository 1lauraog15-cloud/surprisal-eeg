"""Comprueba, descomprime y ordena los archivos de Dryad (Di Liberto et al. 2020).

Dataset: doi:10.5061/dryad.g1jwstqmh (licencia CC0-1.0).
Uso (desde la carpeta del proyecto):  python3 src/prepare_data.py

1. Busca los 3 archivos en data/raw/ (o en ~/Downloads, y los mueve).
2. Comprueba su huella SHA-256 contra la que publica Dryad.
3. Descomprime los zips y borra el zip grande del EEG (solo si todo fue bien).
4. Compara las MIDI de Dryad con las que trae IDyOMpy (stimuli/eLife).
"""
import hashlib
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DOWNLOADS = Path.home() / "Downloads"
IDYOMPY_STIMULI = ROOT / "IDyOMpy" / "stimuli" / "eLife"

# Huellas SHA-256 publicadas por la API de Dryad (versión 143854)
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
    """Devuelve la ruta en data/raw; si el archivo está en Descargas, lo mueve."""
    target = RAW / name
    if not target.exists() and (DOWNLOADS / name).exists():
        shutil.move(DOWNLOADS / name, target)
        print(f"  movido desde Descargas: {name}")
    return target


def unzip(zip_path, out_dir):
    with zipfile.ZipFile(zip_path) as z:
        needed = sum(i.file_size for i in z.infolist())
        free = shutil.disk_usage(RAW).free
        print(f"  {zip_path.name}: ocupa {needed / 1e9:.2f} GB descomprimido, "
              f"hay {free / 1e9:.1f} GB libres")
        if needed > free - 2e9:  # dejamos al menos 2 GB de margen
            raise SystemExit("  ✗ No hay espacio suficiente. No descomprimo.")
        z.extractall(out_dir)


def main():
    RAW.mkdir(parents=True, exist_ok=True)

    print("1) Buscando y comprobando archivos")
    for name, expected in EXPECTED.items():
        path = find_and_move(name)
        if not path.exists():
            if name == BIG_ZIP and (RAW / "cnd").exists():
                print(f"  ✓ {name}: ya descomprimido antes")
                continue
            raise SystemExit(f"  ✗ Falta {name} (ni en data/raw ni en Descargas)")
        ok = sha256(path) == expected
        print(f"  {'✓' if ok else '✗'} {name}")
        if not ok:
            raise SystemExit("  La huella no coincide: el archivo está incompleto o es otro.")

    print("2) Descomprimiendo")
    unzip(RAW / "diliBach_midi_4dryad.zip", RAW / "midi")
    if (RAW / BIG_ZIP).exists():
        unzip(RAW / BIG_ZIP, RAW / "cnd")
        (RAW / BIG_ZIP).unlink()
        print(f"  ✓ {BIG_ZIP} borrado tras descomprimir")

    print("3) MIDI de Dryad vs. MIDI de IDyOMpy (stimuli/eLife)")
    for mine in sorted(IDYOMPY_STIMULI.glob("*.mid")):
        matches = list((RAW / "midi").rglob(mine.name))
        if not matches:
            print(f"  ? {mine.name}: no está en el zip de Dryad")
            continue
        same = sha256(matches[0]) == sha256(mine)
        print(f"  {'✓ idéntica' if same else '✗ DISTINTA'}: {mine.name}")

    print("\nContenido de data/raw:")
    for p in sorted(RAW.rglob("*")):
        if p.is_file():
            print(f"  {p.stat().st_size / 1e6:9.2f} MB  {p.relative_to(RAW)}")


if __name__ == "__main__":
    main()
