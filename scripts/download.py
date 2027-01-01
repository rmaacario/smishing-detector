"""Download both datasets from their original sources and verify checksums."""
import hashlib
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SOURCES = {
    "moz_smishing.csv": (
        "https://huggingface.co/datasets/MOZNLP/MOZ-Smishing/resolve/main/test.csv",
        "814a11d9b05741c4b47eb0d0784b1fd12a2a076f83a714a9908bdda594986ab8",
    ),
    "imc25_smishing.csv": (
        "https://raw.githubusercontent.com/reportsmishing/Smishing-Dataset-IMC25/HEAD/dataset/final_dataset_output.csv",
        "1bbd1e9e82c3ea023112207b80da268a5c4a07d2353c2b0898360ab037fa9a64",
    ),
}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in SOURCES.items():
        path = RAW / name
        if not path.exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected and digest != expected:
            raise SystemExit(f"{name}: checksum {digest} does not match {expected}")
        print(f"{name}: {path.stat().st_size:,} bytes, sha256 {digest}")


if __name__ == "__main__":
    main()
