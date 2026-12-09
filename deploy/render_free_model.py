"""Fetch and verify the official quantized weights at image build time."""
import hashlib
import sys
from pathlib import Path
from urllib.request import urlopen

from backend.campus.index import MODEL, REVISION

FILES = {
    "tokenizer.json": ("tokenizer.json", "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
    "onnx/model_quint8_avx2.onnx": ("model.onnx", "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"),
}


def install(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for source, (name, expected) in FILES.items():
        with urlopen(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{source}", timeout=45) as response:
            data = response.read(30_000_000)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Pinned MiniLM checksum mismatch: {source}")
        (directory / name).write_bytes(data)


if __name__ == "__main__":
    install(Path(sys.argv[1]))
