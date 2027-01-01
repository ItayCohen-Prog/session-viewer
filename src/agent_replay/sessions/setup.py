"""Download the local embedding runtime (llama.cpp) and model, with pinned checksums."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import httpx

from .config import Config

LLAMA_BUILD = "b11552"
LLAMA_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_BUILD}"
ARTIFACTS = {
    "cuda": [
        (f"llama-{LLAMA_BUILD}-bin-ubuntu-cuda-13.4-x64.tar.gz",
         "cd3397bc9bed31776d6c9b0a59437b476e563f611740ba6eabcbcb3319ae6c9d"),
        (f"cudart-llama-{LLAMA_BUILD}-bin-ubuntu-cuda-13.4-x64.tar.gz",
         "2da7d7611d8086ab0fdcc8c362b400202a9cc714e59b0293b91bf24d8d3086bf"),
    ],
    "vulkan": [(f"llama-{LLAMA_BUILD}-bin-ubuntu-vulkan-x64.tar.gz", None)],
    "cpu": [(f"llama-{LLAMA_BUILD}-bin-ubuntu-x64.tar.gz", None)],
}
MODEL_URL = "https://huggingface.co/mradermacher/harrier-oss-v1-0.6b-GGUF/resolve/main/harrier-oss-v1-0.6b.f16.gguf"
MODEL_F16 = "harrier-oss-v1-0.6b.f16.gguf"
MODEL_F16_SHA = "f3af313d8f58b59f282bdf7299a6ad738efdcb0644e7a98ee6deb106336e717a"


def _download(url: str, dest: Path, sha256: str | None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    h = hashlib.sha256()
    with httpx.stream("GET", url, follow_redirects=True, timeout=600) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                h.update(chunk)
    if sha256 and h.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"checksum mismatch for {url}")
    tmp.replace(dest)


def _flavour() -> str:
    if shutil.which("nvidia-smi"):
        try:
            subprocess.run(["nvidia-smi", "-L"], check=True, capture_output=True, timeout=10)
            return "cuda"
        except (subprocess.SubprocessError, OSError):
            pass
    if Path("/usr/lib/libvulkan.so.1").exists():
        return "vulkan"
    return "cpu"


def setup(cfg: Config, force: bool = False) -> int:
    runtime = cfg.runtime_dir / "llama.cpp"
    have = list(runtime.glob(f"llama-{LLAMA_BUILD}/llama-server"))
    if force or not have:
        flavour = _flavour()
        print(f"installing llama.cpp {LLAMA_BUILD} ({flavour}) into {runtime}")
        with tempfile.TemporaryDirectory(prefix="sv-setup-") as td:
            for name, sha in ARTIFACTS[flavour]:
                archive = Path(td) / name
                _download(f"{LLAMA_BASE}/{name}", archive, sha)
                with tarfile.open(archive) as tar:
                    tar.extractall(runtime, filter="data")
    else:
        print(f"llama.cpp {LLAMA_BUILD} already installed")

    models = cfg.models_dir
    target = models / cfg.embedding.local_model_file
    if force or not target.exists():
        f16 = models / MODEL_F16
        if not f16.exists():
            print("downloading harrier-oss-v1-0.6b (1.2 GB)")
            _download(MODEL_URL, f16, MODEL_F16_SHA)
        if target.name != f16.name:
            quant = next(runtime.glob(f"llama-{LLAMA_BUILD}/llama-quantize"))
            libs = ":".join([str(quant.parent)] + [str(p) for p in runtime.glob("cudart-*")])
            print(f"quantising to {target.name}")
            subprocess.run([str(quant), str(f16), str(target), "Q8_0"], check=True,
                           env={"LD_LIBRARY_PATH": libs}, capture_output=True)
    print(f"model ready: {target}")
    return 0
