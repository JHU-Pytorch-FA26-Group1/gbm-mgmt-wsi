"""Embed every tile of a package with a frozen encoder (H0-mini by default), once, resumably.

H0-mini (bioptimus/H0-mini on Hugging Face, gated: accept its terms and log in first) is a ViT-B/14
distilled from H-optimus-0. It is loaded and its features taken as its model card shows: timm
with mlp_layer=SwiGLUPacked and act_layer=SiLU, the transform from its pretrained config, and per
tile the CLS token (768 values) followed by the mean of the patch tokens (768), 1,536 in all. Its
training tiles came from 6,093 TCGA slides without labels, so our TCGA slides may be among them.

--model swin_v2_t embeds with the backbone our Swin runs fine-tune, before any training: torchvision
Swin V2-T with ImageNet weights (training/backbones/swin.py, head removed), fed as training feeds it
(ImageNet-normalized, then resized 224 -> 256 px bicubic without cropping, as configs/he2024.yaml),
one 768-value pooled vector per tile. --model convnext_v2_t does the same for our ConvNeXt runs'
backbone: timm convnextv2_tiny.fcmae_ft_in22k_in1k (training/backbones/convnext.py, head removed),
fed the 224 px tiles ImageNet-normalized without resizing or cropping (configs/train.yaml:
input_size null), one 768-value pooled vector per tile. Encoders are recorded, and probe.py refuses
to join folders embedded differently.

An output folder holds embeddings.npy (float16, one row per tile, in the order of tiles.csv),
tiles.csv, progress.json while running and record.json when complete. Rerunning the same command
resumes after the last saved batch. The licence (CC BY-NC-ND 4.0) allows research use; keep the
embeddings out of git.
"""
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import loader
from common import sha256_file
from training import data

MODEL_ID = "hf-hub:bioptimus/H0-mini"
TILE_COLUMNS = ("source", "patient_id", "slide_id", "patch_id")
SAVE_EVERY = 20   # batches between progress saves


class SwinInput:  # pylint: disable=too-few-public-methods
    """PIL tile -> the tensor our training feeds a backbone: ImageNet-normalized, then resized
    (bicubic, no crop) to `size` px, as training/models.py's Resize does; 224 leaves tiles as they
    are (ConvNeXt)."""

    def __init__(self, size=256):
        self.size = size

    def __call__(self, image):
        tensor = data.to_tensor(np.asarray(image))
        if tensor.shape[-1] != self.size:
            tensor = torch.nn.functional.interpolate(tensor[None], size=(self.size, self.size),
                                                     mode="bicubic", align_corners=False)[0]
        return tensor


def pooled(model, images):
    """(n, width): the backbone's pooled output (Swin V2-T's head is removed)."""
    return model(images)


def load_swin(pretrained=True):
    """(model, transform, facts, extract): ImageNet Swin V2-T, as training builds it."""
    # pylint: disable=import-outside-toplevel
    import torchvision
    from training.backbones import swin
    model, width = swin.build(None, pretrained=pretrained)
    facts = {"model": "torchvision swin_v2_t IMAGENET1K_V1" if pretrained else "swin_v2_t random",
             "torchvision": torchvision.__version__,
             "data_config": {"input_size": [3, 256, 256], "interpolation": "bicubic, no crop",
                             "mean": data.IMAGENET_MEAN.tolist(),
                             "std": data.IMAGENET_STD.tolist()},
             "features": "pooled final stage", "width": width}
    return model, SwinInput(256), facts, pooled


def load_convnext(pretrained=True):
    """(model, transform, facts, extract): ConvNeXt V2-T (FCMAE, IN-22k, IN-1k), as training builds
    it; tiles go in at 224 px, ImageNet-normalized, as training feeds them (no resize, no crop)."""
    # pylint: disable=import-outside-toplevel
    import timm
    from training.backbones import convnext
    model, width = convnext.build(None, pretrained=pretrained)
    name = "timm convnextv2_tiny.fcmae_ft_in22k_in1k"
    facts = {"model": name if pretrained else "convnext_v2_t random", "timm": timm.__version__,
             "data_config": {"input_size": [3, 224, 224], "interpolation": "none (224 px tiles)",
                             "mean": data.IMAGENET_MEAN.tolist(),
                             "std": data.IMAGENET_STD.tolist()},
             "features": "pooled final stage", "width": width}
    return model, SwinInput(224), facts, pooled


ENCODERS = {"h0-mini": "load_model", "swin_v2_t": "load_swin", "convnext_v2_t": "load_convnext"}


def load_model():
    """(model, transform, facts) for H0-mini, as its model card loads it."""
    # pylint: disable=import-outside-toplevel
    import timm
    from timm.data import create_transform, resolve_data_config
    model = timm.create_model(MODEL_ID, pretrained=True, mlp_layer=timm.layers.SwiGLUPacked,
                              act_layer=torch.nn.SiLU)
    config = resolve_data_config(model.pretrained_cfg, model=model)
    facts = {"model": MODEL_ID, "timm": timm.__version__, "data_config": {
        key: list(value) if isinstance(value, tuple) else value for key, value in config.items()}}
    return model, create_transform(**config), facts


def features(model, images):
    """(n, 1536): the CLS token, then the mean of the patch tokens (registers left out)."""
    tokens = model(images)
    if tokens.ndim != 3:
        raise RuntimeError(f"expected tokens (n, tokens, width), got {tuple(tokens.shape)}")
    patches = tokens[:, model.num_prefix_tokens:]
    return torch.cat([tokens[:, 0], patches.mean(dim=1)], dim=1)


class TileImages(Dataset):
    """Tiles `start` onward of `tiles`, each read, optionally stain-normalized, then transformed."""

    def __init__(self, tiles, package, transform, normalizer=None, start=0):
        self.tiles = tiles
        self.package = package
        self.transform = transform
        self.normalizer = normalizer
        self.start = start
        self._reader, self._pid = None, None

    def __getstate__(self):
        return {**self.__dict__, "_reader": None, "_pid": None}

    def __len__(self):
        return len(self.tiles) - self.start

    def __getitem__(self, index):
        if self._reader is None or self._pid != os.getpid():
            self._reader, self._pid = loader.TileReader(self.package), os.getpid()
        row = self.tiles.iloc[self.start + index]
        rgb = self._reader.read(row)
        if self.normalizer is not None:
            rgb = self.normalizer.for_slide(row["slide_id"]).transform(rgb)
        return self.transform(Image.fromarray(rgb))


def pick_device(name):
    """The torch device for `name`; "auto" takes CUDA, then Apple's GPU (mps), then the CPU."""
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def run(package, out, *, device="auto",  # pylint: disable=too-many-arguments,too-many-locals,too-many-statements
        batch_size=64, workers=0, vahadane_file=None, model_loader=load_model):
    """Embed every tile of `package` into `out`, resuming a run that stopped; returns record.json's
    contents. `model_loader` returns (model, transform, facts), H0-mini-style (features(), width
    2 * num_features), or (model, transform, facts, extract) with the width in facts."""
    package, out = Path(package), Path(out)
    tiles = loader.load_modeling(package)
    index = tiles.loc[:, list(TILE_COLUMNS)]
    index_text = index.to_csv(index=False)
    settings = {"package": package.name,
                "modeling_sha256": sha256_file(package / "modeling_patches.csv"),
                "tiles": len(tiles), "stain": "vahadane" if vahadane_file else "none",
                "vahadane_file": Path(vahadane_file).name if vahadane_file else None}
    out.mkdir(parents=True, exist_ok=True)
    progress_path, array_path = out / "progress.json", out / "embeddings.npy"
    if (out / "record.json").exists():
        raise RuntimeError(f"{out} is already complete")
    device = pick_device(device)
    loaded = model_loader()
    model, transform, model_facts = loaded[:3]
    extract = loaded[3] if len(loaded) > 3 else features
    model = model.to(device).eval()
    width = model_facts.get("width") or 2 * model.num_features
    done = 0
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress["settings"] != settings or progress["tiles_sha256"] != _sha256_text(index_text):
            raise RuntimeError(f"{out} holds another run's embeddings; use a new --out")
        done = progress["done"]
        array = np.load(array_path, mmap_mode="r+")
        if array.shape != (len(tiles), width):
            raise RuntimeError(f"{array_path.name} has shape {array.shape}")
    else:
        (out / "tiles.csv").write_text(index_text, encoding="utf-8")
        array = np.lib.format.open_memmap(array_path, mode="w+", dtype=np.float16,
                                          shape=(len(tiles), width))
    normalizer = None
    if vahadane_file:
        from training import stain  # pylint: disable=import-outside-toplevel
        normalizer, _ = stain.load(vahadane_file, set(tiles["slide_id"]))
    batches = DataLoader(TileImages(tiles, package, transform, normalizer, start=done),
                         batch_size=batch_size, num_workers=workers,
                         multiprocessing_context=data.worker_context(workers))
    from tqdm import tqdm  # pylint: disable=import-outside-toplevel
    started = time.perf_counter()

    def save(count):
        array.flush()
        progress_path.write_text(json.dumps({"settings": settings, "done": count,
                                             "tiles_sha256": _sha256_text(index_text),
                                             "model": model_facts}, indent=2), encoding="utf-8")

    with torch.inference_mode(), tqdm(total=len(tiles), initial=done, unit="tile") as bar:  # pylint: disable=disallowed-name
        for number, images in enumerate(batches, start=1):
            if str(device).startswith("cuda"):
                with torch.autocast("cuda", dtype=torch.float16):
                    vectors = extract(model, images.to(device))
            else:
                vectors = extract(model, images.to(device))
            array[done:done + len(images)] = vectors.float().cpu().numpy().astype(np.float16)
            done += len(images)
            bar.update(len(images))
            if number % SAVE_EVERY == 0:
                save(done)
    save(done)
    if done != len(tiles) or not np.isfinite(np.asarray(array[-1], dtype=np.float32)).all():
        raise RuntimeError(f"embedded {done} of {len(tiles)} tiles")
    record = {**settings, "features": "cls + mean of patch tokens", **model_facts, "width": width,
              "device": str(device), "batch_size": batch_size,
              "embeddings_sha256": sha256_file(array_path),
              "tiles_csv_sha256": sha256_file(out / "tiles.csv"),
              "seconds_this_session": round(time.perf_counter() - started, 1),
              "finished_at_utc": datetime.now(timezone.utc).isoformat()}
    (out / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    progress_path.unlink()
    return record


def load(out):
    """(embeddings float32 array, tiles table) from a completed folder; checks both hashes."""
    import pandas as pd  # pylint: disable=import-outside-toplevel
    out = Path(out)
    record = json.loads((out / "record.json").read_text())
    for name, key in (("embeddings.npy", "embeddings_sha256"), ("tiles.csv", "tiles_csv_sha256")):
        if sha256_file(out / name) != record[key]:
            raise ValueError(f"{name} differs from record.json")
    return (np.load(out / "embeddings.npy").astype(np.float32),
            pd.read_csv(out / "tiles.csv", dtype=str, keep_default_na=False))
