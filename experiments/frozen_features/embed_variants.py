"""Per-tile embeddings of every TCGA patient's evaluation pool from several encoders and stains.

    python experiments/frozen_features/embed_variants.py --package PACKAGE [--device cuda]
        [--tiles 1000] [--workers 8] [--encoders swin,uni] [--tumor-list ids.txt.gz]
        [--reference-meta tiles_meta_128.csv] [--out incoming/frozen_probe]

Each tile is read once, stain-normalized with the training runs' global reference (and also left
raw), then fed to the chosen encoders: Swin V2-T and ConvNeXt V2-T (ImageNet weights, the
pipeline's backbones), Phikon and Phikon-v2 (owkin, CLS token), UNI (MahmoodLab, class token),
Virchow and Virchow2 (paige-ai, class token plus the mean patch token, as their cards say).
Saves tiles_<encoder>_<norm|raw>.npy (tiles x dim), tiles_meta.csv and embed_record.json in --out.

The pool per patient is the training pipeline's own seeded draw, so a smaller --tiles gives a
subset of a larger one. --reference-meta (an earlier run's tiles_meta.csv) adds a column
in_reference marking the tiles that run used, so a screen can be limited to them and reproduce
that run. --tumor-list (patch ids, one per line, .gz ok) adds in_tumor, so a screen can use the
tumor tiles of the same sample without a second embedding pass. UNI, Virchow and Virchow2 are
gated: accept their licenses on Hugging Face and put a read token in HF_TOKEN.
"""
import argparse
import gzip
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
REPO = next(p for p in (HERE, *HERE.parents) if (p / "training" / "__init__.py").exists())
sys.path.insert(0, str(REPO))
# pylint: disable=wrong-import-position,import-error
from training import config, data, experiment, models  # noqa: E402

# model -> (stain variants kept, fp16 autocast on cuda). The first four reproduce the Nov 25
# screen and stay in fp32.
MODELS = {
    "swin": (("norm", "raw"), False),
    "convnext": (("norm",), False),
    "phikon": (("norm", "raw"), False),
    "phikonv2": (("norm", "raw"), False),
    "uni": (("norm", "raw"), True),
    "virchow": (("norm", "raw"), True),
    "virchow2": (("norm", "raw"), True),
}
HUB = {"phikon": "owkin/phikon", "phikonv2": "owkin/phikon-v2", "uni": "MahmoodLab/UNI",
       "virchow": "paige-ai/Virchow", "virchow2": "paige-ai/Virchow2"}


class HuggingFaceCls(torch.nn.Module):
    """A transformers encoder returning the CLS token."""

    def __init__(self, name):
        super().__init__()
        from transformers import AutoModel  # pylint: disable=import-outside-toplevel
        self.model = AutoModel.from_pretrained(name)

    def forward(self, tiles):
        """(n, 3, 224, 224) -> (n, hidden)."""
        return self.model(pixel_values=tiles).last_hidden_state[:, 0]


class Uni(torch.nn.Module):
    """UNI as its card loads it; the output is the 1024-dimensional tile embedding."""

    def __init__(self):
        super().__init__()
        import timm  # pylint: disable=import-outside-toplevel
        self.model = timm.create_model("hf-hub:MahmoodLab/UNI", pretrained=True,
                                       init_values=1e-5, dynamic_img_size=True)

    def forward(self, tiles):
        """(n, 3, 224, 224) -> (n, 1024)."""
        return self.model(tiles)


class Virchow(torch.nn.Module):
    """Virchow or Virchow2: class token plus the mean patch token, register tokens skipped."""

    def __init__(self, name, registers):
        super().__init__()
        import timm  # pylint: disable=import-outside-toplevel
        from timm.layers import SwiGLUPacked  # pylint: disable=import-outside-toplevel
        self.model = timm.create_model(f"hf-hub:{name}", pretrained=True,
                                       mlp_layer=SwiGLUPacked, act_layer=torch.nn.SiLU)
        self.skip = 1 + registers

    def forward(self, tiles):
        """(n, 3, 224, 224) -> (n, 2560)."""
        out = self.model(tiles)
        return torch.cat([out[:, 0], out[:, self.skip:].mean(1)], dim=-1)


def build_module(name, settings):
    """The encoder `name` as a module returning one embedding per tile."""
    if name in ("swin", "convnext"):
        return models.build_model(settings, f"{name}_v2_t").backbone
    if name in ("phikon", "phikonv2"):
        return HuggingFaceCls(HUB[name])
    if name == "uni":
        return Uni()
    return Virchow(HUB[name], registers=0 if name == "virchow" else 4)


class PairedChunks(Dataset):
    """Item i: the stain-normalized and the raw tensors of chunk i, for loader workers."""

    def __init__(self, chunks, normalized, plain):
        self.chunks, self.normalized, self.plain = chunks, normalized, plain

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, index):
        rows = [row for _, row in self.chunks[index][1].iterrows()]
        return (torch.stack([self.normalized.tile(row) for row in rows]),
                torch.stack([self.plain.tile(row) for row in rows]))


def hub_revisions(names):
    """{repo: commit sha} of the Hub models used, so the run says which weights it saw."""
    try:
        from huggingface_hub import HfApi  # pylint: disable=import-outside-toplevel
        return {HUB[n]: HfApi().model_info(HUB[n]).sha for n in names if n in HUB}
    except Exception:  # pylint: disable=broad-except
        return {}


def parse_args():
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--package", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    parser.add_argument("--tiles", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--encoders", default=",".join(MODELS))
    parser.add_argument("--tumor-list")
    parser.add_argument("--reference-meta")
    parser.add_argument("--out", default="incoming/frozen_probe")
    args = parser.parse_args()
    unknown = [n for n in args.encoders.split(",") if n not in MODELS]
    if unknown:
        parser.error(f"unknown encoders {unknown}; choose from {sorted(MODELS)}")
    return args


def make_loader(args, settings):
    """(chunks, loader): every patient's pool in a fixed order, normalized and raw tensors."""
    tiles, groups = data.split_patients(experiment.read_tiles(settings), 0)
    patients = sorted(groups["train"] + groups["validation"])
    package = config.repo_path(settings["package_dir"])
    plain = data.TilePipeline(package, settings)
    normalizer, record = experiment.build_normalizer(settings, 0, tiles, plain.reader,
                                                     Path(tempfile.mkdtemp()))
    normalized = data.TilePipeline(package, settings, normalizer, record["failure_log"])
    chunks = data.EvalChunks(tiles, patients, settings, normalized).chunks
    loader = DataLoader(PairedChunks(chunks, normalized, plain), batch_size=None, shuffle=False,
                        num_workers=args.workers,
                        multiprocessing_context=data.worker_context(args.workers))
    return chunks, patients, loader


class Embedder:
    """Runs batches through every chosen encoder, each result going into a memory-mapped array."""

    def __init__(self, args, settings, total):
        self.names = args.encoders.split(",")
        self.device = torch.device(args.device)
        self.modules = {name: build_module(name, settings).to(self.device).eval()
                        for name in self.names}
        self.out, self.total = Path(args.out), total
        self.outputs, self.seconds = {}, {name: 0.0 for name in self.names}

    def add(self, norm, raw, start):
        """Embed one chunk of tiles, stored from row `start`."""
        for name, module in self.modules.items():
            stains, half = MODELS[name]
            for stain in stains:
                batch = (norm if stain == "norm" else raw).to(self.device)
                tick = time.time()
                with torch.autocast(device_type=self.device.type, dtype=torch.float16,
                                    enabled=half and self.device.type == "cuda"):
                    result = module(batch).float().cpu().numpy()
                self.seconds[name] += time.time() - tick
                key = f"{name}_{stain}"
                if key not in self.outputs:
                    self.outputs[key] = np.lib.format.open_memmap(
                        self.out / f"tiles_{key}.npy", mode="w+", dtype=np.float32,
                        shape=(self.total, result.shape[1]))
                self.outputs[key][start:start + len(norm)] = result

    def flush(self):
        """Write every array to disk."""
        for array in self.outputs.values():
            array.flush()


def embed_all(args, settings, chunks, loader):
    """Run every chunk through every encoder; returns ({key: memory-mapped array}, seconds)."""
    total = sum(len(rows) for _, rows in chunks)
    embedder = Embedder(args, settings, total)
    written, started = 0, time.time()
    with torch.no_grad():
        for number, (norm, raw) in enumerate(loader):
            embedder.add(norm, raw, written)
            written += len(norm)
            if number % 25 == 0:
                print(f"{number + 1}/{len(chunks)} chunks, {written}/{total} tiles, "
                      f"{time.time() - started:.0f}s", flush=True)
    embedder.flush()
    return embedder.outputs, embedder.seconds


def tile_table(args, chunks):
    """One row per embedded tile, with the in_reference and in_tumor markers if asked for."""
    meta = pd.DataFrame(
        [(patient, row["patch_id"], row["slide_id"], row["x_target"], row["y_target"])
         for patient, rows in chunks for _, row in rows.iterrows()],
        columns=["patient_id", "patch_id", "slide_id", "x", "y"])
    if args.reference_meta:
        earlier = set(pd.read_csv(args.reference_meta)["patch_id"])
        meta["in_reference"] = meta["patch_id"].isin(earlier)
    if args.tumor_list:
        opener = gzip.open if args.tumor_list.endswith(".gz") else open
        with opener(args.tumor_list, "rt", encoding="utf-8") as handle:
            listed = {line.strip() for line in handle if line.strip()}
        meta["in_tumor"] = meta["patch_id"].isin(listed)
    return meta


def run_record(args, patients, outputs, seconds):
    """What ran: arguments, sizes, timings, library versions and the Hub weights' commits."""
    record = {"args": vars(args), "patients": len(patients),
              "dims": {key: int(array.shape[1]) for key, array in outputs.items()},
              "encoder_seconds": {n: round(s, 1) for n, s in seconds.items()},
              "torch": torch.__version__, "hub_revisions": hub_revisions(args.encoders.split(","))}
    for lib in ("timm", "transformers"):
        try:
            record[lib] = __import__(lib).__version__
        except ImportError:
            pass
    return record


def main():
    """Embed every tile of every patient's pool with every chosen encoder and write the arrays."""
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    overrides = [f"package_dir={args.package}", f"max_eval_tiles_per_patient={args.tiles}",
                 f"num_workers={args.workers}"]
    settings = config.load_config(backbone="swin_v2_t", overrides=overrides)[0]
    started = time.time()
    chunks, patients, loader = make_loader(args, settings)
    outputs, seconds = embed_all(args, settings, chunks, loader)
    meta = tile_table(args, chunks)
    meta.to_csv(out / "tiles_meta.csv", index=False)
    record = run_record(args, patients, outputs, seconds)
    record.update(tiles=len(meta), seed=settings["seed"], seconds=round(time.time() - started, 1))
    (out / "embed_record.json").write_text(json.dumps(record, indent=1))
    print(f"done in {record['seconds']}s: {len(meta)} tiles, {sorted(outputs)}")


if __name__ == "__main__":
    main()
