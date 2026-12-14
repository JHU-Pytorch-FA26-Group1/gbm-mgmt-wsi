"""Regression tests for embedding tiles with a frozen encoder (training/embed.py), using a small
stand-in ViT shaped like H0-mini (a CLS token and four registers before the patch tokens)."""
import json

import numpy as np
import pytest
import timm
import torch
from timm.data import create_transform

from tests.test_training_data import make_package
from training import embed, run

PATIENTS = {"T1": ("TCGA", "0", 3), "T2": ("TCGA", "1", 2), "C1": ("CPTAC", "external", 2)}


def tiny_model():
    """(model, transform, facts) like load_model's, small enough for a CPU test."""
    torch.manual_seed(0)
    model = timm.create_model("vit_small_patch14_reg4_dinov2", pretrained=False, num_classes=0,
                              global_pool="", img_size=28, depth=1, embed_dim=24, num_heads=2,
                              mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
    transform = create_transform(input_size=(3, 28, 28), crop_pct=1.0, interpolation="bicubic")
    return model, transform, {"model": "tiny"}


@pytest.fixture(name="package")
def fixture_package(tmp_path):
    """(package folder, modeling table) for two TCGA patients and one CPTAC patient."""
    folder = tmp_path / "pkg"
    folder.mkdir()
    tiles = make_package(folder, PATIENTS)
    tiles.to_csv(folder / "modeling_patches.csv", index=False)
    monkey = pytest.MonkeyPatch()
    monkey.setattr(embed.loader, "load_modeling", lambda _: tiles)
    yield folder, tiles
    monkey.undo()


def test_features_are_the_cls_token_then_the_mean_of_the_patch_tokens():
    """Registers (prefix tokens after the CLS) are left out of the patch mean."""
    model, _, _ = tiny_model()
    images = torch.randn(3, 3, 28, 28)
    tokens = model(images)
    got = embed.features(model, images)
    assert tokens.shape[1] == 1 + 4 + 4 and got.shape == (3, 48)
    assert torch.allclose(got[:, :24], tokens[:, 0])
    assert torch.allclose(got[:, 24:], tokens[:, 5:].mean(dim=1))


def test_every_tile_is_embedded_in_table_order_and_recorded(package, tmp_path):
    """One row per tile, in tiles.csv order; the record carries both hashes and load checks them."""
    folder, tiles = package
    record = embed.run(folder, tmp_path / "out", device="cpu", batch_size=4,
                       model_loader=tiny_model)
    vectors, index = embed.load(tmp_path / "out")
    assert vectors.shape == (len(tiles), 48) and np.isfinite(vectors).all()
    assert list(index["patch_id"]) == list(tiles["patch_id"])
    assert record["tiles"] == len(tiles) and record["stain"] == "none"
    assert not (tmp_path / "out" / "progress.json").exists()
    model, transform, _ = tiny_model()
    from PIL import Image  # pylint: disable=import-outside-toplevel
    with embed.loader.TileReader(folder) as reader:
        first = transform(Image.fromarray(reader.read(tiles.iloc[0])))[None]
    with torch.inference_mode():
        expected = embed.features(model.eval(), first)[0].numpy()
    assert np.allclose(vectors[0], expected, atol=1e-2)
    with pytest.raises(RuntimeError, match="already complete"):
        embed.run(folder, tmp_path / "out", device="cpu", model_loader=tiny_model)


def test_a_stopped_run_resumes_after_its_last_saved_batch(package, tmp_path, monkeypatch):
    """Stop after the first saved batch, rerun: the result equals an uninterrupted run."""
    folder, tiles = package
    monkeypatch.setattr(embed, "SAVE_EVERY", 1)
    calls = {"n": 0}
    real = embed.features

    def stop_after_two(model, images):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return real(model, images)

    monkeypatch.setattr(embed, "features", stop_after_two)
    with pytest.raises(KeyboardInterrupt):
        embed.run(folder, tmp_path / "stopped", device="cpu", batch_size=2, model_loader=tiny_model)
    progress = json.loads((tmp_path / "stopped" / "progress.json").read_text())
    assert progress["done"] == 4
    monkeypatch.setattr(embed, "features", real)
    embed.run(folder, tmp_path / "stopped", device="cpu", batch_size=2, model_loader=tiny_model)
    embed.run(folder, tmp_path / "whole", device="cpu", batch_size=2, model_loader=tiny_model)
    resumed, _ = embed.load(tmp_path / "stopped")
    whole, _ = embed.load(tmp_path / "whole")
    assert len(resumed) == len(tiles) and np.allclose(resumed, whole, atol=1e-3)


def test_a_folder_from_another_run_is_refused(package, tmp_path, monkeypatch):
    """A resume must not mix embeddings made with other settings into the same array."""
    folder, _ = package
    monkeypatch.setattr(embed, "SAVE_EVERY", 1)
    real = embed.features

    def stop(model, images):
        raise KeyboardInterrupt

    monkeypatch.setattr(embed, "features", stop)
    with pytest.raises(KeyboardInterrupt):
        embed.run(folder, tmp_path / "out", device="cpu", batch_size=2, model_loader=tiny_model)
    monkeypatch.setattr(embed, "features", real)
    progress = tmp_path / "out" / "progress.json"
    progress.write_text(json.dumps({"settings": {"package": "other"}, "done": 0,
                                    "tiles_sha256": "x"}))
    with pytest.raises(RuntimeError, match="another run"):
        embed.run(folder, tmp_path / "out", device="cpu", model_loader=tiny_model)


def test_the_command_reports_a_failure_in_one_line(tmp_path, capsys):
    """A folder that is not a package exits 2 with a short message."""
    assert run.main(["embed", "--package", str(tmp_path), "--out", str(tmp_path / "o")]) == 2
    assert "cannot embed" in capsys.readouterr().err


# --- frozen Swin V2-T ---------------------------------------------------------------------------

def test_swin_input_matches_what_training_feeds_the_backbone():
    """Normalize, then resize 224 -> 256 bicubic without cropping, exactly as the Swin runs."""
    from training import data, models  # pylint: disable=import-outside-toplevel
    from PIL import Image  # pylint: disable=import-outside-toplevel
    rgb = np.random.default_rng(0).integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    ours = embed.SwinInput(256)(Image.fromarray(rgb))
    theirs = models.Resize(256)(data.to_tensor(rgb)[None])[0]
    assert ours.shape == (3, 256, 256) and torch.allclose(ours, theirs, atol=1e-6)


LOAD_SWIN = embed.load_swin  # pylint: disable=invalid-name


def random_swin():
    """load_swin without downloading weights."""
    return LOAD_SWIN(pretrained=False)


def test_swin_embeds_768_pooled_values_per_tile(package, tmp_path):
    """Every tile gets the backbone's pooled 768 values; the record names the encoder."""
    folder, tiles = package
    record = embed.run(folder, tmp_path / "out", device="cpu", batch_size=4,
                       model_loader=random_swin)
    assert record["width"] == 768 and record["features"] == "pooled final stage"
    assert record["data_config"]["input_size"] == [3, 256, 256]
    vectors, _ = embed.load(tmp_path / "out")
    assert vectors.shape == (len(tiles), 768) and np.isfinite(vectors).all()


def test_the_command_takes_the_swin_encoder(package, tmp_path, monkeypatch):
    """--model swin_v2_t picks load_swin."""
    folder, _ = package
    monkeypatch.setattr(embed, "load_swin", random_swin)
    code = run.main(["embed", "--package", str(folder), "--out", str(tmp_path / "o"),
                     "--model", "swin_v2_t", "--device", "cpu"])
    record = json.loads((tmp_path / "o" / "record.json").read_text())
    assert code == 0 and record["model"] == "swin_v2_t random"


# --- frozen ConvNeXt V2-T -----------------------------------------------------------------------

def test_convnext_input_is_the_normalized_tile_unchanged_in_size():
    """224 px tiles go in ImageNet-normalized, not resized or cropped, as training feeds them."""
    from training import data  # pylint: disable=import-outside-toplevel
    from PIL import Image  # pylint: disable=import-outside-toplevel
    rgb = np.random.default_rng(1).integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    _, transform, facts, _ = LOAD_CONVNEXT(pretrained=False)
    assert torch.equal(transform(Image.fromarray(rgb)), data.to_tensor(rgb))
    assert facts["data_config"]["input_size"] == [3, 224, 224]


LOAD_CONVNEXT = embed.load_convnext  # pylint: disable=invalid-name


def random_convnext():
    """load_convnext without downloading weights."""
    return LOAD_CONVNEXT(pretrained=False)


def test_the_command_takes_the_convnext_encoder(package, tmp_path, monkeypatch):
    """--model convnext_v2_t picks load_convnext; every tile gets 768 pooled values."""
    folder, tiles = package
    monkeypatch.setattr(embed, "load_convnext", random_convnext)
    code = run.main(["embed", "--package", str(folder), "--out", str(tmp_path / "o"),
                     "--model", "convnext_v2_t", "--device", "cpu", "--batch-size", "4"])
    record = json.loads((tmp_path / "o" / "record.json").read_text())
    assert code == 0 and record["model"] == "convnext_v2_t random" and record["width"] == 768
    vectors, _ = embed.load(tmp_path / "o")
    assert vectors.shape == (len(tiles), 768) and np.isfinite(vectors).all()
