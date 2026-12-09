"""Image columns: detection, the groups an image column gets, names, independence from the text columns, errors.
These tests pass precomputed image embeddings with the neighbour group only, so they run without the image encoder;
the attention and pls groups on images run the encoder (test_image_encoder below, LIGHTTAR_TEST_ENCODER=1)."""

import numpy as np
import pandas as pd
import pytest

from conftest import needs_encoder, table, unit_rows
from lighttar import LightTAR, detect_image_columns, detect_text_columns

NO_ENCODER = dict(attention=False, pls=False, device="cpu")


@pytest.fixture(scope="module")
def frame():
    X, good = table(160)
    X["photo"] = [f"images/{i % 150}.jpg" for i in range(160)]  # some images repeat
    rng = np.random.default_rng(5)
    cls = rng.standard_normal((150, 32)).astype(np.float32) * 3 + 1  # raw CLS tokens: not normalised
    cls[:, 0] += 2 * (np.array([good[i] for i in range(150)]) > 0)
    emb = {
        "review": unit_rows(160, seed=0),
        "title": unit_rows(160, seed=100),
        "photo": cls[[i % 150 for i in range(160)]],
    }
    return X, (good > 0).astype(int), emb


def test_detection(frame):
    X, _, _ = frame
    assert detect_image_columns(X) == ["photo"]
    assert "photo" in detect_text_columns(X)  # paths look like text; LightTAR takes image columns out first
    Y = pd.DataFrame({"u": ["https://x.org/a.PNG?w=720", None, ""], "v": ["a", "b", "c"], "w": [None, None, None]})
    assert detect_image_columns(Y) == ["u"]


def test_image_column_gets_the_encoder_groups(frame):
    X, y, emb = frame
    lt = LightTAR(**NO_ENCODER)
    Z = lt.fit_transform(X, y, embeddings=emb)
    assert lt.text_columns_ == ["review", "title"] and lt.image_columns_ == ["photo"]
    assert lt.columns_ == ["review", "title", "photo"]
    img = [c for c in Z.columns if c.startswith("photo__")]
    assert img == [f"photo__pca_{i}" for i in range(30)] + ["photo__neighbors_all_0", "photo__neighbors_0"]
    assert not any("photo__lexical" in c or "photo__numeracy" in c for c in Z.columns)
    assert list(Z.columns[:2]) == ["color", "stars"] and Z.columns.get_loc("review__pca_0") < Z.columns.get_loc(img[0])
    Z_new = lt.transform(X.iloc[:20], embeddings={c: e[:20] for c, e in emb.items()})
    assert list(Z_new.columns) == list(Z.columns)


def test_text_features_do_not_depend_on_image_columns(frame):
    X, y, emb = frame
    with_img = LightTAR(**NO_ENCODER).fit_transform(X, y, embeddings=emb)
    text_only = LightTAR(columns=["review", "title"], **NO_ENCODER).fit_transform(X, y, embeddings=emb)
    text = [c for c in text_only.columns if c.startswith(("review__", "title__"))]
    assert text == [c for c in with_img.columns if c.startswith(("review__", "title__"))]
    for c in text:
        assert np.array_equal(with_img[c].to_numpy(), text_only[c].to_numpy()), c
    img_only = LightTAR(columns=["photo"], **NO_ENCODER).fit_transform(X, y, embeddings=emb)
    for c in [c for c in img_only.columns if c.startswith("photo__")]:
        assert np.array_equal(with_img[c].to_numpy(), img_only[c].to_numpy()), c


def test_image_pca_and_cosine_neighbours(frame):
    """The image PCA is fitted on the raw embedding (standardised); the neighbours read the normalised one."""
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X, y, emb = frame
    Z = LightTAR(columns=["photo"], **NO_ENCODER).fit_transform(X, y, embeddings=emb)
    want = make_pipeline(StandardScaler(), PCA(n_components=30, random_state=42)).fit_transform(emb["photo"])
    np.testing.assert_allclose(Z[[f"photo__pca_{i}" for i in range(30)]].to_numpy(), want, atol=1e-5)
    scaled = LightTAR(columns=["photo"], **NO_ENCODER).fit_transform(X, y, embeddings={"photo": 7 * emb["photo"]})
    np.testing.assert_allclose(scaled["photo__neighbors_0"], Z["photo__neighbors_0"], atol=1e-5)


def test_multiclass_and_regression(frame):
    X, _, emb = frame
    rng = np.random.default_rng(1)
    Zm = LightTAR(columns=["photo"], **NO_ENCODER).fit_transform(X, rng.integers(0, 3, 160), embeddings=emb)
    assert "photo__neighbors_0" not in Zm.columns and "photo__neighbors_all_1" in Zm.columns
    Zr = LightTAR(columns=["photo"], **NO_ENCODER).fit_transform(X, rng.random(160), embeddings=emb)
    assert "photo__neighbors_0" in Zr.columns


def test_all_off_and_diagnostics(frame):
    X, y, emb = frame
    off = dict(lexical=False, neighbors=False, numeracy=False, attention=False, pls=False)
    Z = LightTAR(columns=["photo"], **off).fit_transform(X, y, embeddings=emb)
    assert list(Z.columns) == ["review", "title", "color", "stars"] + [f"photo__pca_{i}" for i in range(30)]
    lt = LightTAR(**NO_ENCODER)
    lt.fit_transform(X, y, embeddings=emb)
    d = lt.diagnostics()
    assert "lexical_alpha" in d and d["image"]["parallel"] is True and "lexical_alpha" not in d["image"]


def test_missing_image_raises(frame):
    X, y, emb = frame
    X = X.copy()
    X.loc[3, "photo"] = None
    with pytest.raises(ValueError, match="missing"):
        LightTAR(columns=["photo"], **NO_ENCODER).fit_transform(X, y)


def test_load_image_grayscale_and_input_kept(tmp_path):
    """A grayscale image is shrunk before its copy to RGB: the same pixels as converting first (JPEG and PNG files,
    and a PIL image, which is not changed)."""
    pytest.importorskip("PIL")
    from PIL import Image

    from lighttar._image import MAX_IMAGE_SIZE, load_image

    rng = np.random.default_rng(0)
    gray = Image.fromarray(rng.integers(0, 256, (3000, 2200), dtype=np.uint8), mode="L")
    for ext in ("jpg", "png"):
        gray.save(tmp_path / f"g.{ext}")
        with Image.open(tmp_path / f"g.{ext}") as f:
            ref = f.convert("RGB")
        ref.thumbnail((MAX_IMAGE_SIZE, MAX_IMAGE_SIZE), Image.Resampling.LANCZOS)
        got = load_image(str(tmp_path / f"g.{ext}"))
        assert got.mode == "RGB" and got.size == ref.size and max(got.size) == MAX_IMAGE_SIZE
        assert np.array_equal(np.asarray(got), np.asarray(ref))
    before = np.asarray(gray).copy()
    assert np.array_equal(np.asarray(load_image(gray)), np.asarray(load_image(str(tmp_path / "g.png"))))
    assert gray.size == (2200, 3000) and np.array_equal(np.asarray(gray), before)


@needs_encoder
def test_image_encoder(tmp_path):
    """The default groups on an image column with the image encoder on the CPU: the label is the image's color."""
    from PIL import Image

    rng = np.random.default_rng(0)
    n = 90
    y = rng.integers(0, 2, n)
    paths = []
    for i in range(n):
        a = rng.integers(0, 60, (40, 40, 3)).astype(np.uint8)
        a[..., 0] += np.uint8(150 * y[i])
        Image.fromarray(a).save(tmp_path / f"{i}.png")
        paths.append(f"{i}.png")
    X = pd.DataFrame({"photo": paths, "x": rng.random(n)})
    lt = LightTAR(image_folder=str(tmp_path), device="cpu")
    Z = lt.fit_transform(X.iloc[:70], y[:70])
    Z_new = lt.transform(X.iloc[70:])
    assert lt.image_columns_ == ["photo"] and lt.text_columns_ == []
    assert "photo__attention_0" in Z.columns and "photo__neighbors_0" in Z.columns
    assert list(Z_new.columns) == list(Z.columns) and not Z_new.isna().any().any()
    assert lt.diagnostics()["image"]["attention_oof_metric"] > 0.9


def _images(rng):
    """RGB images of several sizes and aspect ratios, one already at the processor's size."""
    from PIL import Image

    sizes = [(224, 224), (40, 60), (512, 384), (300, 301), (1, 7)]
    return [Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)) for w, h in sizes]


def test_dinov3_pixels():
    from lighttar._image import DINOV3_PROCESSORS, DINOv3Pixels

    config = {"image_processor_type": DINOV3_PROCESSORS[1], "resample": 2, "size": {"height": 224, "width": 224}}
    assert DINOv3Pixels.handles(config)
    assert not DINOv3Pixels.handles({**config, "resample": 3})
    assert not DINOv3Pixels.handles({**config, "do_center_crop": True, "crop_size": {"height": 200, "width": 200}})
    assert not DINOv3Pixels.handles({**config, "size": {"shortest_edge": 256}})
    assert not DINOv3Pixels.handles({**config, "image_processor_type": "ViTImageProcessor"})
    images = _images(np.random.default_rng(0))
    pv = DINOv3Pixels(config)(images)
    assert pv.shape == (5, 3, 224, 224) and pv.dtype.is_floating_point
    want = (np.asarray(images[0], np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    np.testing.assert_allclose(pv[0].permute(1, 2, 0).numpy(), want, atol=1e-5)  # no resize at the processor's size
    for k, img in enumerate(images):  # each image alone: the same pixels as in a batch
        assert np.array_equal(DINOv3Pixels(config)([img]).numpy()[0], pv[k].numpy())


@needs_encoder
def test_dinov3_pixels_are_the_processors():
    """The DINOv3 checkpoint's own processor (it needs torchvision) and DINOv3Pixels give the same pixel values."""
    pytest.importorskip("torchvision")
    from transformers import AutoImageProcessor

    from lighttar._image import IMAGE_MODEL_NAME, DINOv3Pixels, image_processor

    ours = image_processor(IMAGE_MODEL_NAME)
    assert isinstance(ours, DINOv3Pixels)
    theirs = AutoImageProcessor.from_pretrained(IMAGE_MODEL_NAME)
    images = _images(np.random.default_rng(1))
    for img in images:
        assert np.array_equal(ours([img]).numpy(), theirs(images=[img], return_tensors="pt")["pixel_values"].numpy())
