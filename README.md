# LightTAR

LightTAR turns the text and image columns of a pandas DataFrame into numeric features for any tabular
model (gradient boosting, tabular foundation models, linear models). It reads a frozen text encoder
(`intfloat/e5-small-v2` by default) and a frozen image encoder (`facebook/dinov3-vits16-pretrain-lvd1689m`
by default) and fits a few small models on the training labels. The encoders themselves are never trained.

Each text column is replaced by the PCA of its frozen sentence embedding plus the features of five
groups, which you can switch on or off. Each image column is replaced by the PCA of its frozen image
embedding plus the features of the three groups that read an encoder (`neighbors`, `attention`, `pls`).
Other columns pass through unchanged.

## Install

Requires Python 3.10 or later.

```bash
pip install lighttar             # text columns
pip install "lighttar[image]"    # text and image columns
```

This installs numpy, pandas, scipy, scikit-learn, torch (2.1 or later) and transformers (4.36 or later);
`[image]` adds Pillow and torchvision and needs torch 2.3 and transformers 4.56 or later (for DINOv3).
The lowest versions allowed are tested, on Python 3.10, along with the newest. To use a particular CUDA
or CPU build of torch, install torch first as [pytorch.org](https://pytorch.org/get-started/locally/)
shows, and take torchvision from the same place: a torchvision that does not match torch makes
transformers fail to import. The first run downloads the encoders from Hugging Face (the DINOv3
checkpoints are gated: accept their license on Hugging Face and log in first). A GPU is used when one is
available; the CPU works too.

## Use

```python
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline

from lighttar import LightTAR

model = make_pipeline(LightTAR(), HistGradientBoostingClassifier())
model.fit(X_train, y_train)  # X_train: a pandas DataFrame
predictions = model.predict(X_test)
```

`LightTAR()` finds the text and image columns itself (`lighttar.detect_image_columns`, then
`lighttar.detect_text_columns` among the other columns). To choose them, pass
`columns=["review", "title", "photo"]`; a listed column whose values are all image paths is an image
column, any other listed column is a text column. Image paths are read as they are, or joined to
`image_folder` when it is given. Each group has a switch, and all are on by default:

```python
LightTAR(columns=["review"], attention=False, pls=False)  # lexical, neighbors, numeracy
LightTAR(columns=["review"], lexical=False, numeracy=False)  # neighbors, attention, pls
LightTAR(lexical=False, neighbors=False, numeracy=False, attention=False, pls=False)  # PCA only
```

With every group off, the output is just the PCA of each column's frozen embedding.

## The groups

What each group adds for the text columns (for the image columns, see the next section):

| Switch | What it adds | Reads |
|---|---|---|
| `lexical` | A ridge regression on TF-IDF words and character n-grams of all text columns of a row (one joint block) | text |
| `neighbors` | The labels of the nearest training rows by embedding, per column and for all columns together (only together for more than two classes) | embedding |
| `numeracy` | 20 label-free number and form features per column: numbers, years, money, percent, length, punctuation, and more | text |
| `attention` | A small attention head over the encoder's token states (layer 8) of all columns, one joint output | token states |
| `pls` | Supervised directions per column from two encoder layers (12 and 6), added one by one while they improve the out-of-fold fit on top of the other groups | layer states |

For classification the label features are class scores (one score for two classes; one per class
after the first for up to 10 classes; the 10 most frequent classes plus the top score and the entropy
for more). For regression they are one predicted value. `pls` may keep zero directions for a column.

Output columns are named `<column>__pca_<i>`, `<column>__lexical_<i>`, `<column>__neighbors_<i>`,
`<column>__neighbors_all_<i>`, `<column>__numeracy_<name>`, `<column>__attention_<i>` and
`<column>__pls_<i>`. `get_feature_names_out()` returns them. The joint blocks (`lexical`, `neighbors_all`,
`attention`) sit under the first text column in sorted order, and the image columns' joint blocks under the
first image column. The text columns' features come first, then the image columns'. Missing values in these
features are filled with the training medians.

## Image columns

An image column gets the groups that read an encoder; `lexical` and `numeracy` read text and skip it.
The same switches apply to text and image columns.

| Switch | What an image column gets |
|---|---|
| `neighbors` | The labels of the nearest training rows by cosine similarity of the frozen image embeddings, per image column and for all image columns together (only together for more than two classes) |
| `attention` | A small attention head over the image encoder's token states (layer 8: the CLS token and the patch tokens, no register tokens) of all image columns, one joint output |
| `pls` | Supervised directions per image column from the CLS token of two encoder layers (the last and layer 6), added one by one while they improve the out-of-fold fit on top of the other image groups |

The frozen image embedding is the CLS token of the encoder's last layer, before its final layer norm;
its PCA is fitted after standardising each dimension. Images are loaded as RGB, shrunk to at most 512
pixels on the longest side, and passed through the checkpoint's image processor. Each distinct image is
encoded once per call, in one pass that gives every state the groups read. A missing image value raises
an error: fill or drop those rows.

Text and image columns are fitted separately: the image groups are judged on top of the image columns'
own features, and the text groups on top of the text columns' own features, so the features of one kind
do not change when columns of the other kind are added or removed.

## Train and predict

The groups learn from the labels, so the training rows must not see features from a model that was
fitted on their own label. LightTAR handles this the same way scikit-learn's `TargetEncoder` does:

- `fit_transform(X_train, y_train)` gives the training rows **out-of-fold** features: the training rows
  are split into 5 folds, and each row gets its features from the models fitted on the other folds.
- `transform(X_new)` gives new rows the features of the models fitted on all training rows (for the
  attention, the average of its five fold models).

A scikit-learn pipeline calls them this way. Do not call `fit` and then `transform` on the training
rows: those features would not be out-of-fold, and a model trained on them would overfit.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `columns` | `None` | The text and image columns; `None` detects them |
| `lexical`, `neighbors`, `numeracy`, `attention`, `pls` | `True` | The group switches |
| `n_pca` | `30` | PCA components of each column's embedding (`0`: none) |
| `task` | `"auto"` | `"classification"` or `"regression"`; `"auto"` treats float targets as regression |
| `attention_layer` | `8` | The encoder layer the attention reads, text and image (at least 6 when `pls` is on) |
| `neighbors_k` | `"cbrt"` | Neighbours per row: the cube root of the number of training rows, or a fixed number |
| `model_name` | `"intfloat/e5-small-v2"` | The frozen text encoder |
| `device` | `None` | The torch device; `None` uses a GPU when available |
| `random_state` | `42` | Seed of the folds, the PCA and the attention |
| `parallel` | `True` | Run independent groups at the same time; `False` runs them one after another (same features) |
| `image_model_name` | `"facebook/dinov3-vits16-pretrain-lvd1689m"` | The frozen image encoder |
| `image_folder` | `None` | The folder image paths are joined to |

Precomputed sentence embeddings (L2-normalised, one row per DataFrame row) can be passed as
`fit_transform(X, y, embeddings={"review": E_train})` and `transform(X, embeddings={"review": E_new})`.
For an image column the precomputed embedding is the CLS token of the image encoder's last layer, before
its final layer norm (the `attention` and `pls` groups still run the image encoder for their layers).
After fitting, `diagnostics()` reports the lexical ridge's penalty, the attention's out-of-fold score,
and the number of `pls` directions kept per column; those of the image columns under `"image"`.

## Upgrading from 0.1.0

Version 0.2.0 replaces the method of 0.1.0 (the PCA of the last layer plus a closed-form supervised
projection of the last and middle layers, with an optional gate) by the groups above; the projection lives
on in `pls`. `GatedLightTAR` and the `text`, `gate` and `all` extras are gone, and torch and transformers
are now always installed. The features differ from those of 0.1.0: refit models trained on them.

## Authors

Eilam Shapira and Dima Bshara, who contributed equally.

## Paper

[LightTAR: Light and Fast Target-Aware Representations for Multimodal Tabular Learning](https://arxiv.org/abs/2611.17600)
(arXiv:2611.17600). An updated version of the paper, describing this version of the package, will be
posted soon. To cite it:

```bibtex
@article{shapira2026lighttar,
  title   = {LightTAR: Light and Fast Target-Aware Representations for Multimodal Tabular Learning},
  author  = {Shapira, Eilam and Arazi, Alan and Grunblat, Shoham and Reichart, Roi},
  journal = {arXiv preprint arXiv:2611.17600},
  year    = {2026},
}
```

## Tests

From a clone of the repository:

```bash
pip install -e ".[image,dev]"
pytest                                  # fast tests, no encoder download
LIGHTTAR_TEST_ENCODER=1 pytest          # also the tests that run the encoders
```

## License

MIT, see `LICENSE`.
