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
pip install lighttar
```

This installs everything for text and image columns: numpy, pandas, Pillow (9.1 or later), scipy,
scikit-learn, torch (2.3 or later) and transformers (4.56 or later). The lowest versions allowed are
tested, on Python 3.10, along with the newest. torchvision is not needed. To use a particular CUDA or
CPU build of torch, install torch first as [pytorch.org](https://pytorch.org/get-started/locally/)
shows; if torchvision is installed too, it must come from the same place, since a torchvision that does
not match torch makes transformers fail to import. The first run downloads the encoders from Hugging
Face (the DINOv3 checkpoints are gated: accept their license on Hugging Face and log in first). A GPU is
used when one is available; the CPU works too.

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
| `attention` | A small attention head over the encoder's token states (at two thirds of its depth: layer 8 of 12) of all columns, one joint output | token states |
| `pls` | Supervised directions per column from two encoder layers, the last and the middle one (12 and 6 of 12), added one by one while they improve the out-of-fold fit on top of the other groups | layer states |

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
| `attention` | A small attention head over the image encoder's token states (at two thirds of its depth: the CLS token and the patch tokens, no register tokens) of all image columns, one joint output |
| `pls` | Supervised directions per image column from the CLS token of two encoder layers (the last and the middle one), added one by one while they improve the out-of-fold fit on top of the other image groups |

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
| `columns` | `"auto"` | The text and image columns; `"auto"` (or `None`) detects them |
| `lexical`, `neighbors`, `numeracy`, `attention`, `pls` | `True` | The group switches |
| `n_pca` | `30` | PCA components of each column's embedding (`0`: none) |
| `task` | `"auto"` | `"classification"` or `"regression"`; `"auto"` treats float targets as regression |
| `attention_layer` | `2/3` | The encoder layer the attention reads, text and image: a float in (0, 1] is a depth relative to the encoder (`floor(depth * layers + 0.5)`: 2/3 is layer 8 of 12, 16 of 24), an int the layer's number |
| `neighbors_k` | `"cbrt"` | Neighbours per row: the cube root of the number of training rows, or a fixed number |
| `model_name` | `"intfloat/e5-small-v2"` | The frozen text encoder |
| `device` | `None` | The torch device; `None` uses a GPU when available |
| `random_state` | `42` | Seed of the folds, the PCA and the attention |
| `parallel` | `True` | Run independent groups at the same time; `False` runs them one after another (same features) |
| `image_model_name` | `"facebook/dinov3-vits16-pretrain-lvd1689m"` | The frozen image encoder |
| `image_folder` | `None` | The folder image paths are joined to |
| `encoder` | `None` | A `PrecomputedEncoder`: precomputed encoder states, looked up by the cell (see below) |

After fitting, `diagnostics()` reports the lexical ridge's penalty, the attention's out-of-fold score,
and the number of `pls` directions kept per column; those of the image columns under `"image"`.

## Precomputed encoder states

Encoder states computed elsewhere can stand in for the encoders. The PCA and `neighbors` read the last
layer, `pls` the last and the middle layer; with both layers of every column and `attention=False`, the
encoders are not loaded at all (the attention reads every token of a layer, so it always runs the
encoder). For a text column a layer is the masked mean pool of the encoder's tokens, the last layer
L2-normalised, for the input `"passage: {column}: {value}"`; for an image column it is the CLS token,
before the final layer norm. Pass them in one of two ways:

- **By row**: `fit_transform(X, y, layer_states={"review": H_train})` and
  `transform(X_new, layer_states={"review": H_new})`, with `H` of shape `(rows, 2, width)`: the last and
  the middle layer. `(rows, width)`, or `embeddings={"review": E}`, gives the last layer alone.
- **By cell**: `LightTAR(encoder=PrecomputedEncoder(vectors))`, with `vectors` a dict from a cell's value
  as a string (a missing value is `"Unknown Value"`) to a vector of shape `(2, width)` or `(width,)`; one
  dict for all columns, or one per column (`{"review": {...}, "title": {...}}`). `transform` looks the new
  rows up the same way, so this works inside a pipeline's `predict`. A cell with no vector raises a
  `KeyError`, or, with `PrecomputedEncoder(vectors, fallback=True)`, is encoded by the encoder.

```python
from lighttar import LightTAR, PrecomputedEncoder

model = make_pipeline(LightTAR(attention=False, encoder=PrecomputedEncoder(vectors)), HistGradientBoostingClassifier())
```

## The gate

`GatedLightTAR` fits a final model on LightTAR's features or on the frozen embeddings, whichever helps that model
more on the training rows:

```python
from lighttar import GatedLightTAR

model = GatedLightTAR(HistGradientBoostingClassifier())
model.fit(X_train, y_train)
predictions = model.predict(X_test)
model.gate_decision_  # "lighttar" or "frozen"
```

The gate splits the training rows into five inner folds. On each fold it fits LightTAR and the frozen arm (the same
LightTAR with every group off: the PCA of each column's frozen embedding) on the fold's training part, fits
`gate_predictor` on each arm's features and scores it on the fold's validation part: 1 - AUC for two classes, the log
loss for more, the RMSE for regression (`gate_scoring` takes a scikit-learn scorer instead). LightTAR is chosen when it
scores better on a strict majority of the folds. The final model is then fitted on the chosen arm's features of all
training rows, and `predict` applies the chosen arm to new rows.

`gate_predictor` is the model the gate scores with. By default it is the final model itself, so the gate asks whether
LightTAR helps the model you use. Another model can stand in, e.g. a small LightGBM:
`GatedLightTAR(TabPFNClassifier(), gate_predictor=LGBMClassifier(n_estimators=100, num_leaves=7))`. LightTAR's
settings go in `lighttar=LightTAR(...)`.

The gate runs in parallel. One encoder pass over the training rows serves every fit. The LightTAR fits of all
training rows and of the first three folds run together (their attention heads train in one run, their other parts
beside it), with the frozen arm beside them, and the predictor's fits start as soon as their fold's features are ready.
The last two folds run only when the first three do not settle the majority (on our benchmarks, about one case in
five). So both arms' final features are ready when the gate decides. `n_jobs` sets how many predictor fits run at once
(two by default: a model that fills the GPU runs no faster several at once); `parallel=False` runs everything one fit
after the other, which needs the least memory. Both give the same decision. In the common case the gate fits LightTAR
four times (all rows and three folds) and the predictor six times, beside the final model; on our benchmarks it took
two to four times as long as LightTAR with the final model alone (up to six on a few tables).

| Parameter | Default | Meaning |
|---|---|---|
| `estimator` | | The final model |
| `gate_predictor` | `None` | The model the gate scores the two arms with; `None`: the final model |
| `lighttar` | `None` | LightTAR's settings; `None`: `LightTAR()` |
| `gate_cv` | `5` | Inner folds |
| `gate_scoring` | `None` | `None`: 1 - AUC, log loss or RMSE; or a scikit-learn scorer |
| `parallel` | `True` | Run the gate's fits at the same time, or (`False`) one after the other |
| `n_jobs` | `None` | The predictor fits that run at once: `None` two, `-1` all |
| `random_state` | `0` | Seed of the inner folds |

After fitting: `gate_decision_`, `gate_scores_` (per fold, the error of the frozen arm and of LightTAR; NaN for a fold
not needed), `gate_wins_`, `gate_seconds_` (the gate's steps), `transformer_` (the chosen arm, fitted on all training
rows) and `estimator_`. Precomputed encoder states go to `fit`, `predict` and `transform` as `embeddings=` or
`layer_states=`, as for LightTAR.

## Upgrading

From 0.1.0: version 0.2 replaces the method of 0.1.0 (the PCA of the last layer plus a closed-form
supervised projection of the last and middle layers, with an optional gate) by the groups above; the
projection lives on in `pls`, and the features differ: refit models trained on them. Precomputed states
are passed as before, with `layer_states` or `encoder=PrecomputedEncoder(vectors)` (the last and the
middle layer, as 0.1.0 computed them); the text encoder is now `model_name`. `GatedLightTAR` now wraps the
final model and scores the arms with it (see The gate); `LightTARProjection`, `LayerEncoder` and `ImageLayerEncoder`
are gone; the `text`, `image` and `all` extras are still accepted and add nothing.

From 0.2.0: `pip install lighttar` now covers image columns (no `[image]`, no torchvision), and the
layers the attention and `pls` read are depths relative to the encoder, so an encoder that does not have
12 layers gets the matching ones (e5-large: 16 for the attention, 24 and 12 for `pls`; 0.2.0 read layers
8 and 6 of any encoder). With 12-layer encoders, both defaults among them, the features are unchanged, except on
the rare columns where the number of `pls` directions depended on the rounding of tied or saturated scores.
`GatedLightTAR` (see The gate) is new.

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
pip install -e ".[dev]"
pytest                                  # fast tests, no encoder download
LIGHTTAR_TEST_ENCODER=1 pytest          # also the tests that run the encoders
```

## License

MIT, see `LICENSE`.
