# spanish-punctuation-restoration

[![CI](https://github.com/bravoivanagustin/spanish-punctuation-restoration/actions/workflows/ci.yml/badge.svg)](https://github.com/bravoivanagustin/spanish-punctuation-restoration/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Restores punctuation and capitalization in lowercase, unpunctuated Spanish text. For every word the models predict
three things: whether it opens a question (`¿`), which mark follows it (none, `,`, `.` or `?`) and its casing
(lowercase, capitalized, mixed like `iPhone`, or all caps). The input is the WordPiece tokenization of
[multilingual BERT](https://huggingface.co/google-bert/bert-base-multilingual-cased), and every model uses mBERT's
**static** input embeddings (the 119,547 × 768 lookup table, frozen), not its contextual layers: all the context has
to come from the model on top. The project compares Random Forests that see one word at a time with unidirectional
and bidirectional LSTMs that read the whole window.

## Features

- **Data pipeline** from seven raw corpora to labeled token sequences: per-corpus cleaning filters (subtitle
  credits, OCR errors, HTML entities, boilerplate), near-duplicate removal for OpenSubtitles, group-wise
  train/val/test split, 20–60 word windows with sentence-aligned and mid-sentence borders, and a question-first
  sampling of the 25M-word training set.
- **Labeling rules** for the cases that are not obvious: `...`, `!`, `;`, abbreviations (`EE.UU.`), numbers
  (`40.000`), marks glued between words, and how word labels map to WordPiece tokens.
- **Random Forests** on the mean static embedding of the word or on 11 hand-made word-shape features, with a shared
  hyperparameter search.
- **Multitask LSTM / BiLSTM** (`src/puntuacion/rnn.py`): frozen embeddings, packed sequences, class weights, an
  optional output shift `k` that lets the unidirectional model read `k` tokens ahead, and per-word decoding.
- **Experiment log**: every training batch in `experimentos/`, with per-run results in `resultados/` and the analysis
  of each series in `docs/`.

## Results

Macro F1 per task on the validation subset shared by all models (203,306 words, natural class distribution).
Everything below was selected on validation; only the final model was run on test.

| Model | `¿` | final mark | casing | mean |
|---|---|---|---|---|
| Majority class | 0.497 | 0.229 | 0.228 | 0.318 |
| RF, word-shape features | 0.633 | 0.305 | 0.396 | 0.445 |
| RF, mean mBERT embedding | 0.643 | 0.359 | 0.629 | 0.544 |
| LSTM 3 × 512 | 0.742 | 0.557 | 0.801 | 0.700 |
| LSTM 3 × 512, shift k = 3 | 0.828 | 0.734 | 0.829 | 0.797 |
| **BiLSTM 3 × 512** | **0.849** | **0.762** | **0.840** | **0.817** |

On the full test split (10.6M words) the BiLSTM gets 0.852 / 0.763 / 0.862, mean **0.826**.

- **Context is what matters.** Seeing only the current word caps the Random Forests at 0.54. Reading three tokens
  ahead adds almost 0.10 to the unidirectional LSTM, mostly on `.`, `,` and `¿`, and the BiLSTM gains a little more.
- **The final mark is the hardest task** for every model, and `,` and `?` are its hardest classes: both depend on
  what comes after the word.
- More detail, including per-corpus results, ablations and the runs that did not work, is in
  [`docs/`](docs/): `resultados_biRNN.md`, `resultados_RNN_uni.md`, `resultados_rf_*.md` and `experimentos_rnn.md`.

## Installation

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/bravoivanagustin/spanish-punctuation-restoration.git && cd spanish-punctuation-restoration
uv sync
```

`uv sync` installs the package, the `dev` group (pytest, ruff) and the `analysis` group (Jupyter, for the
notebooks). PyTorch comes from PyPI; on a machine with a GPU, install the build that matches your CUDA version. The
LSTMs were trained on a single GPU (about 45 min for the final BiLSTM); the Random Forests run on CPU.

## Data

The corpora are not redistributed here. Download them into `data/`:

- **Spanish corpora** (OpenSubtitles2018, Europarl, GlobalVoices, NewsCommentary11, TED and Spanish Wikipedia):
  `raw.tar.bz2` from José Cañete, [*Compilation of Large Spanish Unannotated
  Corpora*](https://doi.org/10.5281/zenodo.3247731) (Zenodo, 2019). The individual corpora keep the licenses of their
  original sources (mostly [OPUS](https://opus.nlpl.eu/) and Wikipedia).
- **La Nación news articles, 2016–2019**: `ln_arg_subset.rds` from Agustín Nieto, [*Subset de la colección de notas
  de La Nación*](https://doi.org/10.5281/zenodo.6800765) (Zenodo, 2022), CC BY 4.0.

## Usage

Every step reads the output of the previous one, under `data/processed/`. Scripts that build the dataset accept
`--escala` to run on a small fraction first.

```bash
# 1. raw corpora -> data/raw/*.txt (~3.5 min, ~11.5 GB)
uv run python scripts/extraer_subcorpus.py data/raw.tar.bz2 --ln-rds data/ln_arg_subset.rds

# 2. cleaning -> data/processed/limpio/{corpus}.jsonl (one document per line, split into sentences)
uv run python scripts/limpiar.py

# 3. windows of 20-60 words, split and train sampling -> data/processed/instancias/{train,val,test}.parquet
uv run python scripts/armar_instancias.py

# 4. mBERT tokens and labels -> data/processed/tokens/{split}.parquet
uv run python scripts/tokenizar.py

# 5. the static mBERT embedding table -> data/processed/mbert_word_embeddings.npy
uv run python scripts/extraer_embeddings.py
```

Train the final BiLSTM (checkpoints in `data/modelos/<name>/`, metrics in `resultados/rnn/<name>/`):

```bash
uv run python scripts/rnn.py --nombre birnn_final --bidireccional --capas 3 --h 512 --dropout 0.4 \
    --pesos-ini 1 1.5 --pesos-fin 1 1.5 1 1.5 --epocas 15 --paciencia 0
```

The unidirectional model with shift is the same command without `--bidireccional` and with `--k 3`. The Random
Forests need a word-level table first:

```bash
uv run python scripts/armar_rf.py                  # 500k balanced training words, 2% of val/test
uv run python scripts/correr_rf.py                 # every RF run, including the hyperparameter search (~1.5 h)
```

To label a token-level CSV (`instancia_id,token_id,token`) with a trained model:

```bash
uv run python scripts/predecir_csv.py input.csv output.csv --modelo data/modelos/birnn_final/mejor.pt
```

## Project layout

```
src/puntuacion/      library: cleaning filters, labeling, metrics, RF features, LSTM model and data loading
scripts/             pipeline and training entry points; scripts/figuras/ draws the figures in assets/
experimentos/        one shell script per batch of LSTM runs, plus helpers to chain and summarize them
resultados/          per-run metrics, confusion matrices and logs; modelos.csv collects every result
docs/                data plan, model plans, training notes and the analysis of each experiment series
notebooks/           exploratory analysis (see below)
tests/               pytest suite
```

| Notebook | Content |
|---|---|
| `analisis_distribucion_clases.ipynb` | class distribution per corpus, used to choose the corpus mix |
| `analisis_datos_limpios.ipynb` | checks on the cleaned data and the label mapping |
| `filtros_opensubtitles.ipynb`, `filtros_ted.ipynb` | what each cleaning filter removes |
| `visualizar_instancias.ipynb` | windows, tokens and labels side by side |

## Tests

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

The tests cover the labeling rules, the token-level CSV round trip, the word features, the metrics and the LSTM
(output shapes, padding invariance, shift alignment). CI runs both on every push.

## References

- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of deep bidirectional transformers
  for language understanding. *NAACL-HLT*.
- Cañete, J. (2019). *Compilation of Large Spanish Unannotated Corpora* (v2) [Data set]. Zenodo.
  https://doi.org/10.5281/zenodo.3247731
- Nieto, A. (2022). *Subset de la colección de notas de La Nación* (0.0.1) [Data set]. Zenodo.
  https://doi.org/10.5281/zenodo.6800765
- Tiedemann, J. (2012). Parallel data, tools and interfaces in OPUS. *LREC*.

## License

[MIT](LICENSE). The data keeps the licenses listed above.
