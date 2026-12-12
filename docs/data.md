# Data Interface

The source distribution contains no dataset records, feature arrays, generated
texts or checkpoints. Obtain the datasets and models separately. Keep all runtime
artifacts outside the source checkout.

## Aligned Feature Catalog

Supply one NumPy archive `features.npz`, readable with `allow_pickle=False`:

| Key | Shape | Meaning |
|:--|:--|:--|
| `item_ids` | `[N]` | Unique Unicode strings in catalog order |
| `gen` | `[N, D]` | Frozen GEN semantic embeddings |
| `intent` | `[N, D]` | Frozen INT embeddings from the same encoder |
| `evidence` | `[N, 9]` | GEN, INT and differential grounding statistics |
| `evidence_valid` | `[N]` | Boolean flag indicating an available image |

All arrays share the same row order. No padding row is supplied; the model adds
it internally. External IDs need not be contiguous. The default spectral
configuration requires `D > protected_dim + null_dim`; BGE-M3 supplies 1,024
dimensions. No labels, outcomes or user histories enter this feature archive.

Evidence columns are ordered as GEN mean/coverage/entropy, INT
mean/coverage/entropy, and signed differential mean/top-K mean/maximum. Supplying
the same nine dimensions in a different order changes the grounding semantics.

## Item Metadata for Offline Preparation

`prepare_features.py` reads an independently supplied `items.jsonl`. Each item
has `item_id`, `title` and optional `description`, `genres`, `category`,
`image_path`. Image paths can be absolute or relative to the metadata file.
The metadata whitelist sends only content fields to the text generator.
Missing `image_path` sets the validity flag to false; an explicitly supplied
unreadable image is an input error. Every item must produce nonempty GEN and INT
views. The pipeline stops on invalid generations instead of substituting a view.

## Interaction Splits

Supply `train.csv`, `valid.csv` and `test.csv` in one directory:

| Column | Contract |
|:--|:--|
| `sample_id` | Unique across all three splits |
| `user_id` | User identifier; users unseen in training use an unknown embedding |
| `item_id` | Candidate identifier present in the feature catalog |
| `label` | Binary `0` or `1`; used only for training/evaluation objectives |
| `history` | CSV-quoted JSON list of preceding item IDs, oldest first |

Histories must precede the target event. Supply this temporal ordering during
benchmark preprocessing; the loader cannot reconstruct it from item IDs alone.
Histories are truncated to their latest `max_history` entries and left-padded.
Candidate and history IDs are checked against the same catalog mapping.

The pipeline consumes existing benchmark splits rather than making a new split.
For the paper protocols, ML-1M uses ratings 4–5 as positive and 1–2 as negative,
discarding rating 3; MicroLens uses the user-level 8:1:1 protocol after combining
the official training/validation inputs; Amazon-FM uses leave-one-out. Keep the
dataset-specific sampling, histories and structured feature settings consistent
across comparative methods. No benchmark split files are bundled here.

## Outputs

Training requires an empty output directory and writes `model.pt`,
`history.json` and `metrics.json`. The checkpoint contains model state, frozen
catalog buffers, item order, training-user mapping and configuration. Evaluation
checks catalog identity before loading that state. Validation AUC selects the
checkpoint; the test split is evaluated only after selection. AUC is reported as
a fraction in `[0,1]`; LogLoss uses natural logarithms.

Feature preparation also requires an empty output directory. Its generated
`views.jsonl` and `features.npz` are runtime artifacts and are not redistributed.
