<p align="center"><img src="docs/assets/cover.svg" width="100%" alt="TriSAGE — selective semantics, grounded evidence, preserved behavior"></p>

<div align="center">

### TriSAGE: A Tri-subspace Semantic Admission Framework<br>for Multimodal CTR Prediction

**Ziyun Chen · Yuhan Wang · Qing Xie · Mengzi Tang · Huping Yu · Honghao Li · Bolong Zheng**

<sub>Wuhan University of Technology · Anhui University · Huazhong University of Science and Technology<br>Corresponding authors: Yuhan Wang and Qing Xie</sub>

**ACM Multimedia 2026** &ensp; / &ensp; [Paper ↗](https://doi.org/10.1145/3767308.3835908) &ensp; / &ensp; [Method](#the-admission-principle) &ensp; / &ensp; [Quick Start](#quick-start) &ensp; / &ensp; [Data Interface](docs/data.md) &ensp; / &ensp; [Citation](#citation)

</div>

> **Which external semantics deserve to enter a behavior-driven CTR model?**
> TriSAGE constructs a semantic increment, tests it against visual grounding
> evidence, and admits it through a constrained residual pathway.

This repository provides the official implementation of **TriSAGE**, presented at
**ACM Multimedia 2026**. It includes dual-view semantic preparation, visual
grounding, semantic admission, and CTR training and evaluation with DIN and DeepFM.
Dataset samples, generated item texts, cached features, model weights, and
empirical result tables are not included.

## The Admission Principle

<p align="center"><img src="docs/assets/method.svg" width="100%" alt="Construct a dual-view residual, estimate patch grounding, apply multiplicative direction-wise admission, and land a residual update."></p>

| Semantic region | Role | Computational contract |
|:--|:--|:--|
| **S · Protected** | Preserve dominant GEN semantics | Standardize leading covariance coordinates and bypass editing |
| **M · Editable** | Isolate preference-relevant variation | Express GEN and INT in one basis; admit their difference direction by direction |
| **N · Null** | Exclude weak semantic directions | Remove trailing covariance directions from the editing input |

The editable residual and its admission coefficient are

$$r_i=U_M^\top(e_i^t-e_i^g),\qquad a_i=\mathcal T_\tau\!\left(\omega_M\odot\sigma(W_r r_i+b_r)\odot\sigma(W_c c_i+b_c)\right).$$

The admitted increment lands in the behavior-side representation through a
lightweight residual adapter:

$$\bar r_i=a_i\odot r_i,\qquad \Delta_i=F_{\mathrm{land}}(\bar r_i),\qquad \tilde h_i=h_i+\Delta_i.$$

The image contributes a **nine-dimensional evidence descriptor** derived from
patch–text response fields. It regulates admission; image embeddings are not
concatenated into the CTR features. Magnitude and dependence penalties constrain
the landed update. [Equations, operators and defaults →](docs/method.md)

## Quick Start

Clone the repository and set up the environment:

```bash
git clone https://github.com/Ygier/TriSAGE.git
cd TriSAGE

conda env create -f environment.yml
conda activate TriSAGE

python -m unittest discover -s tests -v
python scripts/smoke.py
```

If the `TriSAGE` environment already exists, activate it and install the package
with `pip install -e .` instead of creating another environment.

The CPU smoke run generates synthetic catalog embeddings, patch responses and
interaction inputs in a fresh temporary directory. It trains **both DIN and
DeepFM**, chooses checkpoints by validation AUC, and evaluates the selected
models. Its metrics verify execution and are not paper benchmark results.

## Use Your Own Data

Provide an aligned feature catalog and explicit benchmark splits; the complete
schema is described in [Data Interface](docs/data.md).

```bash
python scripts/train.py \
  --features /path/to/features.npz \
  --splits /path/to/splits \
  --config configs/paper.yaml \
  --output-dir /path/to/new-run \
  --device cuda:0

python scripts/evaluate.py \
  --checkpoint /path/to/new-run/model.pt \
  --features /path/to/features.npz \
  --splits /path/to/splits \
  --split test --device cuda:0
```

Feature preparation accepts item metadata and locally stored encoder weights:

```bash
# Run this stage in a GPU environment with the optional encoder dependencies.
pip install -e ".[encoders]"
python scripts/prepare_features.py \
  --items /path/to/items.jsonl \
  --llm-path /path/to/Llama-3.1-8B-Instruct \
  --text-encoder-path /path/to/bge-m3 \
  --clip-path /path/to/clip-vit-base-patch32 \
  --output-dir /path/to/new-features --device cuda:0
```

The offline stage uses [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
for GEN/INT generation, [BGE-M3](https://huggingface.co/BAAI/bge-m3) for shared text
encoding, and [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32)
for grounding. These models are obtained separately under their respective terms.

## Read the Code

| Component | Entry point |
|:--|:--|
| Centered covariance and spectral partition | [`spectral.py`](src/trisage/spectral.py) |
| Patch-level response statistics | [`evidence.py`](src/trisage/evidence.py) |
| Multiplicative admission, residual landing, safety loss | [`admission.py`](src/trisage/admission.py) |
| DIN / DeepFM integration | [`models.py`](src/trisage/models.py) |
| Dual-view generation and frozen encoders | [`offline.py`](src/trisage/offline.py) |
| Training, validation selection, held-out evaluation | [`training.py`](src/trisage/training.py) |

`TriSAGEEmbedding` behaves like an item embedding layer, with ID `0` reserved
for padding. The same layer encodes candidates and their preceding histories.
The included backbones expose user IDs, item IDs and histories; benchmark-specific
categorical fields can be supplied by an existing CTR backbone using this layer.

**Verification scope.** CPU tests cover the mathematical operators, exclusion of
outcome fields from text generation, catalog alignment, protected-coordinate
invariance, zero-update rejection and checkpoint restoration. Full-weight encoder
execution, GPU training and multi-seed benchmark reproduction require separately
obtained resources. [Local validation record](docs/validation.json)

## Citation

```bibtex
@inproceedings{chen2026trisage,
  author    = {Ziyun Chen and Yuhan Wang and Qing Xie and Mengzi Tang
               and Huping Yu and Honghao Li and Bolong Zheng},
  title     = {{TriSAGE}: A Tri-subspace Semantic Admission Framework
               for Multimodal CTR Prediction},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  doi       = {10.1145/3767308.3835908}
}
```

<p align="center"><sub>TriSAGE · ACM Multimedia 2026 · Code: MIT License</sub></p>
