# Method

TriSAGE treats external semantics as an admission problem. A frozen item catalog
provides two semantic views and compact grounding evidence; the CTR objective
learns which directions to admit and how to land their update.

| Equation | Operator | Source |
|:--|:--|:--|
| 2–3 | Complementary GEN/INT prompts; shared frozen semantic encoder | `offline.py` |
| 4 | GEN mean, centered covariance and descending SVD basis | `spectral.py` |
| 5 | Clipped inverse-spectrum direction weights | `spectral.py` |
| 6–7 | Shared centered editable coordinates; `r = m_INT - m_GEN` | `admission.py` |
| 9–12 | CLIP patch cosines, signed differential field and nine statistics | `evidence.py` |
| 13–14 | Separate sigmoid semantic/visual gates, multiplied by the spectral prior | `admission.py` |
| 15 | Bias-free residual landing into the behavior slot | `admission.py` |
| 16 | Update magnitude and batch-wise behavioral dependence | `safety_regularization` |

## Geometry and Landing

The catalog contains static item content; no interaction labels enter covariance
estimation. Padding is introduced only after fitting the spectrum and is excluded
from all catalog statistics. Both semantic views use the GEN mean and GEN basis.
Protected coordinates are standardized by `(sigma_S + eps)^(-1/2)` and bypass
editing. Trailing null directions never reach the residual or its semantic gate.

An item representation concatenates protected GEN coordinates with a trainable
behavior slot. The landing adapter maps admitted editable coordinates to this
slot; a zero protected-coordinate increment is prepended before residual addition.
This preserves protected coordinates exactly while retaining ordinary ID learning.
The adapter has no biases and its output layer starts at zero. Consequently,
zero admitted input produces zero update, and initialization preserves the base
item representation exactly.

## Explicit Operators

- **Spectral prior:** `clip((sigma_M + 1e-8)^(-gamma), 0, scale_max)`.
- **View statistics:** mean cosine strength, fraction of responses above `0.2`,
  and entropy of the softmax over spatial responses, using natural logarithms.
- **Difference statistics:** mean, top-5 mean and maximum of `A_INT - A_GEN`.
  The difference retains its sign; top-K is bounded by the number of patches.
- **Shrinkage:** `T_tau(x) = relu(x - tau)`, with default `tau = 0.1`.
  Coefficients are nonnegative; spectral scaling can make them greater than one.
- **Missing image:** an explicit validity mask sets admission to zero. Missing
  images and a genuine zero response descriptor are distinguishable.
- **Safety:** amplitude is `mean(sum(Delta**2, dim=-1))`; dependence is
  `sum((Delta.T @ H)**2)`, without centering or batch normalization.
  The objective is `BCE + lambda_amp*amplitude + lambda_deco*dependence`.

These operator settings are exposed in code/configuration. The main configuration
uses 64 item dimensions, 32 protected coordinates, 32 semantic null directions,
adapter hidden size 128, dropout 0.1, spectral exponent 1 and maximum scale 30.
AdamW uses learning rate `1e-3`, batch size 512 and at most 20 epochs, with cosine
decay and no warm-up. Validation AUC controls checkpoint selection and stopping.

## Frozen Encoders

The offline pipeline loads local Llama-3.1-8B-Instruct, BGE-M3 and CLIP ViT-B/32
weights. Generation uses temperature 0.3, top-p 0.9 and up to 256 new tokens.
BGE uses normalized CLS pooling with a maximum length of 512. CLIP text uses its
own text encoder; its vectors are never mixed with the BGE coordinate system.
The CLIP class token is excluded from the patch field. Remaining visual tokens
pass through the visual post-layer norm and projection before cosine matching.

The DIN and DeepFM backbones use IDs and item histories. Preserve the target
benchmark's splits, chronological history construction, categorical fields and
evaluation protocol when integrating the admission module into a larger backbone.
The CPU smoke run verifies computation and does not establish benchmark accuracy.
