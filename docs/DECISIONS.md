# Decision records

<!-- TODO(Shraddha): confirm or correct every "Why" marked TODO(confirm) in ADR-001 to ADR-003. They are the reasons
     proposed in the revamp document, not reasons recorded when the choice was made. -->

## ADR-001: DenseNet-121 as the classifier

- **Context:** Four classes and a small dataset (846 unique images after cleaning). Training from scratch is not realistic.
- **Options considered:** DenseNet-121, ResNet, EfficientNet. TODO(confirm) whether the others were tried: no comparison is in this repository.
- **Decision:** ImageNet-pretrained DenseNet-121; denseblock3, denseblock4, norm5 and the classifier are trained.
- **Why:** TODO(confirm): small dataset, ImageNet pretraining available, and dense connections reuse features.
- **Trade-off accepted:** Without a comparison, we cannot claim it is the best backbone for this data.

## ADR-002: Grad-CAM as the default explanation

- **Context:** The demo runs on a CPU and a person waits for the result. The app implements Grad-CAM, Integrated Gradients and SHAP.
- **Options considered:** Grad-CAM, Integrated Gradients, SHAP, or all three by default.
- **Decision:** Only Grad-CAM is ticked by default in the UI. The other two stay available with a "may take ~30 s" note.
- **Why:** TODO(confirm): it is fast (one forward and one backward pass), while SHAP is too slow for interactive use.
- **Trade-off accepted:** Grad-CAM is coarse: the last dense block is 8×8 for a 256×256 input, so maps are smooth and cannot outline small structures.

## ADR-003: Template text instead of a language model

- **Context:** The app turns a prediction and attention features into sentences. Invented medical text would be harmful.
- **Options considered:** Fixed templates, a language model API. An earlier README described an LLM prompt; no LLM call is in this codebase.
- **Decision:** Fixed templates in `xai/nlp_explainer.py`.
- **Why:** TODO(confirm): deterministic, cannot hallucinate, needs no API key. The text can be tested: `tests/unit/test_nlp_explainer.py` checks that it only repeats values it was given.
- **Trade-off accepted:** The text is repetitive and says no more than the numbers do.

## ADR-004: Hash-deduplicated, then grouped, splitting

- **Context:** The original Kaggle folders hold 153 byte-identical copies, and 46 of the 315 test images also appear in train or valid. The dataset has no patient IDs.
- **Options considered:** Keep the original folders; remove byte-identical copies only (v2); also group near-duplicates and cross-validate (v3). For grouping: pHash or embedding ("or" rule), both ("and"), or the combined rule.
- **Decision:** One copy per MD5, then near-duplicate groups with the combined rule (embedding cosine ≥ 0.95, or pHash distance ≤ 8 with cosine ≥ 0.93), then grouped 5-fold cross-validation.
- **Why:** The v2 split alone scored 99.2%, but 98 of its 127 test images share a group with a training image. The "or" rule chained 464 of the 846 images into one group. The rule was chosen from pair labels and image sheets, never from model accuracy.
- **Trade-off accepted:** Five trainings instead of one, a much lower and less stable headline (81.8% ± 9.8%), and groups that only approximate patients.
