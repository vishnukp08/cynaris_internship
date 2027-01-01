# Enhancement Plan — Sentiment Analysis with HuggingFace Transformers

## Goal
Improve out-of-domain sentiment classification accuracy and macro-F1 on product/e-commerce reviews by fine-tuning a Transformer model instead of relying solely on a bag-of-words/TF-IDF baseline.

## Technique
Fine-tune a pretrained HuggingFace sentiment classifier (e.g., `distilbert-base-uncased` or `roberta-base`) on a custom domain dataset of e-commerce reviews (with train/validation stratification and label mapping aligned to existing sentiment classes), then evaluate against the saved baseline in `models/results.csv`.

## Expected Metric Improvement
Baseline: 0.50 accuracy (`RandomForestClassifier`, W3D4 run on 2026-12-30; beating `LogisticRegression` at 0.25 accuracy on 2026-12-29)
Target:   +0.10 to +0.20 macro-F1 / accuracy lift on the held-out domain validation split (conservative target pending label-schema check)

## Implementation Steps
1. Data prep & schema check (~1 hour): Collect/load the e-commerce review dataset, normalize labels to match the project's sentiment classes, deduplicate, and create a stratified train/val/test split.
2. Fine-tuning & evaluation (~1.5 hours): Fine-tune the HuggingFace sequence classifier in a `.venv` using PyTorch/Trainer (2–3 epochs, learning rate ~2e-5, early stopping/best checkpoint), log validation metrics, and append comparison rows to `models/results.csv`.
3. Error analysis & artifact export (~45 min): Inspect confusion matrix/misclassified reviews, save inference/scoring output under `data/`, and document commands/caveats in the README.

## New Dependencies
- `transformers`
- `datasets`
- `accelerate`
- `evaluate`
- `torch` (if not already installed in `.venv`)

## Data Sources
- Custom e-commerce review dataset (e.g., public product reviews CSV/JSONL with review text and star/polarity labels, mapped cleanly to target classes).

## Files to Modify
- `docs/enhancement_plan.md` (this plan)
- `models/results.csv` (record fine-tuned metrics alongside baseline)
- `data/scored_records.csv` (or domain evaluation output)
- Training/evaluation script under the active Week 4 module folder
- `README.md` (update usage and results summary)

## Risk / Fallback
If the enhancement doesn't improve metrics, fallback is: keep the best TF-IDF + `RandomForestClassifier` model from `models/results.csv` as the default inference path, restrict fine-tuning to a smaller balanced subset with class weights, or use zero-shot/prompted scoring only for offline error analysis.

## Mentor Review
- Status: Pending approval before starting Week 4.
