# Experimental Plan

## Research Aim

Investigate the effectiveness and computational
efficiency of transformer-based models for automated
university student complaint classification.

## Research Questions

1. How effectively can transformer-based models
   classify university student complaints?

2. How do BERT, DistilBERT and ALBERT compare in
   classification performance and computational
   efficiency?

3. Can model optimisation reduce model size and
   inference time while maintaining acceptable
   classification performance?

## Selected Models

- BERT: bert-base-uncased
- DistilBERT: distilbert-base-uncased
- ALBERT: albert-base-v2

## Initial Training Configuration

- Maximum sequence length: 128 tokens
- Batch size: 8
- Epochs: 5
- Learning rate: 0.00002
- Random seed: 42
- Training device: NVIDIA RTX 5060

These settings are provisional and will be validated
during experimentation.

## Classification Evaluation

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Weighted F1-score
- Per-category performance
- Confusion matrix

## Computational Evaluation

- Total model parameters
- Trainable model parameters
- Model storage size
- Training duration
- Inference latency
- GPU memory consumption

Inference measurements will use consistent hardware,
input lengths and batch sizes, with GPU warm-up and
synchronisation where applicable.

## Optimisation Experiments

- Layer freezing
- Parameter-efficient fine-tuning
- Model quantisation
- Model compression where appropriate

Each optimisation will be compared with the
corresponding unoptimised model.

## Experimental Controls

- Consistent dataset splits
- Group-aware separation of related complaints
- Reproducible random seeds
- Consistent evaluation metrics
- Identical test samples
- No test data used for hyperparameter selection

## Supervisor Review

Initial experimental findings will be presented to
the supervisor before incorporating additional datasets
or selecting the final deployment model.

## Ethics

Experiments involving student complaint records will
begin only after the applicable ethical requirements
have been confirmed.