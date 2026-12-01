# Image Captioning with a Vanilla RNN

An image-to-text pipeline combining a pretrained RegNet-X-400MF visual encoder with an explicitly implemented recurrent decoder in PyTorch.

## Architecture

`Image → RegNet features (400D) → Initial hidden state → RNN decoder → Vocabulary predictions`

- Manual single-step and sequence-level recurrent forward/backward passes.
- Backpropagation through time, word embeddings and masked temporal softmax loss.
- Numerical gradient checking against central differences and PyTorch autograd.
- Greedy decoding and top-k sampling with adjustable temperature.

## Dataset and training

Preprocessed COCO subset with 112 × 112 RGB images, 864 vocabulary tokens and captions up to 17 tokens. Main training uses 10,000 draws with replacement, with 500 validation pairs.

| Parameter | Value |
|---|---|
| Word embedding dimension | 256 |
| Hidden dimension | 512 |
| Learning rate | 0.001 |
| Main training epochs | 60 |
| Small-set overfit experiment | 50 examples, 80 epochs |

## Experimental results

| Verification / experiment | Recorded value |
|---|---:|
| Maximum single-step numerical gradient error | 1.989e-9 |
| Maximum sequence backward error vs. autograd | 1.456e-16 |
| Small-set final training loss | 0.2321 |
| Main initial training loss | 48.1496 |
| Main final training loss | 0.2096 |

Top-k sampling with k=1 reproduced greedy decoding. Increasing temperature with k=5 increased diversity but sometimes reduced caption relevance.

## Getting started

Open [rnn_captioning.ipynb](rnn_captioning.ipynb) in Jupyter. CUDA is recommended. The experiment requires the companion modules `rnn_captioning.py`, `a5_helper.py`, `helpers_module/` and a trusted preprocessed COCO file at `data/coco.pt` (legacy `datasets/coco.pt` is also supported). The Python companion modules are included. The trusted preprocessed dataset and trained weights are not included.

## Limitations and attribution

Training loss and gradient checks do not establish caption generalization. No BLEU or CIDEr benchmark was measured. The visual backbone is pretrained, not trained from scratch. Adapted from academic starter code; dataset and starter-code redistribution rights should be verified.

## Recorded results visualization

![Recorded experiment comparison](figures/recorded_results.svg)

## Dataset configuration and validation checks

Set `PROJECT_DATA_DIR` to the input directory (standard: `data/`). Run from the repository root.

```bash
pip install -r requirements.txt
python -m pytest -q
```

Tests check notebook syntax and selected model behavior; the full training runs are not part of the test suite.


The manual RNN step passed a local CPU gradient comparison against PyTorch autograd. Full captioning training was not repeated. The unrelated university submission utility is intentionally omitted.
