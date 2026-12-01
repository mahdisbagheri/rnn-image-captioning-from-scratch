# RNN Image Captioning from Scratch

Image captioning with a pretrained RegNet visual encoder and manually implemented vanilla RNN decoder.

## Highlights
- Explicit recurrent forward/backward operations and gradient checking.
- Word embeddings, temporal softmax loss, greedy and top-k decoding.
- Recorded maximum numerical gradient error: **1.989e-9**; final logged training loss: **0.2096**.

## Run
The notebook requires `rnn_captioning.py`, `a5_helper.py`, `helpers_module/` and the trusted preprocessed COCO dataset in `datasets/coco.pt`. These companion files are not yet included in this repository. No BLEU or CIDEr benchmark was measured.

Adapted from course-provided starter material.
