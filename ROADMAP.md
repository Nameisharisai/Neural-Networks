# Study roadmap

## Foundations
Derive gradients for an affine transformation and activation. Train an MLP on XOR with fixed random seeds; compare gradients to finite differences. Next: NumPy convolution and a small LeNet-style classifier.

## Optimization and generalization
Compare SGD and Adam on the same quadratic loss. Experiment with dropout, layer normalization and weight decay. Explain the difference between training-mode and evaluation-mode dropout. Next: benchmark optimizers on a held-out split.

## Sequences
Trace hidden-state recurrence for a short input, then inspect the LSTM gate equations. Next: train a character-level model with backpropagation through time and compare against a feed-forward baseline.

## Transformers and language models
Implement scaled dot-product attention with a causal mask. Draw the tensor shapes and confirm future positions have zero attention. Next: implement multi-head attention, position encoding, residual blocks and train a tiny language model on a public-domain dataset.

## Generative models
Inspect a forward diffusion schedule and velocity of signal loss. Compare the roles of reconstruction and latent regularization in a VAE. Next: train a toy 1D denoising model, then a small GAN and VAE.

## Reinforcement learning
Learn action values in a tiny deterministic environment. Separate exploration from exploitation and test policy performance. Next: replace tabular Q-values with a value network and add a replay buffer.

## Modern language-model techniques
Compute a low-rank update and simple symmetric int8 quantization. Compare a student distribution to a teacher distribution. Next: measure memory/quality tradeoffs for KV caching and attention optimizations.

## Evidence checklist
For a completed implementation, record the paper and link, what was simplified, test results, runtime/compute assumptions, and the experiment you actually performed. Do not claim published benchmark results unless independently reproduced.
