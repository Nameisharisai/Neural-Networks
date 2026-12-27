# Neural Networks — from fundamentals to modern AI

A practical study lab for learning neural networks by reading papers, building small models and testing their behavior.

Inspired by [Saurabh's History-of-Deep-Learning](https://github.com/saurabhaloneai/History-of-Deep-Learning). This repository is an independently authored learning project; it is not a mirror or a claim of completing the source author's work.

## Start here

- [Research paper reading checklist](PAPERS.md) — 71 distinct paper entries spanning foundational networks through efficient LLM inference.
- [Learning roadmap](ROADMAP.md) — prerequisites, exercises and what to implement next.
- [Runnable labs](labs/) — small, CPU-friendly NumPy exercises.
- [Tests](tests/) — shape, numerical and behavioral checks.

## Learning path

| Topic | Start with | Practice |
| --- | --- | --- |
| Foundations | Backpropagation, LeNet and AlexNet | [XOR network](labs/foundations.py) |
| Optimization | Adam, normalization, dropout | [Optimizer and regularization lab](labs/optimization.py) |
| Sequence models | RNN and LSTM | [Recurrent computation](labs/sequences.py) |
| Transformers | Attention, BERT and GPT | [Causal attention](labs/attention.py) |
| Generative modeling | VAE, GAN and diffusion | [Diffusion intuition](labs/generative.py) |
| Reinforcement learning | Q-learning and DQN | [Tabular learning](labs/reinforcement.py) |
| Efficient LLMs | LoRA, distillation and quantization | [Efficiency primitives](labs/efficiency.py) |

These are original **educational demonstrations**, not full reproductions of all 71 research papers. More complete PyTorch/JAX implementations and replication experiments are planned, not described as completed.

## Run the first labs

```bash
python -m venv .venv
# Activate the environment (PowerShell: .venv\Scripts\Activate.ps1)
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m labs.foundations
python -m unittest discover -s tests -v
```

No model API keys, paid compute or datasets are needed for the initial examples.

## How to use this repository

1. Pick a topic and read the linked original paper.
2. Run the small implementation, inspect tensor shapes, and change a parameter.
3. Record what broke or improved in `notes/`, including measured results and uncertainty.
4. Add full implementations only when they are independently understood and tested.

## Attribution

The paper selection was inspired by Saurabh's public collection. Research work belongs to its respective authors; paper links are provided instead of redistributing PDFs. Code in this study lab is written independently for education.
