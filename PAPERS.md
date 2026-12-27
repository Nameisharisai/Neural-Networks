# Research papers — reading tracker

This is a learning bibliography, not a collection of reproduced papers. Open each linked source to read it. All entry boxes start unchecked; mark them only after reading and taking your own notes.

**Scope:** 71 distinct entries covering the topic selections in [Saurabh's History-of-Deep-Learning](https://github.com/saurabhaloneai/History-of-Deep-Learning). The index is independently reorganized. Repeated LoRA is listed once, and the mismatched GPT/GPT-2 links are replaced with the original OpenAI papers. Links were sourced from the collection; not every destination was individually tested. Some papers may require publisher access.


## 1. Neural network foundations

- [ ] **Backpropagation** (1986) — [Learning Internal Representations by Error Propagation](https://www.iro.umontreal.ca/~vincentp/ift3395/lectures/backprop_old.pdf) • Source chapter; the related 1986 Nature article is https://doi.org/10.1038/323533a0.
- [ ] **CNN** (1989) — [Backpropagation Applied to Handwritten Zip Code Recognition](http://yann.lecun.com/exdb/publis/pdf/lecun-89e.pdf)
- [ ] **LeNet** (1998) — [Gradient-Based Learning Applied to Document Recognition](http://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf)
- [ ] **AlexNet** (2012) — [ImageNet Classification with Deep Convolutional Networks](https://papers.nips.cc/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf)
- [ ] **U-Net** (2015) — [Convolutional Networks for Biomedical Image Segmentation](https://arxiv.org/abs/1505.04597)

## 2. Optimization and generalization

- [ ] **Weight Decay** (1991) — [A Simple Weight Decay Can Improve Generalization](https://proceedings.neurips.cc/paper/1991/hash/8eefcfdf5990e441f0fb6f3fad709e21-Abstract.html)
- [ ] **ReLU** (2011) — [Deep Sparse Rectified Neural Networks](https://www.cs.toronto.edu/~hinton/absps/reluICML.pdf)
- [ ] **Residuals** (2015) — [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [ ] **Dropout** (2014) — [Preventing Neural Networks from Overfitting](https://www.cs.toronto.edu/~hinton/absps/JMLRdropout.pdf)
- [ ] **BatchNorm** (2015) — [Accelerating Deep Network Training](https://arxiv.org/abs/1502.03167)
- [ ] **LayerNorm** (2016) — [Layer Normalization](https://arxiv.org/abs/1607.06450)
- [ ] **GELU** (2016) — [Gaussian Error Linear Units](https://arxiv.org/abs/1606.08415)
- [ ] **Adam** (2014) — [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980)

## 3. Sequence models and embeddings

- [ ] **RNN** (1989) — [Continually Running Fully Recurrent Neural Networks](https://www.bioinf.jku.at/publications/older/2604.pdf)
- [ ] **LSTM** (1997) — [Long-Short Term Memory](https://www.bioinf.jku.at/publications/older/2308.pdf)
- [ ] **Learning to Forget** (2000) — [Continual Prediction with LSTM](https://www.researchgate.net/publication/221601044_Learning_to_Forget_Continual_Prediction_with_LSTM)
- [ ] **Word2Vec** (2013) — [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781)
- [ ] **Phrase2Vec** (2013) — [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546)
- [ ] **Encoder-Decoder** (2014) — [RNN Encoder-Decoder for Machine Translation](https://arxiv.org/abs/1406.1078)
- [ ] **Seq2Seq** (2014) — [Sequence to Sequence Learning](https://arxiv.org/abs/1409.3215)
- [ ] **Attention** (2014) — [Neural Machine Translation with Alignment](https://arxiv.org/abs/1409.0473)
- [ ] **Mixture of Experts** (2017) — [Sparsely-Gated Neural Networks](https://arxiv.org/abs/1701.06538)

## 4. Transformers and language models

- [ ] **Transformer** (2017) — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [ ] **BERT** (2018) — [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805)
- [ ] **RoBERTa** (2019) — [Robustly Optimized BERT Pretraining](https://arxiv.org/abs/1907.11692)
- [ ] **T5** (2019) — [Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683)
- [ ] **GPT** (2018) — [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf)
- [ ] **GPT-2** (2019) — [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [ ] **GPT-3** (2020) — [Few-Shot Learning](https://arxiv.org/abs/2005.14165)
- [ ] **GPT-4** (2023) — [Advanced Language Model](https://arxiv.org/abs/2303.08774)
- [ ] **LoRA** (2021) — [Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [ ] **RLHF** (2019) — [Fine-Tuning from Human Preferences](https://arxiv.org/abs/1909.08593)
- [ ] **InstructGPT** (2022) — [Following Instructions with Human Feedback](https://arxiv.org/abs/2203.02155)
- [ ] **Vision Transformer** (2020) — [Image Recognition with Transformers](https://arxiv.org/abs/2010.11929)
- [ ] **ELECTRA** (2020) — [Discriminative Pre-training](https://arxiv.org/abs/2003.10555)

## 5. Vision and generative models

- [ ] **GAN** (2014) — [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661)
- [ ] **VAE** (2013) — [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)
- [ ] **VQ VAE** (2017) — [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937)
- [ ] **Initial Diffusion** (2015) — [Nonequilibrium Thermodynamics](https://arxiv.org/abs/1503.03585)
- [ ] **Denoising Diffusion** (2020) — [Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [ ] **Improved Denoising Diffusion** (2021) — [Improved Denoising Diffusion](https://arxiv.org/abs/2102.09672)
- [ ] **CLIP** (2021) — [Visual Models from Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- [ ] **DALL-E** (2021-2022) — [Text-to-Image Generation](https://arxiv.org/abs/2102.12092)
- [ ] **SimCLR** (2020) — [Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709)

## 6. Learning through interaction and scientific AI

- [ ] **Deep Reinforcement Learning** (2017) — [Mastering Chess and Shogi](https://arxiv.org/abs/1712.01815)
- [ ] **Deep Q-Learning** (2013) — [Playing Atari Games](https://www.cs.toronto.edu/~vmnih/docs/dqn.pdf)
- [ ] **AlphaGo** (2016) — [Mastering the Game of Go](https://www.nature.com/articles/nature16961.pdf)
- [ ] **AlphaFold** (2021) — [Protein Structure Prediction](https://www.nature.com/articles/s41586-021-03819-2.pdf)

## 7. Modern and further reading

- [ ] **Deep Learning Survey** (2015) — [By LeCun, Bengio, and Hinton](https://www.cs.toronto.edu/~hinton/absps/NatureDeepReview.pdf)
- [ ] **BigGAN** (2018) — [Large Scale GAN Training](https://arxiv.org/abs/1809.11096)
- [ ] **WaveNet** (2016) — [Generative Model for Raw Audio](https://arxiv.org/abs/1609.03499)
- [ ] **BERTology** (2020) — [Survey of BERT Use Cases](https://arxiv.org/abs/2002.10063)

### Scaling and Model Optimization

- [ ] **Scaling Laws for Neural Language Models** (2020) — [Predicting Model Performance](https://arxiv.org/abs/2001.08361)
- [ ] **Chinchilla** (2022) — [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
- [ ] **Gopher** (2022) — [Scaling Language Models with Massive Compute](https://arxiv.org/abs/2112.11446)

### Fine-tuning and Adaptation

- [ ] **P-Tuning** (2021) — [Prompt Tuning with Soft Prompts](https://arxiv.org/abs/2103.10385)
- [ ] **Prefix-Tuning** (2021) — [Optimizing Continuous Prompts](https://arxiv.org/abs/2101.00190)
- [ ] **AdaLoRA** (2023) — [Adaptive Low-Rank Adaptation](https://arxiv.org/abs/2303.10512)
- [ ] **QLoRA** (2023) — [Efficient Fine-Tuning of Quantized Models](https://arxiv.org/abs/2305.14314)

### Inference and Optimization Techniques

- [ ] **FlashAttention** (2022) — [Fast and Memory-Efficient Attention](https://arxiv.org/abs/2205.14135)
- [ ] **FlashAttention-2** (2023) — [Faster Attention Mechanism](https://arxiv.org/abs/2307.08691)
- [ ] **Direct Preference Optimization (DPO)** (2023) — [Aligning Language Models with Human Preferences](https://arxiv.org/abs/2305.18046)

### Pre-training and Model Architecture

- [ ] **Mixture of Experts (MoE)** (2022) — [Scaling Language Models with Sparse Experts](https://arxiv.org/abs/2201.05596)
- [ ] **GLaM** (2021) — [Efficient Scaling with Mixture of Experts](https://arxiv.org/abs/2112.06905)
- [ ] **Switch Transformers** (2022) — [Scaling to Trillion Parameter Models](https://arxiv.org/abs/2101.03961)

### Reasoning and Capabilities

- [ ] **Chain of Thought Prompting** (2022) — [Reasoning with Language Models](https://arxiv.org/abs/2201.11903)
- [ ] **Self-Consistency** (2022) — [Improving Language Model Reasoning](https://arxiv.org/abs/2203.11171)
- [ ] **Tree of Thoughts** (2023) — [Deliberate Problem Solving](https://arxiv.org/abs/2305.10601)

### Efficiency and Compression

- [ ] **DistilBERT** (2019) — [Distilled Version of BERT](https://arxiv.org/abs/1910.01108)
- [ ] **Knowledge Distillation** (2020 (preprint)) — [Knowledge Distillation: A Survey](https://arxiv.org/abs/2006.05525)
- [ ] **Pruning and Quantization Techniques** (2022) — [Model Compression Survey](https://arxiv.org/abs/2102.06322)

## Study note template

For every paper, record the problem, core idea, important formula, one experiment, limitations, and what you would try next. Mark implementation or replication only after running and checking your code.
