# FlashAttention: Paper Review Code

Code for our CS 7150 (Deep Learning) final paper review of
[*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*](https://arxiv.org/abs/2205.14135) (Dao et al., 2022).

The goal is to understand the paper by rebuilding its main ideas in plain PyTorch. We build up from the online (tiled) softmax trick to a line-by-line simulation of Algorithm 1, then check each step against PyTorch's reference implementations.

## Repository layout

```
.
├── playground/
│   ├── softmax.ipynb         # Building blocks: online softmax and tiling
│   └── FlashAttention.ipynb  # Simulation of Algorithm 1 from the paper
└── experiments/
    └── experiments.ipynb     # Experiments (see below)
```

### `playground/softmax.ipynb`

Works through the softmax tricks that FlashAttention relies on, each checked with `torch.testing.assert_close` against `torch.softmax`:

- **Regular softmax**: the naive version.
- **Scaled softmax**: subtracting the max to keep the computation numerically stable.
- **Decomposition trick**: combining softmax statistics (`m`, `l`) across blocks, which is what makes tiling possible.
- **Blockwise softmax**: computing softmax one block at a time while rescaling earlier results.
- **Lazy softmax**: putting off the normalization until the end when multiplying by values.
- **Q, K, V breakdown**: working out the block sizes `Bc`, `Br`, `Tr`, `Tc` from the SRAM size `M` and head dimension `d`.

### `playground/FlashAttention.ipynb`

`my_flash_attention(Q, K, V, is_causal=False)` follows Algorithm 1 from the paper step by step on tensors of shape `(B, H, T, d)`: an outer loop over K/V blocks, an inner loop over Q blocks, and running max (`m`) and sum (`l`) statistics. It also supports causal masking. Its output is checked against `F.scaled_dot_product_attention`.

> **Note:** This simulates the algorithm only. It does not fuse kernels or manage SRAM/HBM, so it will **not** match the speed or memory savings of a real FlashAttention kernel. It is meant to show that the tiled computation gives exact attention.

## Experiments

<!-- TODO: experiments section to be added by teammate -->

_Coming soon._

## Setup

Requires Python 3 with `torch`, `datasets`, `matplotlib` and `jupyter`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch datasets matplotlib jupyter
jupyter notebook
```

The notebooks pick the best available device in this order: CUDA, then Apple MPS, then CPU.

## Reference

Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022. [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
