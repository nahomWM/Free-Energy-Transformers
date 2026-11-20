# Free-Energy Transformers — System Architecture

## 1. Overview

The **Free-Energy Transformer (`FETransformer`)** reformulates the standard autoregressive Transformer into a hierarchy of coupled variational inference modules. Rather than computing a single forward pass followed by a global backward pass, `FETransformer` executes $T$ coupled relaxation sweeps across all stages in reverse topological order (from output projection down to token/position embeddings).

```text
  Token IDs ──► [EmbeddingModule] ◄──► [TransformerStage 0..N-1] ◄──► [ProjectionHead] ──► Logits
                    │                          │                              │
                    ▼                          ▼                              ▼
                 FELayer                    FELayer (QKV, Out,             FELayer
             (Word + Pos)                   FC1, FC2) + Lateral          (Softmax Error)
```

---

## 2. Core Components

### Tensor Engine (`include/fet/tensor.hpp`, `src/tensor.cpp`)
- Contiguous `float32` row-major storage supporting 1D–4D shapes.
- OpenMP-parallelized matrix multiplications (`matmul_2d`, `matmul_2d_trans_b`, `matmul_3d_2d`, `matmul_3d_2d_no_trans`), RMSNorm, GELU, numerically stable Softmax / Log-Softmax, and causal scaled dot-product attention.

### Lateral Coupling (`include/fet/lateral_coupling.hpp`, `src/lateral_coupling.cpp`)
- Maintains a square inhibitory/decorrelating matrix $W_{\text{lat}} \in \mathbb{R}^{H \times H}$ initialized with Xavier uniform weights.
- Modulates state updates via $\Delta x = \varepsilon + x W_{\text{lat}}$.
- Updates via anti-Hebbian plasticity $\Delta W_{\text{lat}} = -\eta (x^\top x)$ and projects rows back onto the unit L2 hypersphere.

### Free-Energy Layer (`include/fet/fe_layer.hpp`, `src/fe_layer.cpp`)
- Encapsulates variational state caches (`x`, `mu`, `error`), accumulated free energy, and per-step error records.
- Supports two free-energy functionals:
  - `fe_quad`: Quadratic variational free energy $\frac{1}{2}(\mu - \text{target})^2$.
  - `kld`: Clamped batch-mean Kullback–Leibler divergence $D_{\text{KL}}(\text{target} \,\|\, \text{softmax}(\mu))$.

### Transformer Stages (`include/fet/layers.hpp`, `src/layers.cpp`)
Each `TransformerStage` contains:
- `ln1`, `ln2`: `RMSNormParams`
- `attn`: `AttentionModule` with separate `FELayer` instances for multi-head QKV attention (`fe_qkv`) and output projection (`fe_output`), plus optional KV caching.
- `mlp`: `FeedForwardModule` with `fc1` ($D \to 4D$, GELU) and `fc2` ($4D \to D$) coupled via `fe_layer1` and `fe_layer2`.

---

## 3. Reverse-Sweep Inference Schedule

For each inference iteration $t \in \{0, \dots, T-1\}$:
1. **ProjectionHead** minimizes error against one-hot target tokens and propagates top-down error.
2. **TransformerStages** ($N-1 \to 0$) update `mlp.fe_layer2`, `mlp.fe_layer1`, `attn.fe_output`, and `attn.fe_qkv` in sequence, exchanging bottom-up targets and top-down error signals.
3. **EmbeddingModule** updates word and positional embedding tables using clamped local updates.

