# Free-Energy Transformers (FET)

[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.cppreference.com/w/cpp/20)
[![OpenMP](https://img.shields.io/badge/OpenMP-Parallel-green.svg)](https://www.openmp.org/)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero-brightgreen.svg)](#building)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#)

**Free-Energy Transformers (`FET`)** is a high-performance, zero-dependency **C++20** implementation of hierarchical **Variational Free-Energy Minimization** for autoregressive Transformer language models.

Instead of global end-to-end backpropagation, every module—token/position embeddings, multi-head causal self-attention, feed-forward blocks, and the output projection—maintains its own latent state and minimizes a local variational free-energy objective through $T$-step reverse-sweep relaxation and strictly local Hebbian / anti-Hebbian synaptic plasticity.

---

## Highlights

- **Zero External Dependencies**: Pure C++20 with OpenMP (`g++` or `clang++`). No Python, PyTorch, or external tensor libraries required.
- **Reverse-Sweep Variational Inference**: Replaces global backward-pass activation graphs with $T$-step iterative state relaxation and clamped local weight updates.
- **Anti-Hebbian Lateral Coupling**: Row-L2-normalized lateral inhibition matrices ($W_{\text{lat}}$) decorrelate latent representations without global orthogonality regularizers.
- **Incremental Heap-Indexed BPE Tokenizer**: Max-heap + inverted-index BPE training in native C++ (**31.2x faster** than naive full-scan BPE: `4.61 s` vs. `143.84 s` on Tiny Shakespeare, $V=1024$).
- **Cache-Blocked GEMM & Parallel QKV**: `32x32x64` cache-tiled matrix multiplication with OpenMP `collapse(2)` + SIMD reductions and parallelized multi-head QKV updates.
- **Unified `fet` CLI**: Single binary supporting `prepare`, `train`, `eval`, `generate`, `benchmark`, and `tune`.

---

## Building

### Using Make (Recommended)

```bash
make -j$(nproc)
make test
```

### Using CMake

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

---

## Quick Start

1. **Prepare & Tokenize Dataset** (Tiny Shakespeare and Penn Treebank are included under `data/`):

```bash
./build/fet prepare --data_dir data/tiny_shakespear --vocab_size 1024
```

2. **Train the Free-Energy Transformer**:

```bash
./build/fet train --epochs 5
```

3. **Evaluate on the Test Split**:

```bash
./build/fet eval
```

4. **Generate Text**:

```bash
./build/fet generate --prompt "First Citizen" --max_tokens 50 --temperature 0.8
```

5. **Benchmark Inference Steps & Depth (1 Warmup + 5 Timed Runs)**:

```bash
./build/fet benchmark --mode steps
```

6. **Hyperparameter Search**:

```bash
./build/fet tune --trials 5 --max_batches 10
```

---

## Theoretical Formulation

Under the **Free-Energy Principle**, a hierarchical generative model minimizes variational free energy $\mathcal{F}$ by aligning top-down predictions $\mu_\ell$ with bottom-up neural activities $x_\ell$ at every layer $\ell$:

1. **Prediction & Error**: Each layer computes $\mu_\ell = f_\ell(x_\ell; W_\ell)$ and local prediction error $\varepsilon_\ell = \text{target}_\ell - \mu_\ell$.
2. **Latent State Relaxation**: Over $T$ discrete steps, latent states $x_\ell$ evolve via error-driven relaxation combined with anti-Hebbian lateral coupling $W_{\text{lat}}$:
   $$x_\ell^{(t+1)} = \text{clamp}\Big(x_\ell^{(t)} + \eta \big(\varepsilon_\ell^{(t)} + x_\ell^{(t)} W_{\text{lat}}\big),\, -c,\, c\Big)$$
3. **Local Synaptic Plasticity**: Forward weights $W_\ell$ update using strictly local pre- and post-synaptic signals ($\Delta W_\ell \propto \varepsilon_\ell^\top x_\ell$), while lateral weights update via anti-Hebbian decorrelation ($\Delta W_{\text{lat}} \propto -x_\ell^\top x_\ell$) followed by row-wise L2 normalization.

For full architectural details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Repository Structure

```text
Free-Energy-Transformers/
├── include/fet/          # C++20 headers (Tensor, FELayer, LateralCoupling, FETransformer, Tokenizer)
├── src/                  # Core implementation and unified `fet` CLI
├── tests/                # Native unit test suite
├── docs/                 # Architecture and mathematical reference
├── data/                 # Included Tiny Shakespeare and Penn Treebank corpora
├── tuning/               # Hyperparameter configuration
├── scripts/              # Convenience automation scripts
├── CMakeLists.txt
└── Makefile
```
