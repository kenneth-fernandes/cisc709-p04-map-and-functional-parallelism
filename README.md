# P04 - MAP & Functional Parallelism

**Author:** Kenneth Peter Fernandes
**Course:** CISC-709
**Date:** October 2025
**Topic:** Kernel Fusion, GPU Performance Optimization, Python-CUDA Integration

---

## Overview

This assignment explores **kernel fusion** as a performance optimization technique for GPU computing. We implement and benchmark three approaches to elementwise array transformations:

1. **CUDA Naive** - Multi-pass implementation with 3 separate kernels
2. **CUDA Fused** - Single-pass optimized kernel combining all operations
3. **JAX Auto-Fused** - XLA compiler's automatic operation fusion

The experiment demonstrates how kernel fusion reduces memory traffic by **67%** and achieves **2.16x average speedup** on a Tesla T4 GPU.

---

## Project Structure

```
P04/
├── README.md                          # This file
├── P04_Report_Map_Fusion.md          # Main comprehensive report
├── notebooks/
│   └── w4_map_fusion.ipynb           # Complete implementation notebook
├── reports/
│   ├── w4_map_fusion.md              # Alternative report format
│   └── w4_map_fusion.pdf             # PDF version of report
└── images/
    ├── Execution Time Comparison.jpeg
    ├── Fusion Speedup Scaling.jpeg
    ├── CUDA vs JAX Performance Ratio.jpeg
    └── Numerical Equivalence.png
```

---

## Key Results

### Performance Summary

| Metric | Value |
|--------|-------|
| Average Fusion Speedup | **2.16x** |
| Peak Speedup (67M elements) | **3.07x** |
| Memory Traffic Reduction | **67%** (6 ops → 2 ops per element) |
| Memory Footprint Reduction | **50%** (4 arrays → 2 arrays) |
| CUDA vs JAX Advantage | **4.91x** (average) |

### Transformation Pipeline

All implementations perform three sequential elementwise operations:

```python
# Step 1: ReLU activation
y = max(0, x)

# Step 2: Affine normalization
y = ((y - mean) / std) * scale + shift

# Step 3: Range clamping
y = clip(y, min_val, max_val)
```

### Why Fusion Works

**Naive Approach (3 kernels):**
- 3 kernel launches → overhead
- 6 global memory operations per element (3 reads + 3 writes)
- 4 arrays allocated (input + 2 temps + output)

**Fused Approach (1 kernel):**
- 1 kernel launch → minimal overhead
- 2 global memory operations per element (1 read + 1 write)
- 2 arrays allocated (input + output)
- Intermediate values stay in fast GPU registers

---

## Implementation Details

### CUDA Implementation

**Technology Stack:**
- CUDA C++ kernels compiled with nvcc
- Python ctypes interface for kernel invocation
- Shared library (.so) for dynamic loading
- Event-based GPU timing for accurate measurements

**Compilation:**
```bash
nvcc -arch=sm_75 -O3 --shared -Xcompiler -fPIC -o libmap_fused.so map_fused_lib.cu
```

**Key Kernels:**
```cuda
// Naive: Three separate kernels
__global__ void naive_nonlinear_kernel(...)   // ReLU
__global__ void naive_normalize_kernel(...)   // Normalize
__global__ void naive_clamp_kernel(...)       // Clamp

// Fused: Single combined kernel
__global__ void fused_transform_kernel(...)   // ReLU + Normalize + Clamp
```

### JAX Implementation

**Technology Stack:**
- JAX 0.8.0 with CUDA 12 support
- XLA (Accelerated Linear Algebra) compiler
- @jit decorator for automatic compilation and fusion

**Implementation:**
```python
@jit
def jax_fused_transform(x):
    x = jnp.maximum(0.0, x)                    # ReLU
    x = ((x - MEAN) / STD) * SCALE + SHIFT     # Normalize
    x = jnp.clip(x, MIN_VAL, MAX_VAL)          # Clamp
    return x
```

---

## Benchmark Results

### Performance Scaling

| Array Size | CUDA Naive (ms) | CUDA Fused (ms) | JAX Fused (ms) | Speedup |
|------------|-----------------|-----------------|----------------|---------|
| 1K         | 0.0201          | 0.0153          | 0.1482         | 1.32x   |
| 1M         | 0.1354          | 0.0605          | 0.1639         | 2.24x   |
| 16M        | 1.8040          | 0.6123          | 0.7283         | 2.95x   |
| 67M        | 6.6795          | 2.1732          | 2.4540         | 3.07x   |
| 268M       | 26.5594         | 8.7401          | 9.3927         | 3.04x   |

### Scaling Regimes

**Small Arrays (< 100K):**
- Kernel launch overhead dominates
- Variable fusion speedup (1.09x - 2.14x)
- CUDA heavily outperforms JAX (6x - 12x)

**Medium Arrays (100K - 10M):**
- Memory bandwidth becomes limiting factor
- Fusion speedup increases (1.82x → 2.41x)
- CUDA vs JAX gap narrows (7x → 1.1x)

**Large Arrays (> 10M):**
- Fully memory-bound regime
- Fusion speedup plateaus at ~3x
- CUDA and JAX performance converges (~1.1x)

---

## Running the Experiments

### Requirements

**Hardware:**
- NVIDIA GPU with CUDA support (tested on Tesla T4)
- Compute Capability ≥ 7.0 recommended

**Software:**
- Python 3.12+
- CUDA Toolkit 12.x
- JAX with CUDA support
- NumPy 2.0+
- Jupyter Notebook (for interactive execution)

### Google Colab Setup

The notebook is designed to run on Google Colab with GPU runtime:

1. Open `notebooks/w4_map_fusion.ipynb` in Google Colab
2. Set runtime: **Runtime → Change runtime type → T4 GPU**
3. Run all cells sequentially

The notebook handles all dependencies automatically:
- CUDA code compilation
- JAX installation with CUDA 12 support
- Library loading via ctypes

### Local Execution

To run locally (requires CUDA-capable GPU):

1. Install dependencies:
```bash
pip install numpy jax[cuda12] matplotlib pandas
```

2. Compile CUDA library:
```bash
nvcc -arch=sm_XX -O3 --shared -Xcompiler -fPIC -o libmap_fused.so map_fused_lib.cu
```
(Replace `sm_XX` with your GPU's compute capability, e.g., `sm_75` for Tesla T4)

3. Execute notebook cells

---

## Key Insights

### 1. Memory Bandwidth is the Bottleneck
For large arrays, the speedup approaches 3x, which aligns perfectly with the 3x reduction in memory operations (6 ops → 2 ops per element). This confirms that memory bandwidth, not compute, limits performance.

### 2. Fusion Eliminates Intermediate Storage
In the fused kernel, intermediate results (post-ReLU, post-normalize) stay in GPU registers rather than being written to slow global memory. Registers provide >100x lower latency than DRAM.

### 3. CUDA vs JAX Trade-offs
- **CUDA advantages:** Maximum performance, fine-grained control, lower overhead on small arrays
- **JAX advantages:** Automatic optimization, code simplicity, portability (CPU/GPU/TPU), competitive performance at scale

### 4. Numerical Accuracy is Preserved
All implementations pass strict numerical equivalence tests (tolerance: rtol=1e-5, atol=1e-6). Performance optimizations do not compromise accuracy.

---

## Practical Recommendations

### Use Hand-Optimized CUDA When:
- Maximum performance is critical
- Working with small to medium arrays (< 10M elements)
- Application is performance-bound rather than development-bound
- Team has CUDA expertise

### Use JAX When:
- Rapid prototyping is needed
- Portability across hardware (CPU/GPU/TPU) is required
- Working with large arrays (> 10M elements) where performance gap is minimal
- Maintainability and code readability are priorities
- Automatic differentiation is needed

---

## Visualizations

The `images/` directory contains four key plots:

1. **Execution Time Comparison** - Log-log plot showing absolute performance across all implementations
2. **Fusion Speedup Scaling** - How speedup varies with array size
3. **CUDA vs JAX Performance Ratio** - Cross-framework comparison showing convergence at scale
4. **Numerical Equivalence** - Validation of numerical accuracy across all implementations

All plots support the quantitative claims in the report.

---

## Documentation

- **Main Report:** `P04_Report_Map_Fusion.md` - Comprehensive analysis with methods, results, and discussion
- **Alternative Report:** `reports/w4_map_fusion.md` - Condensed version
- **PDF Version:** `reports/w4_map_fusion.pdf` - Print-ready format
- **Notebook:** `notebooks/w4_map_fusion.ipynb` - Full implementation with inline explanations

