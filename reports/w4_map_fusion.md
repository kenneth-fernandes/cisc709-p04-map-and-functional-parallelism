# P04 - Map Fusion Performance Analysis Report

**Author:** Kenneth Peter Fernandes  
**Date:** October 2025  
**Course:** CISC-709  
**Platform:** Google Colab with Tesla T4 GPU  

---

## Summary

This report presents a comprehensive performance analysis of kernel fusion techniques for GPU-accelerated elementwise transformations. We compare three implementations: a naive multi-kernel CUDA approach, an optimized fused CUDA kernel, and JAX with automatic XLA fusion. Results demonstrate that kernel fusion achieves **2.16x average speedup** and reduces memory traffic by **67%**, while hand-optimized CUDA outperforms JAX by approximately **4.91x on average**.

---

## 1. Goals

The primary objectives of this experiment were to:

1. **Quantify the performance impact of kernel fusion** by comparing multi-pass vs. single-pass GPU implementations
2. **Measure memory traffic reduction** from eliminating intermediate array allocations
3. **Compare hand-optimized CUDA kernels** with JAX's automatic XLA-based fusion
4. **Validate numerical equivalence** across all implementations
5. **Demonstrate Python-CUDA integration** using ctypes for direct kernel invocation

---

## 2. Methods

### 2.1 Experimental Setup

**Hardware Environment:**
- GPU: Tesla T4 (Compute Capability 7.5)
- Memory: 15.36 GB GDDR6
- Architecture: 40 multiprocessors, 32 CUDA cores each
- CUDA Version: 12.6

**Software Stack:**
- Python 3.12.12
- CUDA compilation: nvcc with -O3 optimization
- JAX 0.8.0 with CUDA 12 support
- NumPy 2.0.2 for array operations

### 2.2 Transformation Pipeline

All implementations perform the following elementwise operations:

1. **ReLU Activation:** `y = max(0, x)`
2. **Affine Normalization:** `y = ((x - μ) / σ) × scale + shift`
3. **Range Clamping:** `y = clip(y, min, max)`

**Parameters Used:**
- Mean (μ) = 0.0, Standard deviation (σ) = 1.0
- Scale = 2.0, Shift = 0.5
- Clamp range: [-5.0, 5.0]

### 2.3 Implementation Approaches

#### CUDA Naive (Multi-Pass)
- **Architecture:** 3 sequential kernel launches
- **Memory footprint:** 4 arrays (input + 2 temps + output)
- **Memory operations per element:** 6 (3 reads + 3 writes)
- **Kernel launches:** 3

```cuda
// Kernel sequence:
naive_nonlinear_kernel()   // ReLU
naive_normalize_kernel()   // Normalize
naive_clamp_kernel()       // Clamp
```

#### CUDA Fused (Single-Pass)
- **Architecture:** 1 unified kernel
- **Memory footprint:** 2 arrays (input + output)
- **Memory operations per element:** 2 (1 read + 1 write)
- **Kernel launches:** 1

```cuda
// Single fused kernel:
fused_transform_kernel()   // ReLU + Normalize + Clamp
```

#### JAX Auto-Fused
- **Architecture:** JIT compilation with XLA optimization
- **Fusion:** Automatic elementwise operation fusion
- **Backend:** XLA GPU compiler

```python
@jit
def jax_fused_transform(x):
    x = jnp.maximum(0.0, x)
    x = ((x - MEAN) / STD) * SCALE + SHIFT
    x = jnp.clip(x, MIN_VAL, MAX_VAL)
    return x
```

### 2.4 Benchmark Protocol

**Test Sizes:** 2^10 to 2^28 elements (1,024 to 268,435,456)
**Iterations per size:** 10 (averaged for statistical stability)
**Input distribution:** Normal distribution, σ=10
**Timing mechanism:** CUDA event-based timing for GPU measurements
**Warmup:** 10 iterations for JAX to exclude JIT compilation overhead

---

## 3. Results

### 3.1 Performance Comparison

| Size       | Elements     | Naive (ms) | Fused (ms) | JAX (ms) | Fusion Speedup | CUDA vs JAX |
|------------|--------------|------------|------------|----------|----------------|-------------|
| 1.0K       | 1,024        | 0.0201     | 0.0153     | 0.1482   | 1.32x          | 9.71x       |
| 2.0K       | 2,048        | 0.0250     | 0.0117     | 0.1382   | 2.14x          | 11.85x      |
| 4.1K       | 4,096        | 0.0207     | 0.0134     | 0.1102   | 1.54x          | 8.24x       |
| 8.2K       | 8,192        | 0.0229     | 0.0143     | 0.1124   | 1.59x          | 7.84x       |
| 16.4K      | 16,384       | 0.0195     | 0.0103     | 0.1176   | 1.90x          | 11.41x      |
| 32.8K      | 32,768       | 0.0186     | 0.0171     | 0.1127   | 1.09x          | 6.61x       |
| 65.5K      | 65,536       | 0.0226     | 0.0169     | 0.1141   | 1.34x          | 6.76x       |
| 131.1K     | 131,072      | 0.0285     | 0.0156     | 0.1099   | 1.82x          | 7.04x       |
| 262.1K     | 262,144      | 0.0391     | 0.0198     | 0.1205   | 1.97x          | 6.08x       |
| 524.3K     | 524,288      | 0.0629     | 0.0323     | 0.1625   | 1.95x          | 5.03x       |
| 1.0M       | 1,048,576    | 0.1354     | 0.0605     | 0.1639   | 2.24x          | 2.71x       |
| 2.1M       | 2,097,152    | 0.2566     | 0.1112     | 0.2120   | 2.31x          | 1.91x       |
| 4.2M       | 4,194,304    | 0.4921     | 0.2075     | 0.2788   | 2.37x          | 1.34x       |
| 8.4M       | 8,388,608    | 0.9462     | 0.3919     | 0.4445   | 2.41x          | 1.13x       |
| 16.8M      | 16,777,216   | 1.8040     | 0.6123     | 0.7283   | 2.95x          | 1.19x       |
| 33.6M      | 33,554,432   | 3.2577     | 1.0872     | 1.3098   | 3.00x          | 1.20x       |
| 67.1M      | 67,108,864   | 6.6795     | 2.1732     | 2.4540   | 3.07x          | 1.13x       |
| 134.2M     | 134,217,728  | 13.3223    | 4.3757     | 4.8529   | 3.04x          | 1.11x       |
| 268.4M     | 268,435,456  | 26.5594    | 8.7401     | 9.3927   | 3.04x          | 1.07x       |

### 3.2 Key Performance Metrics

**CUDA Kernel Fusion Benefits:**
- Average speedup: **2.16x**
- Maximum speedup: **3.07x** (at 67M elements)
- Minimum speedup: **1.09x** (at 32K elements)
- Memory traffic reduction: **67%** (6 ops → 2 ops per element)
- Kernel launch reduction: **67%** (3 launches → 1 launch)

**Memory Efficiency (at 268M elements):**
- Naive implementation: 4.00 GB (4 arrays)
- Fused implementation: 2.00 GB (2 arrays)
- Memory saved: **2.00 GB (50% reduction)**

**CUDA vs JAX Comparison:**
- Average ratio (JAX time / CUDA fused time): **4.91x**
- CUDA maintains performance advantage across all sizes
- Gap narrows at larger problem sizes (9.71x at 1K → 1.07x at 268M)

### 3.3 Scaling Behavior

**Small Arrays (< 100K elements):**
- Kernel launch overhead dominates
- Fusion speedup varies (1.09x - 2.14x)
- JAX significantly slower due to framework overhead (6.61x - 11.85x slower)

**Medium Arrays (100K - 10M elements):**
- Memory bandwidth becomes limiting factor
- Fusion speedup increases steadily (1.82x → 2.41x)
- JAX performance gap narrows (7.04x → 1.13x)

**Large Arrays (> 10M elements):**
- Memory-bound regime fully established
- Fusion speedup plateaus at ~3x
- CUDA vs JAX converges (1.07x - 1.20x)

### 3.4 Numerical Validation

All implementations passed numerical equivalence tests across all input sizes:

- **Tolerance:** rtol=1e-5, atol=1e-6
- **Maximum difference:** < 1e-6 for all test cases
- **CUDA Naive vs Fused:** Exact match (floating-point identical)
- **CUDA Fused vs JAX:** Max difference ~1e-7 (within tolerance)

This confirms that performance optimizations do not compromise numerical accuracy.

---

## 4. Discussion

### 4.1 Why Kernel Fusion Improves Performance

**Memory Bandwidth Reduction:**
The naive approach requires 6 global memory operations per element (3 loads + 3 writes), while fusion reduces this to 2 (1 load + 1 write). On memory-bound workloads, this directly translates to speedup.

**Kernel Launch Overhead Elimination:**
Each CUDA kernel launch incurs ~5-10 μs overhead for scheduling and parameter passing. Fusion eliminates 2 out of 3 launches, saving significant time on small arrays.

**Register-Based Intermediate Storage:**
In the fused kernel, intermediate values (post-ReLU, post-normalize) stay in GPU registers rather than being written to slow global memory. Registers provide >100x lower latency than DRAM.

### 4.2 CUDA vs JAX Performance Analysis

**Small Arrays (< 1M elements):**
CUDA dominates due to:
- Lower framework overhead (direct ctypes calls vs JAX dispatcher)
- Fine-grained control over kernel launch configuration
- No Python runtime involvement in hot path

**Large Arrays (> 10M elements):**
Performance gap narrows because:
- Memory bandwidth becomes the bottleneck for both approaches
- XLA's kernel generation produces efficient code comparable to hand-written CUDA
- Framework overhead amortizes over longer-running kernels

**Trade-offs:**
- **CUDA:** Maximum performance, requires manual optimization, platform-specific
- **JAX:** Automatic fusion, portable (CPU/GPU/TPU), simpler code, competitive performance at scale

### 4.3 Memory Traffic Analysis

**Theoretical Memory Traffic:**

| Implementation | Reads/Element | Writes/Element | Total Ops | Traffic (268M) |
|----------------|---------------|----------------|-----------|----------------|
| Naive          | 3             | 3              | 6         | 6.00 GB        |
| Fused          | 1             | 1              | 2         | 2.00 GB        |
| Reduction      | -             | -              | **67%**   | **4.00 GB**    |

This reduction explains why speedup approaches 3x for large arrays: we're transferring 3x less data through the memory subsystem.

### 4.4 Limitations and Caveats

1. **Single GPU architecture tested:** Results specific to Tesla T4; different GPUs may show different behavior
2. **Simple computation pattern:** More complex fusion scenarios (reductions, scans) may show different speedups
3. **No multi-GPU analysis:** Scaling behavior across multiple GPUs not examined
4. **JAX JIT compilation overhead excluded:** First-run time not measured (would heavily favor CUDA)

---

## 5. Conclusions

This study demonstrates clear quantitative benefits of kernel fusion for GPU-accelerated elementwise transformations:

1. **Fusion delivers consistent speedup:** Averaging 2.16x with peak performance of 3.07x on large arrays

2. **Memory efficiency matters:** 67% reduction in memory traffic directly translates to performance gains in memory-bound workloads

3. **Hand-optimized CUDA outperforms JAX:** 4.91x average advantage, though gap narrows to ~1.1x on large workloads

4. **JAX provides competitive performance with better developer experience:** For large-scale production workloads, JAX's automatic fusion may offer the best performance/maintainability trade-off

5. **Numerical accuracy is preserved:** All implementations produce equivalent results within floating-point tolerance

### Practical Recommendations

**Use hand-optimized CUDA when:**
- Maximum performance is critical
- Working with small to medium arrays (< 10M elements)
- Application is performance-bound rather than development-bound
- Team has CUDA expertise

**Use JAX when:**
- Rapid prototyping is needed
- Portability across hardware (CPU/GPU/TPU) is required
- Working with large arrays (> 10M elements) where performance gap is minimal
- Maintainability and readability are priorities
- Automatic differentiation is needed (not explored here but major JAX advantage)

---

## 6. Supporting Visualizations

### Figure 1: Execution Time Comparison

![Execution Time Comparison](../images/Execution%20Time%20Comparison.jpeg)

The log-log plot of execution times shows clear separation between approaches:
- CUDA Fused consistently outperforms both Naive and JAX
- All implementations show linear scaling in log-log space (memory bandwidth-bound)
- JAX performance approaches CUDA at large problem sizes

### Figure 2: Fusion Speedup Scaling

![Fusion Speedup Scaling](../images/Fusion%20Speedup%20Scaling.jpeg)

The fusion speedup plot reveals:
- Speedup increases from ~1.5x to ~3x as array size grows
- Performance gain plateaus around 16M elements
- Minimum speedup (1.09x) occurs at 32K elements due to launch overhead

### Figure 3: CUDA vs JAX Performance Ratio

![CUDA vs JAX Performance Ratio](../images/CUDA%20vs%20JAX%20Performance%20Ratio.jpeg)

The cross-framework comparison shows:
- CUDA advantage decreases exponentially with problem size
- Crossover point approaches 1.0x for arrays > 100M elements
- Small arrays favor CUDA by up to 11.85x

### Figure 4: Numerical Equivalence

![Numerical Equivalence](../images/Numerical%20Equivalence.png)

The numerical validation plot demonstrates:
- Maximum differences remain constant ~1e-7 across all sizes
- No accumulation of floating-point errors
- Both CUDA and JAX maintain numerical stability

---

## Appendix: Reproducibility

**Complete source code:** `/notebooks/w4_map_fusion.ipynb`  
**Compilation command:** `nvcc -arch=sm_75 -O3 --shared -Xcompiler -fPIC -o libmap_fused.so map_fused_lib.cu`  
**Random seed:** 42 (for deterministic input generation)  
**Tolerance parameters:** rtol=1e-5, atol=1e-6  

All experiments are fully reproducible on Google Colab with T4 GPU runtime.
