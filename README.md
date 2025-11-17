
# Distributed Vision Transformer & ResNet Training with PyTorch DDP + GPU Profiling

This project implements **Distributed Data Parallel (DDP)** training for both **Vision Transformer (ViT)** and **ResNet-18** models on CIFAR‑10, with full GPU throughput benchmarking and PyTorch profiler integration.

It includes:
- Multi-GPU training with DDP (NCCL backend)
- Strong CIFAR‑10 augmentations
- Transformer optimization tricks
- Full profiling using PyTorch Profiler + TensorBoard
- Images/sec benchmarking across 1 / 2 / 3 GPUs
- Both ViT and ResNet models
- Clean modular project structure

---

## Project Structure

```
project/
│── models/
│   ├── vit_custom.py
│   └── resnet18.py
│── train.py
│── utils/
│   ├── data.py
│   ├── profiling.py
│   ├── metrics.py
│── profiler_logs/
│── README.md
```

---

# Accuracy Improvement Journey (0.27 → 0.77)

Below are **all steps** taken to improve CIFAR‑10 accuracy from **27% → 77%**, along with failed attempts and fixes.

### ✔ Transformer fixes & optimizations
1. **Switched optimizer from SGD → AdamW**  
2. **Added gradient clipping**  
3. **Enabled DistributedDataParallel (DDP)**  
4. **Used DistributedSampler**  
5. **Increased LR: 3e‑5 → 1e‑4 → 2e‑4**  
6. **Reduced batch size: 256 → 128**  
7. **Called `sampler.set_epoch(epoch)`**  
8. **Correct CIFAR‑10 normalization**  
9. **Added LR StepLR scheduler**  
10. **Fixed validation loss division bug**  
11. **Disabled shuffling for test loader**  
12. **Added CIFAR augmentations → accuracy jumped to ~0.66**

---

### ❌ Failed / unstable experiments
13. **Cosine + warmup LR scheduler** — dropped accuracy to 0.30  
14. **scheduler.step() per batch** — accuracy collapsed to 0.21  
15. **patch_size = 2 ViT** → loss NaN, accuracy 0.10  

---

### ✔ Fixing patch_size=2 instability  
16. Lowered model size:  
   - hidden_dim = 192  
   - heads = 3  
   - dropout = 0.1  
   - attention_dropout = 0.1  
17. Lowered label smoothing → 0.05  
18. Increased epochs → 40  
19. Increased LR → 2e‑4  
**Accuracy recovered to ~0.44**

---

### ✔ Final improvements  
20. **More epochs (40)** → accuracy climbed to **0.77**  
21. **Added timing + images/sec throughput**  
22. **Added PyTorch profiler** to analyze:  
   - GPU kernel hotspots  
   - NCCL communication %  
   - CPU vs GPU execution  
   - Memory usage   

---

# Benchmark Results (Vision Transformer)

### Accuracy (ViT)
| Epoch | Loss | Accuracy |
|-------|------|----------|
| 40 | ~0.83 | **0.77** |

### GPU Memory
- ~1.3–1.9 GB per GPU

---

## Throughput Scaling (ViT)

### 1 GPU
```
Epoch 0: 995 images/sec, ~50.2s/epoch
Epoch 1: 1005 images/sec, ~49.7s/epoch
```

### 2 GPUs
```
Epoch 0: 1754 images/sec, ~28.4s
Epoch 1: 1965 images/sec, ~25.4s
```

### 3 GPUs
```
Epoch 0: 2726 images/sec, ~18.3s
Epoch 1: 2888 images/sec, ~17.3s
```

### Scaling Observations
- Speedup is nearly linear:  
  **1 GPU → 2 GPUs = 1.97×**  
  **1 GPU → 3 GPUs = 2.8×**  
- NCCL comm cost < **0.1%** (from profiler)  
- Main bottlenecks: **MHA + GEMM kernels**

---

# ResNet18 Benchmark Results

### Accuracy
```
{'epoch_num': 4, 'loss': 1.1167, 'accuracy': 0.6604}
```

### GPU Memory
- ~855 MB per GPU (much smaller than ViT)

---

### Throughput

#### 1 GPU
```
Epoch 0: 1189 images/sec, 42.0s/epoch
Epoch 1: 1208 images/sec, 41.3s/epoch
```

#### 3 GPUs
```
Epoch 0: 3231 images/sec, 15.4s/epoch
Epoch 1: 3428 images/sec, 14.5s/epoch
```

### Observations
- Excellent scaling with 3× speedup on 3 GPUs  
- Faster per-GPU throughput than ViT  
- Much lower memory footprint  
- Ideal baseline model for comparison

---

# Profiling Summary

Used **PyTorch Profiler + TensorBoard**:

```
tensorboard --logdir=./profiler_logs
```

Key findings:
- Step time ≈ **150 ms** per iteration  
- CUDA kernels ≈ **34%** of total time  
- CPU time ≈ **22%**  
- NCCL communication ≈ **0.1%**  
- Major GPU hotspots:
  - Multi-Head Attention  
  - Linear/GEMM ops  
- Peak mem per GPU: **~1.3 GB** → model is compute-bound  

---

# How to Run

### Single GPU
```
python train.py
```

### Multi‑GPU (recommended)
```
torchrun --nproc_per_node=3 train.py
```

---

# Final Results Summary

| Model | Best Accuracy | GPU Memory | 3‑GPU Throughput |
|-------|----------------|------------|------------------|
| **Vision Transformer** | **0.77** | ~1.9 GB | ~2800 images/sec |
| **ResNet‑18** | **0.66** | ~855 MB | ~3400 images/sec |

---

# Skills Demonstrated

- Multi‑GPU training using **DDP + NCCL**
- Implementing and debugging **Vision Transformers**
- Strong **data augmentation** techniques
- LR schedulers, gradient clipping, label smoothing
- Benchmarking + images/sec throughput measurement
- **PyTorch Profiler**, Chrome Trace Viewer, TensorBoard
- Real-world scaling analysis on 1–3 GPUs
- Model optimization, training stability fixes
- Modular project structuring

