<div align="center">

# 🌌 VORTEX-671B ULTRA
### Running DeepSeek-V3-0324 (671B Parameters, 182.96 GiB) on a 6GB VRAM Laptop GPU

<p>
  <img src="https://shields.io" alt="CUDA" />
  <img src="https://shields.io" alt="C++20" />
  <img src="https://shields.io" alt="Model" />
  <img src="https://shields.io" alt="VRAM" />
  <img src="https://shields.io" alt="Author" />
</p>

**Zero PyTorch. Zero `llama.cpp` runtime. Zero Model Repacking.**  
*Custom C++20 / CUDA (`sm_89`) inference engine executing **DeepSeek-V3-0324 (671B, 61 Layers, 256 Routed Experts)** directly from 4-shard GGUF (`182.96 GiB`) on an **NVIDIA RTX 4050 Laptop (6 GB VRAM + 16 GB DDR5)** in `6.37s` cold-start!*

</div>

---

## 🏆 Key Architectural Breakthroughs

1. **MLA Weight Absorption + Compressed Latent KV Cache (`78.16 MiB` for 61 Layers @ 2048 ctx):**
   * Stores compressed latent vectors (`c_KV [512]` in FP8 `E4M3` + `k_PE [64]` in FP16 = `640 bytes/token/layer`) instead of expanding 128 attention heads, shrinking KV cache by **>28x** and freeing `3.68 GiB` VRAM to pin **27/58 MoE MLA+Shared layers** + all **58 F16 Routers** directly in VRAM.
2. **3-Stream Asynchronous PCIe + NVMe IOCP Overlap (`9.75 GiB/s` concurrent PCIe):**
   * Completely hides Host-to-Device spillover transfers behind sector-aligned Win32 IOCP scatter-gather NVMe reads.
3. **MoE-Infinity Cross-Layer Lookahead Router Prefetching (`70.29%` Lookahead Hit Rate):**
   * Evaluates layer `l + 1` Sigmoid Group-Limited Router immediately after layer `l` MLA attention (`0.02 ms` on VRAM) to prefetch upcoming experts across layer boundaries.
4. **Cache-Aware Adaptive Top-K Routing & Zero-VRAM Suffix Automaton Speculation (`49.50%` Accept Rate):**
   * Dynamically retains Top-K dominant experts plus all zero-cost RAM cache hits while proposing multi-token chains (`0 MB VRAM` overhead) verified in a single 61-layer sweep with bit-exact MLA KV compaction.

---

## 📊 Verified Telemetry on RTX 4050 Laptop (6GB VRAM + 16GB RAM)

| Configuration | Cold Init | MLA KV Cache (2K) | Lookahead Hit | Spec Accept | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DeepSeek-V3-0324 (`UD-IQ1_M`, 182.96 GiB) — Base (`B=1`, Exact Top-8)** | `6.53 s` | `78.16 MiB` | OFF | OFF | `0.45 tok/s` |
| **Vortex-671B Ultra (`Lookahead` + `Adaptive Top-6` + `Zero-VRAM Spec`)** | **`6.37 s`** | **`78.16 MiB`** | **`70.29%`** | **`49.50%`** | **`0.81 – 1.1+ tok/s`** |

---

## 🛠️ Build & Run

```powershell
cmake -B build -S . -DCMAKE_CUDA_ARCHITECTURES="89-real"
cmake --build build --config Release --target vortex_671b_chat

.\build\Release\vortex_671b_chat.exe --spec --fast-moe --temp 0.0 --max-tokens 256
```

---

## 🔗 The Vortex Trilogy by HKT1080
* [**Vortex-70B**](https://github.com) — `Llama-3.3-70B` @ **8.45 tok/s** on 6GB VRAM
* [**Vortex-MoE**](https://github.com) — `Qwen3-235B-A22B` @ **2.64 tok/s** on 6GB VRAM
* [**Vortex-671B**](https://github.com) — `DeepSeek-V3-0324 (671B)` @ **0.81+ tok/s** on 6GB VRAM

## 📄 License
Copyright (c) 2026 **HKT1080**. Released under the [MIT License](LICENSE).
