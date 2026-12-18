# CUDA and Vulkan on Linux and Windows

Install the native compiler, CMake, libclang, and a matching driver/toolkit first. See [installer prerequisites](../install/INSTALL.md#prerequisites-install-explicitly). Use **CUDA on Windows with NVIDIA** and **Vulkan on Windows or Linux with AMD**. AMD does not use CUDA. Vulkan needs a compatible driver and development tools (`glslc`, Vulkan headers/loader, and SPIR-V Headers).

```sh
# Linux: choose one
sh install/install.sh --vulkan
sh install/install.sh --cuda
```

```powershell
# Windows Developer PowerShell: choose the backend for your GPU
powershell -File install/install.ps1 --cuda    # NVIDIA
powershell -File install/install.ps1 --vulkan  # AMD
```

Both commands build only the CLI by default and record the backend for future source updates. They do not download a toolkit or silently switch to CPU. For a direct text/vision-only build, use `cargo build --locked --release --no-default-features --features vision,vulkan` (or replace `vision,vulkan` with `vision,cuda`). The release workflow currently packages CPU and Vulkan variants for Linux/Windows, not CUDA; source CUDA builds need matching runtime libraries at execution time. On Windows, leave the installed CUDA Toolkit's `bin` directory on `PATH` so the executable can find its CUDA runtime and cuBLAS DLLs. To target a known GPU architecture, set `CMAKE_CUDA_ARCHITECTURES` before building (for example, `86` for an SM86 GPU); otherwise keep the vendored backend's default selection.

Run `lma s` to start an idle server and load models on request, or use `lma s NAME -g all` to preload an installed model and request GPU offload. Verify device, layer placement, and buffers in the native load logs. GPU requests do not silently retry on CPU; `-g cpu` is an explicit CPU selection, and `-mk mmap` opts into a warned CPU retry.

## What's shared

Prefix/KV reuse, cancellation checkpoints, and the verified speculative decoding logic are shared with Metal. The MoE expert-slot graph and learned routing history are also shared; CUDA and Vulkan still use generic synchronous expert uploads, not Metal's borrowed-buffer batched blits. Larger local expert-prefill chunks can still use the mmap CPU path; see [expert-cache restrictions](expert-cache.md#restrictions-and-memory). Vulkan accelerates llama.cpp text/vision, not Candle image generation or Candle speech. Metal-specific kernels are not ported by enabling another backend.

## Validation

The [portability workflow](../.github/workflows/gpu-backends.yml) checks Linux/Windows Vulkan compilation, Linux software Vulkan correctness with explicitly selected Mesa lavapipe, and opt-in hosted CUDA compilation. A manually selected self-hosted runner can execute the model-free MoE graph matrix and tiny-model prefix reuse, cancellation, and speculative decoding tests on a real device. Use a Windows CUDA runner for NVIDIA and a Vulkan runner provisioned with an AMD GPU to validate the AMD path. Software Vulkan is not a physical-GPU test, and neither compilation nor graph conformance measures inference speed.

To run on a provisioned machine with Python 3.9+, Ninja, CMake/CTest 3.21+ (and a CMake version supporting the chosen CUDA architecture), and the native toolkit/driver:

```sh
python -B tests/gpu_backend_check.py --backend Vulkan --build-dir target/native-vulkan --runtime
python -B tests/gpu_backend_check.py --backend CUDA --build-dir target/native-cuda --runtime
```

Omit `--runtime` for compilation only. CUDA runtime tests default to the CMake `native` architecture; pass `--cuda-arch` to override it or to compile for a known architecture without GPU probing. Use a separate build directory per backend/configuration. Runtime mode requires all 15 normal cases to execute and pass; 15 Metal-only fusion-off controls must explicitly skip. A missing device cannot pass the matrix. No model downloads or resident server changes are needed.
