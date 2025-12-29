# CLI Inference Usage Guide

## Quick Start

```bash
# Recommended for L4 (22GB VRAM)
uv run src/cli_inference.py --input assets/test_images/1.png --quantize --vae_cpu

# For 24GB+ VRAM (e.g., RTX 3090/4090)
uv run src/cli_inference.py --input assets/test_images/1.png --quantize

# For 10-12GB VRAM (without quantization)
uv run src/cli_inference.py --input assets/test_images/1.png --low_vram
```

## Command Line Options

| Option | Description |
|--------|-------------|
| `--quantize` | Enable 4-bit quantization (recommended) |
| `--vae_cpu` | Run VAE on CPU to save VRAM |
| `--low_vram` | Enable CPU offload (**incompatible with --quantize**) |
| `--input` | Input image path (required) |
| `--output` | Output directory (default: `output_layers`) |
| `--layers` | Number of layers (default: 3) |
| `--steps` | Inference steps (default: 20) |
| `--seed` | Random seed |

## Important Notes

### 1. `--quantize` and `--low_vram` are incompatible
- `--quantize` uses fixed `device_map` for bitsandbytes
- `--low_vram` uses `enable_sequential_cpu_offload()` which conflicts with device_map
- **Use `--quantize --vae_cpu` instead** for low VRAM with quantization

### 2. Why L4 (22GB) still needs `--vae_cpu`?
- Text Encoder + Transformer (quantized): ~5-6GB
- VAE (not quantized): ~1-2GB  
- **Intermediate activations during inference: ~10-15GB**
- VAE decode's `conv3d` operations require extra memory

### 3. `--vae_cpu` trade-off
- VAE runs on CPU with float32 (slower but saves VRAM)
- Data is automatically converted between GPU (bf16) and CPU (fp32)
- Inference time may increase from 2-3 min to 5-8 min

### 4. Slow model loading
- Model loading is slow due to large model size (~20GB+)
- For frequent inference, use Gradio web service (`app.py`) to keep models in memory
- HF cache is stored in `/content/hf_cache` to avoid re-downloading

## VRAM Requirements

| Configuration | VRAM Needed |
|--------------|-------------|
| `--quantize --vae_cpu` | ~8-10GB |
| `--quantize` | ~16-20GB |
| `--low_vram` | ~10-12GB |
| No options | 24GB+ |

