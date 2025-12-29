import os
import argparse
import sys

# ============================================================================
# [CRITICAL] Environment Configuration
# ============================================================================
os.environ["HF_HOME"] = "/content/hf_cache"
os.makedirs(os.environ["HF_HOME"], exist_ok=True)
print(f">>> [System] Model cache path set to: {os.environ['HF_HOME']}")

# Imports
import torch
import numpy as np
from PIL import Image
from diffusers.models import model_loading_utils

# ============================================================================
# Command Line Arguments
# ============================================================================
parser = argparse.ArgumentParser(description="Qwen-Image-Layered CLI Inference (L4 BF16 Edition)")

parser.add_argument("--low_vram", action="store_true", help="Enable sequential CPU offload (incompatible with --quantize)")
parser.add_argument("--quantize", action="store_true", help="Enable 4-bit quantization (Recommended)")
parser.add_argument("--vae_cpu", action="store_true", help="Run VAE on CPU to save VRAM (use with --quantize)")
parser.add_argument("--input", type=str, required=True, help="Path to input image file")
parser.add_argument("--output", type=str, default="output_layers", help="Directory to save output layers")
parser.add_argument("--prompt", type=str, default="", help="Text prompt")
parser.add_argument("--neg_prompt", type=str, default=" ", help="Negative prompt")
parser.add_argument("--layers", type=int, default=3, help="Number of layers")
parser.add_argument("--steps", type=int, default=30, help="Inference steps")
parser.add_argument("--guidance", type=float, default=4.0, help="Guidance scale")
parser.add_argument("--seed", type=int, default=None, help="Random seed")

args = parser.parse_args()

# ============================================================================
# Constants & Config (Pure BFloat16 for L4)
# ============================================================================
MODEL_ID = "Qwen/Qwen-Image-Layered"
DTYPE = torch.bfloat16  # L4 原生支持 BF16，全链路统一

# ============================================================================
# GPU Detection
# ============================================================================
def detect_gpu_configuration():
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0: return {"target_device": "cpu", "main_device": "cpu", "device_map_strategy": None}
    
    print(f">>> [System] Detected {num_gpus} GPU(s) (Optimized for L4)")
    target_device = torch.device("cuda:0")
    
    if num_gpus == 1:
        return {"num_gpus": 1, "target_device": target_device, "text_encoder_device": torch.device("cuda:0"), "vae_device": torch.device("cuda:0"), "main_device": "cuda:0", "device_map_strategy": "single"}
    else:
        # 多卡逻辑保留
        return {"num_gpus": num_gpus, "target_device": target_device, "text_encoder_device": None, "vae_device": None, "main_device": "cuda:0", "device_map_strategy": "multi"}

gpu_config = detect_gpu_configuration()
TARGET_DEVICE = gpu_config["target_device"]
TEXT_ENCODER_DEVICE = gpu_config.get("text_encoder_device")
VAE_DEVICE = gpu_config.get("vae_device")
MAIN_DEVICE = gpu_config["main_device"]
NUM_GPUS = gpu_config.get("num_gpus", 0)
DEVICE_MAP_STRATEGY = gpu_config["device_map_strategy"]

# ============================================================================
# Initialization Patch
# ============================================================================
def no_op(*args, **kwargs): return
model_loading_utils._caching_allocator_warmup = no_op

# Imports
from diffusers import (
    QwenImageLayeredPipeline, QwenImageTransformer2DModel,
    AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler
)
from transformers import (
    AutoTokenizer, Qwen2_5_VLForConditionalGeneration,
    Qwen2VLProcessor, BitsAndBytesConfig as TransformersBitsAndBytesConfig
)
from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig

# ============================================================================
# Quantization Configuration (Pure BF16)
# ============================================================================
def create_quantization_configs():
    if args.quantize:
        print(f">>> [System] Enabling 4-bit Quantization (Compute Dtype: {DTYPE})")
        te_bnb = TransformersBitsAndBytesConfig(
            load_in_4bit=True, 
            bnb_4bit_quant_type="nf4", 
            bnb_4bit_compute_dtype=DTYPE 
        )
        tr_bnb = DiffusersBitsAndBytesConfig(
            load_in_4bit=True, 
            bnb_4bit_quant_type="nf4", 
            bnb_4bit_compute_dtype=DTYPE,
            llm_int8_skip_modules=["transformer_blocks.0.img_mod"]
        )
        return te_bnb, tr_bnb
    return None, None

te_bnb_config, tr_bnb_config = create_quantization_configs()

# ============================================================================
# Model Loading
# ============================================================================
def get_max_memory_map():
    if NUM_GPUS == 0: return None
    mm = {}
    for i in range(NUM_GPUS):
        mm[i] = f"{int(torch.cuda.get_device_properties(i).total_memory / 1024**3 * 0.9)}GiB"
    return mm

print(">>> [Step 1/3] Loading Models...")

# 1. Text Encoder (BF16)
print("    Loading Text Encoder...")
if DEVICE_MAP_STRATEGY == "multi":
    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, subfolder="text_encoder", quantization_config=te_bnb_config,
        torch_dtype=DTYPE, device_map="auto", max_memory=get_max_memory_map()
    )
    TEXT_ENCODER_DEVICE = next(text_encoder.parameters()).device
else:
    text_encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, subfolder="text_encoder", quantization_config=te_bnb_config,
        torch_dtype=DTYPE, device_map={"": TEXT_ENCODER_DEVICE}
    )

# 2. Transformer (BF16)
print("    Loading Transformer...")
transformer_device_map = "auto"
if args.quantize and NUM_GPUS == 1:
    transformer_device_map = {"": 0} 

if DEVICE_MAP_STRATEGY == "multi":
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_ID, subfolder="transformer", quantization_config=tr_bnb_config,
        torch_dtype=DTYPE, device_map="auto", max_memory=get_max_memory_map()
    )
else:
    transformer = QwenImageTransformer2DModel.from_pretrained(
        MODEL_ID, subfolder="transformer", quantization_config=tr_bnb_config,
        torch_dtype=DTYPE, 
        device_map=transformer_device_map 
    )

# 3. VAE
if args.vae_cpu:
    print("    Loading VAE (CPU mode - float32)...")
    vae = AutoencoderKLQwenImage.from_pretrained(
        MODEL_ID, subfolder="vae", 
        torch_dtype=torch.float32  # CPU 上用 float32 更稳定
    )
    VAE_DEVICE = torch.device("cpu")
    print("    [VAE CPU Mode] VAE loaded to CPU to save VRAM")
elif DEVICE_MAP_STRATEGY == "multi":
    print(f"    Loading VAE ({DTYPE})...")
    vae = AutoencoderKLQwenImage.from_pretrained(
        MODEL_ID, subfolder="vae", 
        torch_dtype=DTYPE,
        device_map="auto", max_memory=get_max_memory_map()
    )
    VAE_DEVICE = next(vae.parameters()).device
else:
    print(f"    Loading VAE ({DTYPE})...")
    vae = AutoencoderKLQwenImage.from_pretrained(
        MODEL_ID, subfolder="vae", 
        torch_dtype=DTYPE
    ).to(VAE_DEVICE)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, subfolder="tokenizer")
scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(MODEL_ID, subfolder="scheduler")
processor = Qwen2VLProcessor.from_pretrained(MODEL_ID, subfolder="processor")

# ============================================================================
# Patches (Simplified for L4/BF16)
# ============================================================================
print(">>> [Step 2/3] Applying Patches...")

def move_to_target(data, target=TARGET_DEVICE, dtype=None):
    if torch.is_tensor(data):
        if data.device != target:
            data = data.to(target)
        if dtype is not None and data.dtype != dtype:
            # Skip integer types
            if not data.dtype in [torch.int64, torch.int32]:
                data = data.to(dtype)
        return data
    if isinstance(data, dict): return {k: move_to_target(v, target, dtype) for k, v in data.items()}
    if isinstance(data, (list, tuple)): return type(data)(move_to_target(i, target, dtype) for i in data)
    return data

# --- Patch 1: VAE Encode ---
# 如果 VAE 在 CPU 上，需要将输入移到 CPU
if args.vae_cpu:
    vae._orig_encode = vae.encode
    def patched_vae_encode(x, *args, **kwargs):
        if torch.is_tensor(x) and x.device.type != "cpu":
            x = x.to("cpu", dtype=torch.float32)
        return vae._orig_encode(x, *args, **kwargs)
    vae.encode = patched_vae_encode
    print("    [VAE CPU Mode] VAE encode/decode patches applied")

# --- Patch 2: VAE Decode ---
# 保留 NaN 修复和显存管理，支持 CPU VAE
vae._orig_decode = vae.decode
def patched_vae_decode(z, *args, **kwargs):
    vae_dev = next(vae.parameters()).device
    
    # 如果 VAE 在 CPU 上，将输入移到 CPU 并转为 float32
    if vae_dev.type == "cpu":
        if torch.is_tensor(z) and z.device.type != "cpu":
            z = z.to("cpu", dtype=torch.float32)
    
    # 显存管理：L4 显存较大(24G)，但模型也大，保留此逻辑以防万一
    te_moved = False
    if NUM_GPUS > 1 and TEXT_ENCODER_DEVICE.type == "cuda" and vae_dev == TEXT_ENCODER_DEVICE:
        text_encoder.to("cpu")
        torch.cuda.empty_cache()
        te_moved = True
        
    try:
        res = vae._orig_decode(z, *args, **kwargs)
    finally:
        if te_moved: text_encoder.to(TEXT_ENCODER_DEVICE)
        
    # NaN Fix (BF16 VAE 有时会产生 NaN，保留此检查很安全)
    if isinstance(res, tuple):
        res = tuple(torch.nan_to_num(r, nan=0.0) if torch.is_tensor(r) else r for r in res)
    elif torch.is_tensor(res):
        res = torch.nan_to_num(res, nan=0.0)
    return res
vae.decode = patched_vae_decode

# --- Patch 3: Transformer Forward ---
transformer._orig_fwd = transformer.forward
def patched_forward(hidden_states, *args, **kwargs):
    # 统一转为 BF16，确保万无一失
    hidden_states = move_to_target(hidden_states, dtype=DTYPE)
    args = tuple(move_to_target(a, dtype=DTYPE) for a in args)
    kwargs = move_to_target(kwargs, dtype=DTYPE)
    
    if "timestep" in kwargs and kwargs["timestep"] is not None:
        kwargs["timestep"] = kwargs["timestep"].to(TARGET_DEVICE)
    
    out = transformer._orig_fwd(hidden_states, *args, **kwargs)
    if isinstance(out, tuple): return (out[0],) + out[1:]
    if hasattr(out, "sample"): return out
    return out
transformer.forward = patched_forward

# --- Patch 4: Scheduler Step ---
scheduler._orig_step = scheduler.step
def patched_step(model_output, timestep, sample, *args, **kwargs):
    target_dtype = model_output.dtype
    model_output = move_to_target(model_output)
    timestep = move_to_target(timestep)
    sample = move_to_target(sample, dtype=target_dtype)
    if hasattr(scheduler, 'sigmas') and scheduler.sigmas is not None: 
        scheduler.sigmas = move_to_target(scheduler.sigmas, dtype=target_dtype)
    res = scheduler._orig_step(model_output, timestep, sample, *args, **kwargs)
    return tuple(move_to_target(r) for r in res) if isinstance(res, tuple) else move_to_target(res)
scheduler.step = patched_step

# --- Patch 5: torch.cat ---
_orig_cat = torch.cat
def patched_cat(tensors, dim=0, **kwargs):
    if tensors and len(tensors) > 0:
        devs = {t.device for t in tensors if torch.is_tensor(t)}
        dtypes = {t.dtype for t in tensors if torch.is_tensor(t)}
        if len(devs) > 1 or len(dtypes) > 1:
            target_t = tensors[0]
            tensors = [t.to(target_t.device, dtype=target_t.dtype) if torch.is_tensor(t) else t for t in tensors]
    return _orig_cat(tensors, dim=dim, **kwargs)
torch.cat = patched_cat

# ============================================================================
# Pipeline
# ============================================================================
pipeline = QwenImageLayeredPipeline(
    tokenizer=tokenizer, text_encoder=text_encoder, transformer=transformer,
    vae=vae, scheduler=scheduler, processor=processor
)

# Enable CPU offload if --low_vram is set (incompatible with --quantize)
if args.low_vram:
    if args.quantize:
        print(">>> [Warning] --low_vram is incompatible with --quantize (device_map conflict)")
        print(">>> [Tip] Use --quantize --vae_cpu instead for low VRAM with quantization")
    else:
        print(">>> [System] Enabling Sequential CPU Offload for low VRAM mode...")
        pipeline.enable_sequential_cpu_offload()
        torch.cuda.empty_cache()

# ============================================================================
# Main Execution
# ============================================================================
def main():
    print(f"\n>>> [Step 3/3] Starting Inference")
    print(f"    Input: {args.input}")
    print(f"    Mode: {DTYPE} (L4 Optimized)")
    
    if not os.path.exists(args.input):
        print(f"Error: Input file '{args.input}' not found.")
        return

    try:
        pil_image = Image.open(args.input).convert("RGBA")
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    if args.seed is None:
        import random
        seed = random.randint(0, 2**32 - 1)
    else:
        seed = args.seed
    print(f"    Seed: {seed}")

    inputs = {
        "image": pil_image,
        "generator": torch.Generator(device=MAIN_DEVICE).manual_seed(seed),
        "true_cfg_scale": args.guidance,
        "prompt": args.prompt,
        "negative_prompt": args.neg_prompt,
        "num_inference_steps": args.steps,
        "num_images_per_prompt": 1,
        "layers": args.layers,
        "resolution": 640, 
        "cfg_normalize": True,
        "use_en_prompt": True, 
    }

    torch.cuda.empty_cache()
    try:
        with torch.inference_mode():
            output = pipeline(**inputs)
            output_images = output.images[0]
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"\n!!! Inference Error: {e}")
        return

    os.makedirs(args.output, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.input))[0]
    
    print(f"\n>>> Saving {len(output_images)} layers to {args.output}...")
    for i, img in enumerate(output_images):
        save_path = os.path.join(args.output, f"{base_name}_layer_{i}.png")
        img.save(save_path)
        print(f"    Saved: {save_path}")
    
    print(">>> Done!")

if __name__ == "__main__":
    main()