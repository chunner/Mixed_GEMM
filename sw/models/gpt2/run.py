import argparse
import os
import time

from sw.driver.python_api import accel_ip
import torch
from torch.profiler import ProfilerActivity, profile

# ================== Runtime Config ================== #

# Model loading: "offline" or "online"
MODEL_LOAD_MODE = "online"

# In online mode, use HF mirror if needed.
HF_ENDPOINT = "https://hf-mirror.com"

# Profiling output is useful for debugging but significantly slows timing.
PROFILE_ENABLED = False
PROFILE_ROW_LIMIT = 10

# GPT-2 small has 12 transformer blocks.
NUM_LAYERS = 12

# Choose a preset config here for quick switching.
# Options: "all_fp16", "all_int8", "all_int4", "none", "custom"
CONFIG_PRESET = "all_fp16"

# Offline/online model source
OFFLINE_MODEL_NAME = "/home/aihuachun/models/gpt2"
ONLINE_MODEL_NAME = "gpt2"

# Test/calibration text
CALIB_SENTENCES = [
    "The moonlight shimmered over the ocean as waves gently kissed the sandy shore.",
    "A compact FPGA accelerator can speed up repeated matrix multiplications.",
]
TEST_PROMPT = "The FPGA accelerator is"


# ================== Environment Setup ================== #
def configure_hf_environment(load_mode: str):
    """Set Hugging Face environment variables for offline/online loading."""
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
    if load_mode == "offline":
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        os.environ.pop("HF_HUB_OFFLINE", None)


configure_hf_environment(MODEL_LOAD_MODE)

from transformers import GPT2LMHeadModel, GPT2Tokenizer
from sw.driver.python_api.tool import (
    MODE_FP16,
    MODE_FP32,
    MODE_INT4,
    MODE_INT8,
    collect_fpga_layer_cache_status,
    compute_activation_scale,
    convert_hf_conv1d_to_linear,
    get_device_bcache_stats,
    replace_linear_layers,
)


MODE_NAME = {
    MODE_FP16: "FP16",
    MODE_INT8: "INT8",
    MODE_INT4: "INT4",
    MODE_FP32: "FP32",
}


# ================== Config Builders ================== #
LAYER_SUFFIXES = (
    "attn.c_attn",
    "attn.c_proj",
    "mlp.c_fc",
    "mlp.c_proj",
)


def build_all_layers_config(mode: int, num_layers: int = NUM_LAYERS) -> dict:
    """Assign the same mode to all GPT-2 block projection layers."""
    config = {}
    for layer_idx in range(num_layers):
        prefix = f"transformer.h.{layer_idx}"
        for suffix in LAYER_SUFFIXES:
            config[f"{prefix}.{suffix}"] = mode
    return config


def get_config_map(preset: str, num_layers: int) -> dict:
    """
    Return a config map for `replace_linear_layers`.

    `none` returns an empty config (no FPGA layer replacement).
    """
    preset = preset.lower()
    if preset == "all_fp16":
        return build_all_layers_config(MODE_FP16, num_layers=num_layers)
    if preset == "all_int8":
        return build_all_layers_config(MODE_INT8, num_layers=num_layers)
    if preset == "all_int4":
        return build_all_layers_config(MODE_INT4, num_layers=num_layers)
    if preset == "none":
        return {}
    if preset == "custom":
        # Edit this dictionary for mixed precision experiments.
        return {
            # Example:
            # "transformer.h.0.attn.c_attn": MODE_INT8,
            # "transformer.h.0.attn.c_proj": MODE_FP16,
            # "transformer.h.0.mlp.c_fc": MODE_INT8,
            # "transformer.h.0.mlp.c_proj": MODE_FP16,
        }
    raise ValueError(f"Unsupported CONFIG_PRESET: {preset}")


def summarize_config(config_map: dict) -> str:
    if not config_map:
        return "No FPGA replacement (CPU-only model)."

    counts = {}
    for mode in config_map.values():
        counts[mode] = counts.get(mode, 0) + 1

    parts = [f"{MODE_NAME.get(mode, str(mode))}={count}" for mode, count in sorted(counts.items())]
    return ", ".join(parts)


# ================== Model / Inference Helpers ================== #
def load_model_and_tokenizer(load_mode: str):
    """Load model/tokenizer using offline or online mode."""
    if load_mode == "offline":
        model_name = OFFLINE_MODEL_NAME
        local_only = True
    elif load_mode == "online":
        model_name = ONLINE_MODEL_NAME
        local_only = False
    else:
        raise ValueError(f"Unsupported MODEL_LOAD_MODE: {load_mode}")

    print(f"[Model] load_mode={load_mode}, source={model_name}")
    tokenizer = GPT2Tokenizer.from_pretrained(model_name, local_files_only=local_only)
    model = GPT2LMHeadModel.from_pretrained(model_name, local_files_only=local_only)
    model.eval()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer, model


def compute_demo_activation_scale(model, tokenizer, sentences):
    """Compute a demo activation scale from token embedding outputs."""
    activations = []
    for sentence in sentences:
        inputs = tokenizer(sentence, return_tensors="pt")
        with torch.no_grad():
            emb = model.transformer.wte(inputs["input_ids"])  # (1, L, hidden)
            activations.append(emb.squeeze(0).cpu().numpy())
    scale = compute_activation_scale(activations, use_demo=1)
    return scale


def run_inference(model, model_inputs, tag: str, enable_profile: bool):
    """
    Run inference and return (logits, elapsed_seconds, profiler_table_or_None).
    """
    start = time.time()
    profiler_table = None

    if enable_profile:
        with profile(
            activities=[ProfilerActivity.CPU],
            record_shapes=True,
            with_stack=True,
        ) as prof:
            with torch.no_grad():
                outputs = model(**model_inputs, use_cache=False)
                logits = outputs.logits
        profiler_table = prof.key_averages().table(
            sort_by="cpu_time_total",
            row_limit=PROFILE_ROW_LIMIT,
        )
    else:
        with torch.no_grad():
            outputs = model(**model_inputs, use_cache=False)
            logits = outputs.logits

    elapsed = time.time() - start

    print(f"\n[{tag}] Inference Time: {elapsed:.6f} s")
    print(f"[{tag}] Logits Shape: {tuple(logits.shape)}")
    if profiler_table is not None:
        print(f"\n[{tag}] Profiler (Top {PROFILE_ROW_LIMIT})")
        print(profiler_table)

    return logits, elapsed, profiler_table


def _safe_decode_token(tokenizer, token_id: int) -> str:
    text = tokenizer.decode([int(token_id)])
    return repr(text)


def print_next_token_preview(logits, tokenizer, tag: str, topk: int = 5):
    """Print top-k next-token predictions from the last position."""
    last_logits = logits[:, -1, :]
    probs = torch.softmax(last_logits, dim=-1)
    top_probs, top_ids = torch.topk(probs[0], k=topk)

    print(f"{tag} next-token top-{topk}:")
    for rank, (token_id, prob) in enumerate(zip(top_ids.tolist(), top_probs.tolist()), start=1):
        token_text = _safe_decode_token(tokenizer, token_id)
        print(f"  {rank}. id={token_id:<6d} prob={prob:.6f} token={token_text}")


def print_result_summary(tokenizer, cpu_logits, fpga_logits, cpu_time, fpga_time):
    """Print a compact GPT-2 comparison summary using last-token logits."""
    print("\n================== Result Summary ==================")

    cpu_last = cpu_logits[:, -1, :]
    fpga_last = fpga_logits[:, -1, :]

    print_next_token_preview(cpu_logits, tokenizer, "Full-Precision CPU")
    print_next_token_preview(fpga_logits, tokenizer, "Mixed-Precision FPGA")

    cpu_probs = torch.softmax(cpu_last, dim=-1)
    fpga_probs = torch.softmax(fpga_last, dim=-1)
    max_prob_diff = torch.max(torch.abs(cpu_probs - fpga_probs)).item()
    max_logit_diff = torch.max(torch.abs(cpu_last - fpga_last)).item()

    cpu_next_id = int(torch.argmax(cpu_last, dim=-1).item())
    fpga_next_id = int(torch.argmax(fpga_last, dim=-1).item())

    speedup = (cpu_time / fpga_time) if fpga_time > 0 else float("inf")
    print(f"CPU Time : {cpu_time:.6f} s")
    print(f"FPGA Time: {fpga_time:.6f} s")
    print(f"Speedup  : {speedup:.3f}x")
    print(f"CPU Next Token : id={cpu_next_id}, token={_safe_decode_token(tokenizer, cpu_next_id)}")
    print(f"FPGA Next Token: id={fpga_next_id}, token={_safe_decode_token(tokenizer, fpga_next_id)}")
    print(f"Max |last-logit diff|: {max_logit_diff:.6f}")
    print(f"Max |last-prob diff| : {max_prob_diff:.6f}")


def _format_bytes(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.2f} KiB"
    if num_bytes < 1024 ** 3:
        return f"{num_bytes / (1024 ** 2):.2f} MiB"
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def print_fpga_bcache_report(model, accel_ptr):
    """
    Print per-layer B-slot preload status and global device B-cache usage.
    """
    rows = collect_fpga_layer_cache_status(model)
    if not rows:
        print("No FPGALinear layers found; skipping B-cache report.")
        return

    print("\n================== FPGA B Cache Report ==================")
    ok_count = 0
    fail_count = 0
    disabled_count = 0

    for row in rows:
        layer = row["layer"]
        slot_enabled = row["device_b_slot_enabled"]
        slot_loaded = row["device_b_slot_loaded"]
        slot_failed = row["device_b_slot_failed"]
        slot_id = row["device_b_slot_id"]
        packed_bytes = row["packed_weight_bytes"]
        mode_name = MODE_NAME.get(row["mode"], str(row["mode"]))

        if not slot_enabled:
            status = "disabled"
            disabled_count += 1
        elif slot_loaded:
            status = "preloaded"
            ok_count += 1
        elif slot_failed:
            status = "failed->fallback"
            fail_count += 1
        else:
            status = "not-loaded"
            fail_count += 1

        print(
            f"{layer}: mode={mode_name}, status={status}, "
            f"slot_id={slot_id}, packed_B={_format_bytes(packed_bytes)}"
        )

    print(
        f"\nLayer preload summary: success={ok_count}, failed={fail_count}, disabled={disabled_count}, total={len(rows)}"
    )

    stats = get_device_bcache_stats(accel_ptr)
    if stats is None:
        print("Device B-cache stats: unavailable")
        return

    used_bytes = int(stats.get("used_bytes", 0))
    capacity_bytes = int(stats.get("capacity_bytes", 0))
    free_bytes = int(stats.get("free_bytes", 0))
    slots_allocated = int(stats.get("slots_allocated", 0))
    slots_loaded = int(stats.get("slots_loaded", 0))
    max_slots = int(stats.get("max_slots", 0))
    usage_pct = (100.0 * used_bytes / capacity_bytes) if capacity_bytes > 0 else 0.0

    print(
        "Device B-cache stats: "
        f"slots={slots_loaded}/{slots_allocated}/{max_slots} (loaded/allocated/max), "
        f"used={_format_bytes(used_bytes)} / {_format_bytes(capacity_bytes)} "
        f"({usage_pct:.2f}%), free={_format_bytes(free_bytes)}"
    )


def main():
    parser = argparse.ArgumentParser(description="Quantized GPT-2 inference with FPGA linear replacement")
    parser.add_argument("--pci", type=str, required=True, help="PCI address of the FPGA device (e.g. 0000:d8:00.0)")
    parser.add_argument(
        "--config",
        type=str,
        default=CONFIG_PRESET,
        choices=["all_fp16", "all_int8", "all_int4", "none", "custom"],
        help="FPGA replacement config preset",
    )
    parser.add_argument(
        "--load-mode",
        type=str,
        default=MODEL_LOAD_MODE,
        choices=["offline", "online"],
        help="Model loading mode",
    )
    parser.add_argument(
        "--no-profile",
        action="store_true",
        help="Disable torch profiler output",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=TEST_PROMPT,
        help="Input prompt for next-token prediction",
    )
    args = parser.parse_args()

    load_mode = args.load_mode
    configure_hf_environment(load_mode)

    print("================== Run Config ==================")
    print(f"PCI Address      : {args.pci}")
    print(f"Model Load Mode  : {load_mode}")
    print(f"Config Preset    : {args.config}")
    print(f"Profiler Enabled : {not args.no_profile}")
    print(f"Input Prompt     : {args.text}")

    accel_ptr = accel_ip.xmmult_mixed_device_init(args.pci)
    tokenizer, model = load_model_and_tokenizer(load_mode)

    converted_count = convert_hf_conv1d_to_linear(model, verbose=True)
    print(f"[Model] Converted HF Conv1D -> nn.Linear modules: {converted_count}")

    global_act_scale_demo = compute_demo_activation_scale(model, tokenizer, CALIB_SENTENCES)
    print(f"Global Activation Scale (Demo): {global_act_scale_demo}")

    print(f"\nPrompt = {repr(args.text)}")
    inputs = tokenizer(args.text, return_tensors="pt")
    model_inputs = {"input_ids": inputs["input_ids"]}
    if "attention_mask" in inputs:
        model_inputs["attention_mask"] = inputs["attention_mask"]

    # Baseline CPU inference (before replacement).
    logits_cpu, cpu_time, _ = run_inference(
        model,
        model_inputs,
        tag="CPU",
        enable_profile=(PROFILE_ENABLED and not args.no_profile),
    )

    # Build and apply FPGA layer replacement config.
    num_layers = len(model.transformer.h)
    config_map = get_config_map(args.config, num_layers=num_layers)
    print("\n================== FPGA Config ==================")
    print(f"GPT-2 Blocks   : {num_layers}")
    print(f"Preset Summary : {summarize_config(config_map)}")
    if config_map:
        print(f"Replaced Layers: {len(config_map)}")
        replace_linear_layers(model, config_map, accel_ptr, path="")
        print_fpga_bcache_report(model, accel_ptr)
    else:
        print("Skip FPGA replacement (config is empty).")

    logits_fpga, fpga_time, _ = run_inference(
        model,
        model_inputs,
        tag="FPGA-Mixed",
        enable_profile=(PROFILE_ENABLED and not args.no_profile),
    )

    print_result_summary(tokenizer, logits_cpu, logits_fpga, cpu_time, fpga_time)


if __name__ == "__main__":
    main()
