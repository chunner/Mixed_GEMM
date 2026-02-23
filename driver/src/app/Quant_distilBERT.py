import argparse
import os
import time

import accel_ip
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

# DistilBERT has 6 transformer layers.
NUM_LAYERS = 6

# Mode mapping (must match tool.py / accelerator test scripts)
MODE_FP16 = 0
MODE_INT8 = 1
MODE_INT4 = 2
MODE_INT32 = 3  # config-side "no replacement / pass-through" convention

MODE_NAME = {
    MODE_FP16: "FP16",
    MODE_INT8: "INT8",
    MODE_INT4: "INT4",
    MODE_INT32: "INT32",
}

# Choose a preset config here for quick switching.
# Options: "all_fp16", "all_int8", "all_int4", "none", "custom"
CONFIG_PRESET = "all_fp16"

# Offline/online model source
OFFLINE_MODEL_NAME = "/home/aihuachun/models/distilbert_sst2"
ONLINE_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

# Test/calibration text
CALIB_SENTENCES = [
    "The moonlight shimmered over the ocean as waves gently kissed the sandy shore, while distant lanterns "
    "flickered in the cool evening breeze. A lone traveler wandered along the coastline, footsteps sinking "
    "softly into the damp sand, lost in thought. The rhythmic sound of the water mixed with the rustling palms."
]
TEST_SENTENCE = CALIB_SENTENCES[0]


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

from transformers import DistilBertForSequenceClassification, DistilBertTokenizer
from tool import (
    compute_activation_scale,
    display_model_confidence,
    register_qkv_profiling_hooks,
    replace_bert_layers,
)


# ================== Config Builders ================== #
LAYER_SUFFIXES = (
    "attention.q_lin",
    "attention.k_lin",
    "attention.v_lin",
    "attention.out_lin",
    "ffn.lin1",
    "ffn.lin2",
)


def build_all_layers_config(mode: int, num_layers: int = NUM_LAYERS) -> dict:
    """Assign the same mode to all DistilBERT transformer linear layers."""
    config = {}
    for layer_idx in range(num_layers):
        prefix = f"transformer.layer.{layer_idx}"
        for suffix in LAYER_SUFFIXES:
            config[f"{prefix}.{suffix}"] = mode
    return config


def get_config_map(preset: str) -> dict:
    """
    Return a config map for `replace_bert_layers`.

    `none` returns an empty config (no FPGA layer replacement).
    """
    preset = preset.lower()
    if preset == "all_fp16":
        return build_all_layers_config(MODE_FP16)
    if preset == "all_int8":
        return build_all_layers_config(MODE_INT8)
    if preset == "all_int4":
        return build_all_layers_config(MODE_INT4)
    if preset == "none":
        return {}
    if preset == "custom":
        # Edit this dictionary for mixed precision experiments.
        return {
            # Example:
            # "transformer.layer.0.attention.q_lin": MODE_INT8,
            # "transformer.layer.0.attention.k_lin": MODE_INT8,
            # "transformer.layer.0.attention.v_lin": MODE_INT8,
            # "transformer.layer.0.attention.out_lin": MODE_FP16,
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
    tokenizer = DistilBertTokenizer.from_pretrained(model_name, local_files_only=local_only)
    model = DistilBertForSequenceClassification.from_pretrained(model_name, local_files_only=local_only)
    model.eval()
    return tokenizer, model


def compute_demo_activation_scale(model, tokenizer, sentences):
    """Compute a demo activation scale from embedding outputs."""
    activations = []
    for sentence in sentences:
        inputs = tokenizer(sentence, return_tensors="pt")
        with torch.no_grad():
            emb = model.distilbert.embeddings(inputs.input_ids)  # (1, L, 768)
            activations.append(emb.squeeze(0).cpu().numpy())    # (L, 768)
    scale = compute_activation_scale(activations, use_demo=1)
    return scale


def run_inference(model, input_ids, tag: str, enable_profile: bool):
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
                outputs = model(input_ids)
                logits = outputs.logits
        profiler_table = prof.key_averages().table(
            sort_by="cpu_time_total",
            row_limit=PROFILE_ROW_LIMIT,
        )
    else:
        with torch.no_grad():
            outputs = model(input_ids)
            logits = outputs.logits

    elapsed = time.time() - start

    print(f"\n[{tag}] Inference Time: {elapsed:.6f} s")
    print(f"[{tag}] Logits: {logits}")
    if profiler_table is not None:
        print(f"\n[{tag}] Profiler (Top {PROFILE_ROW_LIMIT})")
        print(profiler_table)

    return logits, elapsed, profiler_table


def print_result_summary(cpu_logits, fpga_logits, cpu_time, fpga_time):
    """Print a compact comparison summary."""
    print("\n================== Result Summary ==================")
    display_model_confidence(cpu_logits, "Full-Precision CPU")
    display_model_confidence(fpga_logits, "Mixed-Precision FPGA")

    cpu_probs = torch.softmax(cpu_logits, dim=1)
    fpga_probs = torch.softmax(fpga_logits, dim=1)
    max_prob_diff = torch.max(torch.abs(cpu_probs - fpga_probs)).item()
    max_logit_diff = torch.max(torch.abs(cpu_logits - fpga_logits)).item()

    speedup = (cpu_time / fpga_time) if fpga_time > 0 else float("inf")
    print(f"CPU Time : {cpu_time:.6f} s")
    print(f"FPGA Time: {fpga_time:.6f} s")
    print(f"Speedup  : {speedup:.3f}x")
    print(f"Max |logit diff|: {max_logit_diff:.6f}")
    print(f"Max |prob diff| : {max_prob_diff:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Quantized DistilBERT inference with FPGA linear replacement")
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
        default=TEST_SENTENCE,
        help="Input sentence for inference",
    )
    args = parser.parse_args()

    load_mode = args.load_mode
    configure_hf_environment(load_mode)

    print("================== Run Config ==================")
    print(f"PCI Address      : {args.pci}")
    print(f"Model Load Mode  : {load_mode}")
    print(f"Config Preset    : {args.config}")
    print(f"Profiler Enabled : {not args.no_profile}")
    print(f"Input Text       : {args.text}")

    accel_ptr = accel_ip.xmmult_mixed_device_init(args.pci)
    tokenizer, model = load_model_and_tokenizer(load_mode)

    global_act_scale_demo = compute_demo_activation_scale(model, tokenizer, CALIB_SENTENCES)
    print(f"Global Activation Scale (Demo): {global_act_scale_demo}")

    print(f"\nInput = '{args.text}'")
    inputs = tokenizer(args.text, return_tensors="pt")

    # Baseline CPU inference (before replacement).
    if PROFILE_ENABLED and not args.no_profile:
        register_qkv_profiling_hooks(model)
    logits_cpu, cpu_time, _ = run_inference(
        model,
        inputs.input_ids,
        tag="CPU",
        enable_profile=(PROFILE_ENABLED and not args.no_profile),
    )

    # Build and apply FPGA layer replacement config.
    config_map = get_config_map(args.config)
    print("\n================== FPGA Config ==================")
    print(f"Preset Summary: {summarize_config(config_map)}")
    if config_map:
        print(f"Replaced Layers: {len(config_map)}")
        replace_bert_layers(model, config_map, accel_ptr, path="")
    else:
        print("Skip FPGA replacement (config is empty).")

    logits_fpga, fpga_time, _ = run_inference(
        model,
        inputs.input_ids,
        tag="FPGA-Mixed",
        enable_profile=(PROFILE_ENABLED and not args.no_profile),
    )

    print_result_summary(logits_cpu, logits_fpga, cpu_time, fpga_time)


if __name__ == "__main__":
    main()
