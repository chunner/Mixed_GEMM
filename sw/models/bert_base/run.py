import argparse
import os
import time

from sw.driver.python_api import accel_ip
import torch
from torch.profiler import ProfilerActivity, profile, record_function

# ================== Runtime Config ================== #

# Model loading: "offline" or "online"
MODEL_LOAD_MODE = "online"

# In online mode, use HF mirror if needed.
HF_ENDPOINT = "https://hf-mirror.com"

# Profiling output is useful for debugging but significantly slows timing.
PROFILE_ENABLED = False
PROFILE_ROW_LIMIT = 10

# BERT-base has 12 transformer layers.
NUM_LAYERS = 12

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
MODE_BITS = {
    MODE_FP16: 16,
    MODE_INT8: 8,
    MODE_INT4: 4,
}

# Choose a preset config here for quick switching.
# Options: "all_fp16", "all_int8", "all_int4", "none", "custom", "hawq_ilp"
CONFIG_PRESET = "all_fp16"

# Offline/online model source (SST-2 sequence classification)
OFFLINE_MODEL_NAME = "/home/aihuachun/models/bert_base_sst2"
ONLINE_MODEL_NAME = "textattack/bert-base-uncased-SST-2"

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

from sw.models.common.hawq_ilp import collect_linear_layer_specs, solve_hawq_ilp_from_layer_specs
from sw.models.common.hf_dataset_eval import (
    collect_calibration_sentences,
    evaluate_text_classification_dataset,
    load_text_classification_dataset,
    print_text_classification_eval_comparison,
    print_text_classification_eval_summary,
)
from transformers import BertForSequenceClassification, BertTokenizer
from sw.driver.python_api.tool import (
    collect_fpga_layer_cache_status,
    compute_activation_scale,
    display_model_confidence,
    get_device_bcache_stats,
    replace_bert_layers,
)


# ================== Config Builders ================== #
LAYER_SUFFIXES = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
)


def build_all_layers_config(mode: int, num_layers: int = NUM_LAYERS) -> dict:
    """Assign the same mode to all BERT encoder linear layers."""
    config = {}
    for layer_idx in range(num_layers):
        prefix = f"bert.encoder.layer.{layer_idx}"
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
            # "bert.encoder.layer.0.attention.self.query": MODE_INT8,
            # "bert.encoder.layer.0.attention.self.key": MODE_INT8,
            # "bert.encoder.layer.0.attention.self.value": MODE_INT8,
            # "bert.encoder.layer.0.attention.output.dense": MODE_FP16,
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
    tokenizer = BertTokenizer.from_pretrained(model_name, local_files_only=local_only)
    model = BertForSequenceClassification.from_pretrained(model_name, local_files_only=local_only)
    model.eval()
    return tokenizer, model


def compute_demo_activation_scale(model, tokenizer, sentences):
    """Compute a demo activation scale from embedding outputs."""
    activations = []
    for sentence in sentences:
        inputs = tokenizer(sentence, return_tensors="pt")
        with torch.no_grad():
            emb = model.bert.embeddings(inputs.input_ids)  # (1, L, hidden)
            activations.append(emb.squeeze(0).cpu().numpy())
    scale = compute_activation_scale(activations, use_demo=1)
    return scale


def register_bert_qkv_profiling_hooks(model):
    """Register lightweight record_function wrappers for BERT Q/K/V linears."""
    for layer in model.bert.encoder.layer:
        original_q_forward = layer.attention.self.query.forward

        def new_q_forward(x, original=original_q_forward):
            with record_function("CPU_QKV_Linear"):
                return original(x)

        layer.attention.self.query.forward = new_q_forward

        original_k_forward = layer.attention.self.key.forward

        def new_k_forward(x, original=original_k_forward):
            with record_function("CPU_QKV_Linear"):
                return original(x)

        layer.attention.self.key.forward = new_k_forward

        original_v_forward = layer.attention.self.value.forward

        def new_v_forward(x, original=original_v_forward):
            with record_function("CPU_QKV_Linear"):
                return original(x)

        layer.attention.self.value.forward = new_v_forward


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
                outputs = model(**model_inputs)
                logits = outputs.logits
        profiler_table = prof.key_averages().table(
            sort_by="cpu_time_total",
            row_limit=PROFILE_ROW_LIMIT,
        )
    else:
        with torch.no_grad():
            outputs = model(**model_inputs)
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
    parser = argparse.ArgumentParser(description="Quantized BERT-base inference with FPGA linear replacement")
    parser.add_argument("--pci", type=str, required=True, help="PCI address of the FPGA device (e.g. 0000:d8:00.0)")
    parser.add_argument(
        "--config",
        type=str,
        default=CONFIG_PRESET,
        choices=["all_fp16", "all_int8", "all_int4", "none", "custom", "hawq_ilp"],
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
        help="Input sentence for single-sample inference (used when --eval-mode=single)",
    )
    parser.add_argument(
        "--eval-mode",
        type=str,
        default="dataset",
        choices=["dataset", "single"],
        help="Use HF datasets batch evaluation or a single input sentence.",
    )
    parser.add_argument("--dataset-name", type=str, default="glue", help="HF datasets dataset name")
    parser.add_argument("--dataset-config", type=str, default="sst2", help="HF datasets config/subset name")
    parser.add_argument("--dataset-split", type=str, default="validation", help="HF datasets split")
    parser.add_argument(
        "--dataset-local-path",
        type=str,
        default=None,
        help=(
            "Local dataset path for offline mode. Supports a directory produced by "
            "`datasets.save_to_disk(...)`, or a local dataset source accepted by `datasets.load_dataset`."
        ),
    )
    parser.add_argument(
        "--dataset-text-column",
        type=str,
        default=None,
        help="Text column name (auto-infer if omitted, e.g. `sentence` for GLUE SST-2)",
    )
    parser.add_argument(
        "--dataset-label-column",
        type=str,
        default="label",
        help="Label column name (default: label)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=256,
        help="Max evaluation samples from dataset (<=0 means all samples in split).",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Dataset evaluation batch size")
    parser.add_argument("--max-length", type=int, default=128, help="Tokenizer truncation length")
    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=1,
        help="Number of warmup batches excluded from timing during dataset evaluation",
    )
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=8,
        help="Number of dataset texts used for demo activation scale calibration in dataset mode",
    )
    parser.add_argument(
        "--hawq-metrics-json",
        type=str,
        default=None,
        help=(
            "Path to per-layer HAWQ metrics JSON. Required when --config=hawq_ilp. "
            "Supports per-mode `score/scores` or (`hessian_trace` + `delta`) format."
        ),
    )
    parser.add_argument(
        "--hawq-budget",
        type=float,
        default=None,
        help="ILP budget limit used when --config=hawq_ilp (unit depends on --hawq-budget-kind).",
    )
    parser.add_argument(
        "--hawq-budget-kind",
        type=str,
        default="latency_proxy",
        choices=["weight_bytes", "bitops", "latency_proxy"],
        help="Budget/cost type for HAWQ ILP.",
    )
    parser.add_argument(
        "--hawq-latency-proxy-coeffs",
        type=str,
        default="FP16=1.0,INT8=0.65,INT4=0.45",
        help="Latency proxy coefficients used when --hawq-budget-kind=latency_proxy.",
    )
    args = parser.parse_args()

    load_mode = args.load_mode
    configure_hf_environment(load_mode)

    print("================== Run Config ==================")
    print(f"PCI Address      : {args.pci}")
    print(f"Model Load Mode  : {load_mode}")
    print(f"Config Preset    : {args.config}")
    print(f"Profiler Enabled : {not args.no_profile}")
    print(f"Eval Mode        : {args.eval_mode}")
    if args.eval_mode == "single":
        print(f"Input Text       : {args.text}")
    else:
        if args.dataset_local_path:
            dataset_desc = f"local={args.dataset_local_path}"
        else:
            dataset_desc = f"{args.dataset_name}/{args.dataset_config}"
        print(
            f"Dataset          : {dataset_desc} [{args.dataset_split}], "
            f"max_samples={args.max_samples}, batch_size={args.batch_size}, max_length={args.max_length}"
        )

    accel_ptr = accel_ip.xmmult_mixed_device_init(args.pci)
    tokenizer, model = load_model_and_tokenizer(load_mode)

    eval_dataset = None
    dataset_text_column = None
    if args.eval_mode == "dataset":
        eval_dataset, dataset_text_column, has_labels = load_text_classification_dataset(
            dataset_name=args.dataset_name,
            dataset_config=args.dataset_config,
            split=args.dataset_split,
            text_column=args.dataset_text_column,
            label_column=args.dataset_label_column,
            max_samples=args.max_samples,
            dataset_local_path=args.dataset_local_path,
        )
        print(
            f"[Dataset] Loaded {len(eval_dataset)} samples, text_column={dataset_text_column}, "
            f"labels={'yes' if has_labels else 'no'}"
        )

    calib_sentences = collect_calibration_sentences(
        eval_dataset,
        text_column=dataset_text_column,
        num_sentences=args.calib_samples,
        fallback_sentences=CALIB_SENTENCES,
    )
    global_act_scale_demo = compute_demo_activation_scale(model, tokenizer, calib_sentences)
    print(f"Global Activation Scale (Demo): {global_act_scale_demo}")

    if args.eval_mode == "single":
        print(f"\nInput = '{args.text}'")
        inputs = tokenizer(args.text, return_tensors="pt")
        model_inputs = {k: v for k, v in inputs.items()}
    else:
        probe_count = min(max(args.batch_size, 1), len(eval_dataset))
        probe_rows = eval_dataset[:probe_count]
        model_inputs = tokenizer(
            probe_rows[dataset_text_column],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
        )

    if args.config == "hawq_ilp":
        layer_specs = collect_linear_layer_specs(
            model=model,
            layer_suffixes=LAYER_SUFFIXES,
            batch_size=int(model_inputs["input_ids"].shape[0]),
            seq_len=int(model_inputs["input_ids"].shape[1]),
        )
        sum_macs = sum(int(spec["macs"]) for spec in layer_specs)
        latency_coeffs = {
            MODE_FP16: 1.0,
            MODE_INT8: 0.65,
            MODE_INT4: 0.45,
        }
        if args.hawq_latency_proxy_coeffs:
            for item in str(args.hawq_latency_proxy_coeffs).split(","):
                token = item.strip()
                if not token or "=" not in token:
                    continue
                key, value = token.split("=", 1)
                key = key.strip().upper()
                mode = None
                if key in ("FP16", "16", "W16", "INT16"):
                    mode = MODE_FP16
                elif key in ("INT8", "8", "W8"):
                    mode = MODE_INT8
                elif key in ("INT4", "4", "W4"):
                    mode = MODE_INT4
                if mode is not None:
                    latency_coeffs[mode] = float(value.strip())
        budget_fp16 = float(sum_macs) * latency_coeffs[MODE_FP16]
        budget_int8 = float(sum_macs) * latency_coeffs[MODE_INT8]
        budget_int4 = float(sum_macs) * latency_coeffs[MODE_INT4]
        print(
            "[HAWQ] latency_proxy baseline budget: "
            f"FP16={budget_fp16:.3f}, INT8={budget_int8:.3f}, INT4={budget_int4:.3f}"
        )
        hawq_solution = solve_hawq_ilp_from_layer_specs(
            layer_specs=layer_specs,
            hawq_metrics_json=args.hawq_metrics_json,
            budget=args.hawq_budget,
            budget_kind=args.hawq_budget_kind,
            latency_proxy_coeffs_spec=args.hawq_latency_proxy_coeffs,
            search_modes=(MODE_FP16, MODE_INT8, MODE_INT4),
            mode_name_map=MODE_NAME,
            mode_bits_map=MODE_BITS,
            summary_title="HAWQ-V3 ILP Search",
        )
        config_map = dict(hawq_solution["selected_modes"])
    else:
        config_map = get_config_map(args.config)

    # Baseline CPU inference (before replacement).
    enable_single_profile = PROFILE_ENABLED and not args.no_profile and args.eval_mode == "single"
    if PROFILE_ENABLED and not args.no_profile and args.eval_mode == "single":
        register_bert_qkv_profiling_hooks(model)
    if args.eval_mode == "dataset":
        cpu_metrics = evaluate_text_classification_dataset(
            model=model,
            tokenizer=tokenizer,
            dataset=eval_dataset,
            text_column=dataset_text_column,
            label_column=args.dataset_label_column,
            batch_size=args.batch_size,
            max_length=args.max_length,
            warmup_batches=args.warmup_batches,
        )
        print_text_classification_eval_summary(cpu_metrics, "CPU")
        logits_cpu = None
        cpu_time = cpu_metrics["infer_total_time_s"]
    else:
        logits_cpu, cpu_time, _ = run_inference(
            model,
            model_inputs,
            tag="CPU",
            enable_profile=enable_single_profile,
        )
        cpu_metrics = None

    # Build and apply FPGA layer replacement config.
    print("\n================== FPGA Config ==================")
    print(f"Preset Summary: {summarize_config(config_map)}")
    if config_map:
        print(f"Replaced Layers: {len(config_map)}")
        replace_bert_layers(model, config_map, accel_ptr, path="")
        # print_fpga_bcache_report(model, accel_ptr)
    else:
        print("Skip FPGA replacement (config is empty).")

    if args.eval_mode == "dataset":
        fpga_metrics = evaluate_text_classification_dataset(
            model=model,
            tokenizer=tokenizer,
            dataset=eval_dataset,
            text_column=dataset_text_column,
            label_column=args.dataset_label_column,
            batch_size=args.batch_size,
            max_length=args.max_length,
            warmup_batches=args.warmup_batches,
        )
        print_text_classification_eval_summary(fpga_metrics, "FPGA-Mixed")
        print_text_classification_eval_comparison(cpu_metrics, fpga_metrics)
    else:
        logits_fpga, fpga_time, _ = run_inference(
            model,
            model_inputs,
            tag="FPGA-Mixed",
            enable_profile=enable_single_profile,
        )
        print_result_summary(logits_cpu, logits_fpga, cpu_time, fpga_time)


if __name__ == "__main__":
    main()
