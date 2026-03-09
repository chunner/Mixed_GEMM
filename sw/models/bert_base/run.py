import argparse
import os
import time

import torch
from torch.profiler import ProfilerActivity, profile, record_function
from transformers import BertForSequenceClassification, BertTokenizer

from sw.driver.python_api import accel_ip
from sw.driver.python_api.tool import compute_activation_scale, display_model_confidence, replace_bert_layers
from sw.models.common.hawq_ilp import collect_linear_layer_specs, solve_hawq_ilp_from_layer_specs
from sw.models.common.hardware_latency_profile import generate_layerwise_fpga_latency_profile
from sw.models.common.hf_dataset_eval import (
    collect_calibration_sentences,
    evaluate_text_classification_dataset,
    load_text_classification_dataset,
    print_text_classification_eval_summary,
)

# ================== Runtime Config ================== #
# Keep CLI minimal: only expose options that are frequently switched per run.
MODEL_LOAD_MODE = "offline"  # "offline" | "online"
CONFIG_PRESET = "all_fp16"  # "all_fp16" | "all_int8" | "all_int4" | "none" | "custom" | "hawq_ilp"
EVAL_MODE = "dataset"  # "dataset" | "single"
HF_ENDPOINT = "https://hf-mirror.com"

PROFILE_ENABLED = False
PROFILE_ROW_LIMIT = 10
NUM_LAYERS = 12

# Model source (SST-2 sequence classification)
OFFLINE_MODEL_NAME = "third_party/hf_assets/models/bert_base_sst2"
ONLINE_MODEL_NAME = "textattack/bert-base-uncased-SST-2"

# Single-input debug text
TEST_SENTENCE = (
    "The moonlight shimmered over the ocean as waves gently kissed the sandy shore, "
    "while distant lanterns flickered in the cool evening breeze."
)

# Activation-scale fallback text used when dataset samples are unavailable.
# CALIB_SENTENCES = [TEST_SENTENCE]
# CALIB_SAMPLES = 8

# Dataset evaluation settings (kept in file because they are usually stable).
DATASET_NAME = "glue"
DATASET_CONFIG = "sst2"
DATASET_SPLIT = "validation"
DATASET_LOCAL_PATH = "third_party/hf_assets/datasets/glue_sst2"
DATASET_TEXT_COLUMN = None
DATASET_LABEL_COLUMN = "label"
MAX_SAMPLES = 256
BATCH_SIZE = 8
MAX_LENGTH = 128
WARMUP_BATCHES = 1

# HAWQ-ILP settings (only used when CONFIG_PRESET="hawq_ilp").
HAWQ_METRICS_JSON = "sw/models/bert_base/hawq_metrics_bert_base_hessian.json"
HAWQ_BUDGET = None
HAWQ_BUDGET_KIND = "hw_latency"  # "weight_bytes" | "bitops" | "latency_proxy" | "hw_latency"
HAWQ_LATENCY_PROXY_COEFFS = "FP16=1.0,INT8=0.65,INT4=0.45"
HAWQ_LATENCY_TABLE_JSON = "sw/models/bert_base/hawq_latency_bert_base_hw.json"
HAWQ_LATENCY_PROFILE_BATCHES = 1
HAWQ_LATENCY_PROFILE_WARMUP = 2
HAWQ_LATENCY_PROFILE_REPEAT = 10
HAWQ_REBUILD_LATENCY_TABLE = False

# Custom mixed-precision map (used when CONFIG_PRESET="custom").
CUSTOM_CONFIG_MAP = {
    # "bert.encoder.layer.0.attention.self.query": MODE_INT8,
    # "bert.encoder.layer.0.attention.self.key": MODE_INT8,
}

# ================== Mode Definitions ================== #
MODE_FP16 = 0
MODE_INT8 = 1
MODE_INT4 = 2

MODE_NAME = {
    MODE_FP16: "FP16",
    MODE_INT8: "INT8",
    MODE_INT4: "INT4",
}
MODE_BITS = {
    MODE_FP16: 16,
    MODE_INT8: 8,
    MODE_INT4: 4,
}

LAYER_SUFFIXES = (
    "attention.self.query",
    "attention.self.key",
    "attention.self.value",
    "attention.output.dense",
    "intermediate.dense",
    "output.dense",
)


def parse_args():
    parser = argparse.ArgumentParser(description="Quantized BERT-base inference with FPGA linear replacement")
    parser.add_argument("--pci", type=str, required=True, help="PCI address of the FPGA device")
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
        "--eval-mode",
        type=str,
        default=EVAL_MODE,
        choices=["dataset", "single"],
        help="Run dataset evaluation or single-sentence inference",
    )
    parser.add_argument("--text", type=str, default=TEST_SENTENCE, help="Input text in single mode")
    parser.add_argument(
        "--group-k",
        type=int,
        default=0,
        help="Global K-group size for INT8/INT4 grouped quantization; 0 disables group mode.",
    )
    parser.add_argument(
        "--hawq-budget",
        type=float,
        default=HAWQ_BUDGET,
        help="ILP budget limit used when --config=hawq_ilp.",
    )
    return parser.parse_args()


def configure_hf_environment(load_mode: str):
    """Configure Hugging Face environment flags for offline/online loading."""
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
    if load_mode == "offline":
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        os.environ.pop("HF_HUB_OFFLINE", None)


def build_all_layers_config(mode: int, num_layers: int = NUM_LAYERS) -> dict:
    config = {}
    for layer_idx in range(num_layers):
        prefix = f"bert.encoder.layer.{layer_idx}"
        for suffix in LAYER_SUFFIXES:
            config[f"{prefix}.{suffix}"] = mode
    return config


def get_config_map(preset: str) -> dict:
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
        return dict(CUSTOM_CONFIG_MAP)
    raise ValueError(f"Unsupported config preset: {preset}")


def summarize_config(config_map: dict) -> str:
    if not config_map:
        return "No FPGA replacement (CPU-only model)."

    counts = {}
    for mode in config_map.values():
        counts[mode] = counts.get(mode, 0) + 1
    parts = [f"{MODE_NAME.get(mode, str(mode))}={count}" for mode, count in sorted(counts.items())]
    return ", ".join(parts)


def load_model_and_tokenizer(load_mode: str):
    if load_mode == "offline":
        model_name, local_only = OFFLINE_MODEL_NAME, True
    elif load_mode == "online":
        model_name, local_only = ONLINE_MODEL_NAME, False
    else:
        raise ValueError(f"Unsupported load mode: {load_mode}")

    print(f"[Model] load_mode={load_mode}, source={model_name}")
    tokenizer = BertTokenizer.from_pretrained(model_name, local_files_only=local_only)
    model = BertForSequenceClassification.from_pretrained(model_name, local_files_only=local_only)
    model.eval()
    return tokenizer, model


# def compute_demo_activation_scale(model, tokenizer, sentences):
#     activations = []
#     for sentence in sentences:
#         inputs = tokenizer(sentence, return_tensors="pt")
#         with torch.no_grad():
#             emb = model.bert.embeddings(inputs.input_ids)
#             activations.append(emb.squeeze(0).cpu().numpy())
#     return compute_activation_scale(activations, use_demo=1)


def register_bert_qkv_profiling_hooks(model):
    """Wrap Q/K/V forward calls with profiler tags in single-sample profiling mode."""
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
    start = time.time()
    profiler_table = None

    if enable_profile:
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True, with_stack=True) as prof:
            with torch.no_grad():
                logits = model(**model_inputs).logits
        profiler_table = prof.key_averages().table(sort_by="cpu_time_total", row_limit=PROFILE_ROW_LIMIT)
    else:
        with torch.no_grad():
            logits = model(**model_inputs).logits

    elapsed = time.time() - start
    print(f"\n[{tag}] Inference Time: {elapsed:.6f} s")
    print(f"[{tag}] Logits: {logits}")
    if profiler_table is not None:
        print(f"\n[{tag}] Profiler (Top {PROFILE_ROW_LIMIT})")
        print(profiler_table)

    return logits, elapsed


def print_result_summary(ref_logits, test_logits, ref_time, test_time, ref_tag: str, test_tag: str):
    print("\n================== Result Summary ==================")
    display_model_confidence(ref_logits, ref_tag)
    display_model_confidence(test_logits, test_tag)

    ref_probs = torch.softmax(ref_logits, dim=1)
    test_probs = torch.softmax(test_logits, dim=1)
    max_prob_diff = torch.max(torch.abs(ref_probs - test_probs)).item()
    max_logit_diff = torch.max(torch.abs(ref_logits - test_logits)).item()
    speedup = (ref_time / test_time) if test_time > 0 else float("inf")

    print(f"{ref_tag} Time : {ref_time:.6f} s")
    print(f"{test_tag} Time: {test_time:.6f} s")
    print(f"Speedup ({ref_tag}/{test_tag}): {speedup:.3f}x")
    print(f"Max |logit diff|: {max_logit_diff:.6f}")
    print(f"Max |prob diff| : {max_prob_diff:.6f}")


def print_dataset_eval_comparison(ref_metrics: dict, test_metrics: dict, ref_tag: str, test_tag: str):
    print("\n================== Dataset Eval Comparison ==================")
    ref_infer = float(ref_metrics["infer_total_time_s"])
    test_infer = float(test_metrics["infer_total_time_s"])
    speedup = (ref_infer / test_infer) if test_infer > 0 else float("inf")
    print(f"Infer Speedup  : {speedup:.3f}x ({ref_tag} / {test_tag})")

    ref_sps = float(ref_metrics["samples_per_sec"])
    test_sps = float(test_metrics["samples_per_sec"])
    print(f"Samples/s      : {ref_tag}={ref_sps:.3f}, {test_tag}={test_sps:.3f}")

    ref_tps = float(ref_metrics["tokens_per_sec"])
    test_tps = float(test_metrics["tokens_per_sec"])
    print(f"Tokens/s       : {ref_tag}={ref_tps:.3f}, {test_tag}={test_tps:.3f}")

    if ref_metrics.get("has_labels") and test_metrics.get("has_labels"):
        ref_acc = float(ref_metrics["accuracy"])
        test_acc = float(test_metrics["accuracy"])
        print(
            f"Accuracy       : {ref_tag}={ref_acc:.4f}, {test_tag}={test_acc:.4f}, "
            f"delta={test_acc - ref_acc:+.4f}"
        )


def parse_latency_proxy_coeffs(spec: str) -> dict:
    coeffs = {
        MODE_FP16: 1.0,
        MODE_INT8: 0.65,
        MODE_INT4: 0.45,
    }
    if not spec:
        return coeffs

    for item in str(spec).split(","):
        token = item.strip()
        if not token or "=" not in token:
            continue
        key, value = token.split("=", 1)
        key = key.strip().upper()
        if key in ("FP16", "16", "W16", "INT16"):
            coeffs[MODE_FP16] = float(value.strip())
        elif key in ("INT8", "8", "W8"):
            coeffs[MODE_INT8] = float(value.strip())
        elif key in ("INT4", "4", "W4"):
            coeffs[MODE_INT4] = float(value.strip())

    return coeffs


def build_latency_profile_input_batches(args, tokenizer, eval_dataset, dataset_text_column, model_inputs):
    if args.eval_mode == "single":
        return [{k: v.detach().cpu() for k, v in model_inputs.items()}]

    max_batches = max(int(HAWQ_LATENCY_PROFILE_BATCHES), 1)
    batches = [{k: v.detach().cpu() for k, v in model_inputs.items()}]
    for batch_idx in range(1, max_batches):
        start = batch_idx * BATCH_SIZE
        if start >= len(eval_dataset):
            break
        end = min(start + BATCH_SIZE, len(eval_dataset))
        rows = eval_dataset[start:end]
        tokenized = tokenizer(
            rows[dataset_text_column],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
        )
        batches.append({k: v.detach().cpu() for k, v in tokenized.items()})

    return batches


def maybe_build_hardware_latency_table(args, model, tokenizer, eval_dataset, dataset_text_column, model_inputs, accel_ptr):
    if HAWQ_BUDGET_KIND != "hw_latency":
        return
    if not HAWQ_LATENCY_TABLE_JSON:
        raise ValueError("`HAWQ_LATENCY_TABLE_JSON` must be set when HAWQ_BUDGET_KIND='hw_latency'.")

    latency_table_exists = os.path.exists(HAWQ_LATENCY_TABLE_JSON)
    if latency_table_exists and not HAWQ_REBUILD_LATENCY_TABLE:
        print(f"[HAWQ] using existing hardware latency table: {HAWQ_LATENCY_TABLE_JSON}")
        return

    profile_batches = build_latency_profile_input_batches(
        args=args,
        tokenizer=tokenizer,
        eval_dataset=eval_dataset,
        dataset_text_column=dataset_text_column,
        model_inputs=model_inputs,
    )
    layer_specs = collect_linear_layer_specs(
        model=model,
        layer_suffixes=LAYER_SUFFIXES,
        batch_size=int(model_inputs["input_ids"].shape[0]),
        seq_len=int(model_inputs["input_ids"].shape[1]),
    )

    print(
        "[HAWQ] building hardware latency table: "
        f"path={HAWQ_LATENCY_TABLE_JSON}, batches={len(profile_batches)}, "
        f"warmup={HAWQ_LATENCY_PROFILE_WARMUP}, repeat={HAWQ_LATENCY_PROFILE_REPEAT}"
    )
    generate_layerwise_fpga_latency_profile(
        model=model,
        layer_specs=layer_specs,
        input_batches=profile_batches,
        instance_ptr=accel_ptr,
        output_path=HAWQ_LATENCY_TABLE_JSON,
        search_modes=(MODE_FP16, MODE_INT8, MODE_INT4),
        mode_name_map=MODE_NAME,
        group_k=args.group_k,
        warmup_runs=HAWQ_LATENCY_PROFILE_WARMUP,
        repeat_runs=HAWQ_LATENCY_PROFILE_REPEAT,
        arch="bert-base",
        print_summary=True,
    )


def build_hawq_config_map(model, model_inputs, args):
    layer_specs = collect_linear_layer_specs(
        model=model,
        layer_suffixes=LAYER_SUFFIXES,
        batch_size=int(model_inputs["input_ids"].shape[0]),
        seq_len=int(model_inputs["input_ids"].shape[1]),
    )

    if HAWQ_BUDGET_KIND == "latency_proxy":
        sum_macs = sum(int(spec["macs"]) for spec in layer_specs)
        latency_coeffs = parse_latency_proxy_coeffs(HAWQ_LATENCY_PROXY_COEFFS)
        print(
            "[HAWQ] latency_proxy baseline budget: "
            f"FP16={float(sum_macs) * latency_coeffs[MODE_FP16]:.3f}, "
            f"INT8={float(sum_macs) * latency_coeffs[MODE_INT8]:.3f}, "
            f"INT4={float(sum_macs) * latency_coeffs[MODE_INT4]:.3f}"
        )

    solution = solve_hawq_ilp_from_layer_specs(
        layer_specs=layer_specs,
        hawq_metrics_json=HAWQ_METRICS_JSON,
        budget=args.hawq_budget,
        budget_kind=HAWQ_BUDGET_KIND,
        latency_table_json=HAWQ_LATENCY_TABLE_JSON,
        latency_proxy_coeffs_spec=HAWQ_LATENCY_PROXY_COEFFS,
        search_modes=(MODE_FP16, MODE_INT8, MODE_INT4),
        mode_name_map=MODE_NAME,
        mode_bits_map=MODE_BITS,
        summary_title="HAWQ-V3 ILP Search",
    )
    return dict(solution["selected_modes"])


def print_run_config(args):
    print("================== Run Config ==================")
    print(f"PCI Address      : {args.pci}")
    print(f"Model Load Mode  : {args.load_mode}")
    print(f"Config Preset    : {args.config}")
    print(f"Group K          : {args.group_k}")
    print(f"Profiler Enabled : {PROFILE_ENABLED}")
    print(f"Eval Mode        : {args.eval_mode}")

    if args.eval_mode == "single":
        print(f"Input Text       : {args.text}")
    else:
        dataset_desc = f"local={DATASET_LOCAL_PATH}" if DATASET_LOCAL_PATH else f"{DATASET_NAME}/{DATASET_CONFIG}"
        print(
            f"Dataset          : {dataset_desc} [{DATASET_SPLIT}], "
            f"max_samples={MAX_SAMPLES}, batch_size={BATCH_SIZE}, max_length={MAX_LENGTH}"
        )
    if args.config == "hawq_ilp":
        print(f"HAWQ Metrics JSON: {HAWQ_METRICS_JSON}")
        print(f"HAWQ Budget Kind : {HAWQ_BUDGET_KIND}")
        print(f"HAWQ Budget      : {args.hawq_budget}")
        if HAWQ_BUDGET_KIND == "hw_latency":
            print(f"HAWQ Latency JSON: {HAWQ_LATENCY_TABLE_JSON}")
            print(
                f"HAWQ Profile     : batches={HAWQ_LATENCY_PROFILE_BATCHES}, "
                f"warmup={HAWQ_LATENCY_PROFILE_WARMUP}, repeat={HAWQ_LATENCY_PROFILE_REPEAT}, "
                f"rebuild={HAWQ_REBUILD_LATENCY_TABLE}"
            )
        elif HAWQ_BUDGET_KIND == "latency_proxy":
            print(f"HAWQ Proxy Coeffs: {HAWQ_LATENCY_PROXY_COEFFS}")


def prepare_model_inputs(args, tokenizer, eval_dataset, dataset_text_column):
    if args.eval_mode == "single":
        print(f"\nInput = '{args.text}'")
        inputs = tokenizer(args.text, return_tensors="pt")
        return {k: v for k, v in inputs.items()}

    probe_count = min(max(BATCH_SIZE, 1), len(eval_dataset))
    probe_rows = eval_dataset[:probe_count]
    return tokenizer(
        probe_rows[dataset_text_column],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
    )


def main():
    args = parse_args()
    configure_hf_environment(args.load_mode)
    print_run_config(args)

    accel_ptr = accel_ip.xmmult_mixed_device_init(args.pci)
    tokenizer, target_model = load_model_and_tokenizer(args.load_mode)

    eval_dataset = None
    dataset_text_column = None
    if args.eval_mode == "dataset":
        eval_dataset, dataset_text_column, has_labels = load_text_classification_dataset(
            dataset_name=DATASET_NAME,
            dataset_config=DATASET_CONFIG,
            split=DATASET_SPLIT,
            text_column=DATASET_TEXT_COLUMN,
            label_column=DATASET_LABEL_COLUMN,
            max_samples=MAX_SAMPLES,
            dataset_local_path=DATASET_LOCAL_PATH,
        )
        print(
            f"[Dataset] Loaded {len(eval_dataset)} samples, "
            f"text_column={dataset_text_column}, labels={'yes' if has_labels else 'no'}"
        )

    # Use current model for one-time calibration scale estimation.
    # calib_sentences = collect_calibration_sentences(
    #     eval_dataset,
    #     text_column=dataset_text_column,
    #     num_sentences=CALIB_SAMPLES,
    #     fallback_sentences=CALIB_SENTENCES,
    # )
    # global_act_scale_demo = compute_demo_activation_scale(target_model, tokenizer, calib_sentences)
    # print(f"Global Activation Scale (Demo): {global_act_scale_demo}")

    model_inputs = prepare_model_inputs(args, tokenizer, eval_dataset, dataset_text_column)
    enable_single_profile = PROFILE_ENABLED and args.eval_mode == "single"

    if args.config == "hawq_ilp":
        maybe_build_hardware_latency_table(
            args=args,
            model=target_model,
            tokenizer=tokenizer,
            eval_dataset=eval_dataset,
            dataset_text_column=dataset_text_column,
            model_inputs=model_inputs,
            accel_ptr=accel_ptr,
        )
        target_config_map = build_hawq_config_map(target_model, model_inputs, args)
    else:
        target_config_map = get_config_map(args.config)

    print("\n================== Target Config ==================")
    print(f"Preset Summary: {summarize_config(target_config_map)}")
    if target_config_map:
        print(f"Replaced Layers: {len(target_config_map)}")
        replace_bert_layers(target_model, target_config_map, accel_ptr, path="", group_k=args.group_k)
    else:
        print("Skip FPGA replacement (config is empty).")
    if enable_single_profile:
        register_bert_qkv_profiling_hooks(target_model)

    if args.eval_mode == "dataset":
        target_metrics = evaluate_text_classification_dataset(
            model=target_model,
            tokenizer=tokenizer,
            dataset=eval_dataset,
            text_column=dataset_text_column,
            label_column=DATASET_LABEL_COLUMN,
            batch_size=BATCH_SIZE,
            max_length=MAX_LENGTH,
            warmup_batches=WARMUP_BATCHES,
        )
        print_text_classification_eval_summary(target_metrics, f"TARGET-{args.config.upper()}")
    else:
        run_inference(
            model=target_model,
            model_inputs=model_inputs,
            tag=f"TARGET-{args.config.upper()}",
            enable_profile=enable_single_profile,
        )


if __name__ == "__main__":
    main()
