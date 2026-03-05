import argparse
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from sw.driver.python_api import accel_ip
from sw.driver.python_api.tool import FPGALinear, MODE_FP16, MODE_INT4, MODE_INT8, replace_linear_layers
from sw.models.common.hawq_ilp import collect_linear_layer_specs
from sw.models.common.hf_dataset_eval import load_text_classification_dataset


MODEL_LOAD_MODE = "online"
HF_ENDPOINT = "https://hf-mirror.com"


@dataclass(frozen=True)
class ModelConfig:
    arch: str
    task_type: str
    offline_model_name: str
    online_model_name: str
    layer_suffixes: Tuple[str, ...]


MODEL_CONFIGS: Dict[str, ModelConfig] = {
    "bert-base": ModelConfig(
        arch="bert-base",
        task_type="sequence_classification",
        offline_model_name="/home/aihuachun/models/bert_base_sst2",
        online_model_name="textattack/bert-base-uncased-SST-2",
        layer_suffixes=(
            "attention.self.query",
            "attention.self.key",
            "attention.self.value",
            "attention.output.dense",
            "intermediate.dense",
            "output.dense",
        ),
    ),
    "bert-large": ModelConfig(
        arch="bert-large",
        task_type="sequence_classification",
        offline_model_name="/home/aihuachun/models/bert_large_uncased",
        online_model_name="assemblyai/bert-large-uncased-sst2",
        layer_suffixes=(
            "attention.self.query",
            "attention.self.key",
            "attention.self.value",
            "attention.output.dense",
            "intermediate.dense",
            "output.dense",
        ),
    ),
    "distilbert": ModelConfig(
        arch="distilbert",
        task_type="sequence_classification",
        offline_model_name="/home/aihuachun/models/distilbert_sst2",
        online_model_name="distilbert-base-uncased-finetuned-sst-2-english",
        layer_suffixes=(
            "attention.q_lin",
            "attention.k_lin",
            "attention.v_lin",
            "attention.out_lin",
            "ffn.lin1",
            "ffn.lin2",
        ),
    ),
}


def configure_hf_environment(load_mode: str):
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
    if load_mode == "offline":
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        os.environ.pop("HF_HUB_OFFLINE", None)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_output_path(output: str, arch: str) -> str:
    if output:
        return output
    safe_arch = arch.replace("-", "_")
    return f"driver/src/app/hawq_metrics_{safe_arch}_hil.json"


def _load_model_and_tokenizer(cfg: ModelConfig, load_mode: str, model_name_override: Optional[str]):
    if cfg.arch in ("bert-base", "bert-large"):
        from transformers import BertForSequenceClassification, BertTokenizer

        model_cls = BertForSequenceClassification
        tokenizer_cls = BertTokenizer
    elif cfg.arch == "distilbert":
        from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

        model_cls = DistilBertForSequenceClassification
        tokenizer_cls = DistilBertTokenizer
    else:
        raise ValueError(f"Unsupported arch: {cfg.arch}")

    if load_mode == "offline":
        model_name = cfg.offline_model_name
        local_only = True
    elif load_mode == "online":
        model_name = cfg.online_model_name
        local_only = False
    else:
        raise ValueError(f"Unsupported load mode: {load_mode}")

    if model_name_override:
        model_name = model_name_override
        local_only = (load_mode == "offline")

    print(f"[Model] arch={cfg.arch}, load_mode={load_mode}, source={model_name}")
    tokenizer = tokenizer_cls.from_pretrained(model_name, local_files_only=local_only)
    model = model_cls.from_pretrained(model_name, local_files_only=local_only)
    model.eval()
    return model_name, tokenizer, model


def _build_batches(
    dataset,
    tokenizer,
    text_column: str,
    label_column: str,
    batch_size: int,
    max_length: int,
    device: torch.device,
):
    batches = []
    sample_lengths: List[int] = []
    total_samples = len(dataset)
    has_labels = label_column in dataset.column_names

    for start in range(0, total_samples, batch_size):
        end = min(start + batch_size, total_samples)
        rows = dataset[start:end]
        texts = rows[text_column]
        model_inputs = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        if "attention_mask" in model_inputs:
            lens = model_inputs["attention_mask"].sum(dim=1).tolist()
            sample_lengths.extend(int(x) for x in lens)
        else:
            seq_len = int(model_inputs["input_ids"].shape[1])
            sample_lengths.extend([seq_len] * int(model_inputs["input_ids"].shape[0]))

        labels = None
        if has_labels:
            labels = torch.tensor([int(x) for x in rows[label_column]], dtype=torch.long)

        model_inputs = {k: v.to(device) for k, v in model_inputs.items()}
        if labels is not None:
            labels = labels.to(device)

        batches.append(
            {
                "model_inputs": model_inputs,
                "labels": labels,
            }
        )

    return batches, sample_lengths, has_labels


def _build_fp16_config(layer_specs) -> Dict[str, int]:
    return {spec["name"]: MODE_FP16 for spec in layer_specs}


def _run_baseline(model, batches, has_labels: bool):
    base_logits = []
    base_ce = []
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in batches:
            outputs = model(**batch["model_inputs"])
            logits = outputs.logits.detach().cpu()
            base_logits.append(logits)

            labels = batch["labels"]
            if has_labels and labels is not None:
                ce = F.cross_entropy(logits.to(labels.device), labels, reduction="mean")
                base_ce.append(float(ce.item()))
                preds = torch.argmax(logits.to(labels.device), dim=-1)
                correct += int((preds == labels).sum().item())
                total += int(labels.numel())
            else:
                base_ce.append(0.0)

    base_acc = (correct / total) if total > 0 else None
    return base_logits, base_ce, base_acc


def _score_layer_mode(
    model,
    layer_module: FPGALinear,
    target_mode: int,
    batches,
    baseline_logits,
    baseline_ce,
    has_labels: bool,
    score_metric: str,
    hybrid_logit_weight: float,
    clamp_negative: bool,
):
    original_mode = int(layer_module.mode)
    layer_module.mode = int(target_mode)
    layer_module.invalidate_weight_cache()

    sum_score = 0.0
    sum_ce_delta = 0.0
    sum_logit_mse = 0.0
    correct = 0
    total = 0

    try:
        with torch.no_grad():
            for idx, batch in enumerate(batches):
                logits = model(**batch["model_inputs"]).logits
                ref_logits = baseline_logits[idx].to(logits.device)
                logit_mse = float(F.mse_loss(logits, ref_logits, reduction="mean").item())
                sum_logit_mse += logit_mse

                ce_delta = 0.0
                labels = batch["labels"]
                if has_labels and labels is not None:
                    curr_ce = float(F.cross_entropy(logits, labels, reduction="mean").item())
                    ce_delta = curr_ce - float(baseline_ce[idx])
                    preds = torch.argmax(logits, dim=-1)
                    correct += int((preds == labels).sum().item())
                    total += int(labels.numel())
                sum_ce_delta += ce_delta

                if score_metric == "ce_delta":
                    score = ce_delta if has_labels else logit_mse
                elif score_metric == "logit_mse":
                    score = logit_mse
                elif score_metric == "hybrid":
                    ce_term = ce_delta if has_labels else 0.0
                    score = ce_term + float(hybrid_logit_weight) * logit_mse
                else:
                    raise ValueError(f"Unsupported score metric: {score_metric}")

                if clamp_negative and score < 0.0:
                    score = 0.0
                sum_score += float(score)
    finally:
        layer_module.mode = original_mode
        layer_module.invalidate_weight_cache()

    denom = float(max(len(batches), 1))
    return {
        "score": float(sum_score / denom),
        "ce_delta_mean": float(sum_ce_delta / denom),
        "logit_mse_mean": float(sum_logit_mse / denom),
        "accuracy": (float(correct) / float(total)) if total > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate HAWQ metrics via hardware-in-the-loop single-layer scoring."
    )
    parser.add_argument("--pci", type=str, required=True, help="PCI address of FPGA device.")
    parser.add_argument(
        "--arch",
        type=str,
        default="bert-base",
        choices=sorted(MODEL_CONFIGS.keys()),
        help="Model architecture preset.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path. Default: driver/src/app/hawq_metrics_<arch>_hil.json",
    )
    parser.add_argument(
        "--load-mode",
        type=str,
        default=MODEL_LOAD_MODE,
        choices=["offline", "online"],
        help="Model loading mode.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional model name/path override.",
    )
    parser.add_argument("--dataset-name", type=str, default="glue", help="HF datasets dataset name.")
    parser.add_argument("--dataset-config", type=str, default="sst2", help="HF datasets dataset config.")
    parser.add_argument(
        "--dataset-split",
        type=str,
        default="train",
        help="HF datasets split used for scoring (usually train).",
    )
    parser.add_argument(
        "--dataset-local-path",
        type=str,
        default=None,
        help="Optional local dataset path for offline loading.",
    )
    parser.add_argument(
        "--dataset-text-column",
        type=str,
        default=None,
        help="Text column name (auto-infer if omitted).",
    )
    parser.add_argument(
        "--dataset-label-column",
        type=str,
        default="label",
        help="Label column name for CE-delta scoring.",
    )
    parser.add_argument("--max-samples", type=int, default=64, help="Number of samples used for scoring.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for batched scoring.")
    parser.add_argument("--max-length", type=int, default=128, help="Tokenizer max length.")
    parser.add_argument(
        "--cost-seq-len",
        type=int,
        default=0,
        help="Representative seq_len for metadata MACs (0 means average token length).",
    )
    parser.add_argument(
        "--score-metric",
        type=str,
        default="ce_delta",
        choices=["ce_delta", "logit_mse", "hybrid"],
        help="Per-layer objective score metric.",
    )
    parser.add_argument(
        "--hybrid-logit-weight",
        type=float,
        default=1.0,
        help="Weight for logit_mse term when --score-metric=hybrid.",
    )
    parser.add_argument(
        "--allow-negative-score",
        action="store_true",
        help="Allow negative score values (default clamps negatives to 0.0).",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Torch device.")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed.")
    args = parser.parse_args()

    t0 = time.time()
    cfg = MODEL_CONFIGS[args.arch]
    if cfg.task_type != "sequence_classification":
        raise ValueError(f"Current HIL scorer supports sequence classification only, got: {cfg.task_type}")

    configure_hf_environment(args.load_mode)
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type != "cpu":
        raise ValueError("HIL scorer requires --device cpu because FPGA replacement modules run on CPU tensors.")
    output_path = _resolve_output_path(args.output, cfg.arch)

    print("================== HAWQ HIL Metrics Gen ==================")
    print(f"PCI Address      : {args.pci}")
    print(f"Arch             : {cfg.arch}")
    print(f"Output Path      : {output_path}")
    print(f"Load Mode        : {args.load_mode}")
    print(f"Device           : {device}")
    print(f"Dataset          : {args.dataset_name}/{args.dataset_config} [{args.dataset_split}]")
    print(f"Max Samples      : {args.max_samples}")
    print(f"Batch Size       : {args.batch_size}")
    print(f"Score Metric     : {args.score_metric}")

    dataset, text_column, has_labels = load_text_classification_dataset(
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        split=args.dataset_split,
        text_column=args.dataset_text_column,
        label_column=args.dataset_label_column,
        max_samples=args.max_samples,
        dataset_local_path=args.dataset_local_path,
    )
    if not has_labels and args.score_metric == "ce_delta":
        print("[WARN] Dataset has no labels; ce_delta will fallback to logit_mse.")

    resolved_model_name, tokenizer, model = _load_model_and_tokenizer(
        cfg=cfg,
        load_mode=args.load_mode,
        model_name_override=args.model_name,
    )
    model.to(device)
    model.eval()

    batches, sample_lengths, has_labels = _build_batches(
        dataset=dataset,
        tokenizer=tokenizer,
        text_column=text_column,
        label_column=args.dataset_label_column,
        batch_size=int(args.batch_size),
        max_length=int(args.max_length),
        device=device,
    )
    if not batches:
        raise RuntimeError("No batches built from dataset.")

    avg_seq_len = int(round(sum(sample_lengths) / max(len(sample_lengths), 1)))
    cost_seq_len = int(args.cost_seq_len) if int(args.cost_seq_len) > 0 else avg_seq_len
    probe_batch_size = int(batches[0]["model_inputs"]["input_ids"].shape[0])

    layer_specs = collect_linear_layer_specs(
        model=model,
        layer_suffixes=cfg.layer_suffixes,
        batch_size=probe_batch_size,
        seq_len=cost_seq_len,
    )
    if not layer_specs:
        raise RuntimeError(f"No candidate layers found for arch={cfg.arch}.")

    print(f"Loaded Samples    : {len(dataset)}")
    print(f"Resolved Text Col : {text_column}")
    print(f"Token Lengths     : min={min(sample_lengths)}, avg={avg_seq_len}, max={max(sample_lengths)}")
    print(f"Candidate Layers  : {len(layer_specs)}")

    accel_ptr = accel_ip.xmmult_mixed_device_init(args.pci)

    # Replace all candidate layers with FPGA FP16 so baseline and scoring share identical runtime path.
    replace_linear_layers(
        model=model,
        config_map=_build_fp16_config(layer_specs),
        instance_ptr=accel_ptr,
        path="",
    )

    named_modules = dict(model.named_modules())
    fpga_layer_modules: Dict[str, FPGALinear] = {}
    for spec in layer_specs:
        layer_name = spec["name"]
        module = named_modules.get(layer_name)
        if not isinstance(module, FPGALinear):
            raise TypeError(f"Layer `{layer_name}` was not replaced by FPGALinear as expected.")
        fpga_layer_modules[layer_name] = module

    base_logits, base_ce, base_acc = _run_baseline(model=model, batches=batches, has_labels=has_labels)
    if base_acc is not None:
        print(f"Baseline FP16 acc : {base_acc:.4f}")

    mode_name_to_id = {
        "INT8": MODE_INT8,
        "INT4": MODE_INT4,
    }

    layers_json: Dict[str, dict] = {}
    for idx, spec in enumerate(layer_specs, start=1):
        layer_name = spec["name"]
        layer_module = fpga_layer_modules[layer_name]

        scores = {"FP16": 0.0}
        diagnostics = {}
        for mode_name, mode_id in mode_name_to_id.items():
            metrics = _score_layer_mode(
                model=model,
                layer_module=layer_module,
                target_mode=mode_id,
                batches=batches,
                baseline_logits=base_logits,
                baseline_ce=base_ce,
                has_labels=has_labels,
                score_metric=args.score_metric,
                hybrid_logit_weight=args.hybrid_logit_weight,
                clamp_negative=not args.allow_negative_score,
            )
            scores[mode_name] = float(metrics["score"])
            diagnostics[mode_name] = {
                "ce_delta_mean": float(metrics["ce_delta_mean"]),
                "logit_mse_mean": float(metrics["logit_mse_mean"]),
                "accuracy": metrics["accuracy"],
            }

        layers_json[layer_name] = {
            "scores": scores,
            "metadata": {
                "weight_params": int(spec["weight_params"]),
                "macs": int(spec["macs"]),
                "in_features": int(spec["in_features"]),
                "out_features": int(spec["out_features"]),
            },
            "diagnostics": diagnostics,
        }

        print(
            f"[{idx:03d}/{len(layer_specs)}] {layer_name}: "
            f"INT8={scores['INT8']:.6e}, INT4={scores['INT4']:.6e}"
        )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    payload = {
        "meta": {
            "generator": "gen_hawq_metrics_hil.py",
            "method": "hardware_in_the_loop_single_layer_scoring",
            "arch": cfg.arch,
            "task_type": cfg.task_type,
            "model_name": resolved_model_name,
            "load_mode": args.load_mode,
            "dataset_name": args.dataset_name,
            "dataset_config": args.dataset_config,
            "dataset_split": args.dataset_split,
            "dataset_text_column": text_column,
            "dataset_label_column": args.dataset_label_column,
            "dataset_local_path": args.dataset_local_path,
            "samples": int(len(dataset)),
            "batch_size": int(args.batch_size),
            "token_length_min": int(min(sample_lengths)),
            "token_length_avg": int(avg_seq_len),
            "token_length_max": int(max(sample_lengths)),
            "cost_seq_len": int(cost_seq_len),
            "score_metric": args.score_metric,
            "hybrid_logit_weight": float(args.hybrid_logit_weight),
            "negative_score_allowed": bool(args.allow_negative_score),
            "baseline_fp16_accuracy": base_acc,
            "modes": ["FP16", "INT8", "INT4"],
            "elapsed_seconds": float(time.time() - t0),
        },
        "layers": layers_json,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\nSaved HAWQ HIL metrics JSON to: {output_path}")
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
