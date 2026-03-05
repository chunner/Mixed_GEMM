import argparse
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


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


def _infer_text_column(column_names):
    preferred = ("sentence", "text", "review", "content")
    for name in preferred:
        if name in column_names:
            return name
    raise KeyError(
        "Could not infer text column automatically. "
        f"Please set --dataset-text-column. Available: {list(column_names)}"
    )


def load_text_classification_dataset(
    dataset_name: str,
    dataset_config: str,
    split: str,
    text_column: str,
    label_column: str,
    max_samples: int,
):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Please install `datasets`: pip install datasets") from exc

    dataset = load_dataset(dataset_name, dataset_config, split=split)
    if len(dataset) == 0:
        raise RuntimeError(f"Dataset split is empty: {dataset_name}/{dataset_config}:{split}")

    resolved_text_column = text_column or _infer_text_column(dataset.column_names)
    if resolved_text_column not in dataset.column_names:
        raise KeyError(f"Text column `{resolved_text_column}` not found: {dataset.column_names}")

    has_labels = label_column in dataset.column_names
    if has_labels:
        keep_indices = []
        for idx, label in enumerate(dataset[label_column]):
            if label is None:
                continue
            try:
                label_int = int(label)
            except (TypeError, ValueError):
                continue
            if label_int < 0:
                continue
            keep_indices.append(idx)
        if len(keep_indices) != len(dataset):
            dataset = dataset.select(keep_indices)

    if max_samples and max_samples > 0:
        dataset = dataset.select(range(min(int(max_samples), len(dataset))))

    return dataset, resolved_text_column, has_labels


def _make_model_and_tokenizer(cfg: ModelConfig, load_mode: str, model_name_override: str):
    try:
        if cfg.arch == "bert-base":
            from transformers import BertForSequenceClassification, BertTokenizer

            model_cls = BertForSequenceClassification
            tokenizer_cls = BertTokenizer
        elif cfg.arch == "distilbert":
            from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

            model_cls = DistilBertForSequenceClassification
            tokenizer_cls = DistilBertTokenizer
        else:
            raise ValueError(f"Unsupported arch: {cfg.arch}")
    except ImportError as exc:
        raise RuntimeError("Please install `transformers`: pip install transformers") from exc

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

    print(f"[Model] arch={cfg.arch}, source={model_name}, local_only={local_only}")
    tokenizer = tokenizer_cls.from_pretrained(model_name, local_files_only=local_only)
    model = model_cls.from_pretrained(model_name, local_files_only=local_only)
    model.eval()
    return model_name, tokenizer, model


def _quant_dequant_tensorwise(x: torch.Tensor, bits: int) -> torch.Tensor:
    if bits >= 16:
        return x.float()
    if bits <= 0:
        raise ValueError(f"Invalid bits: {bits}")

    x_f = x.float()
    qmax = float((1 << (bits - 1)) - 1)
    qmin = -qmax - 1.0

    max_abs = torch.max(torch.abs(x_f))
    if float(max_abs.item()) == 0.0:
        return torch.zeros_like(x_f)
    scale = max_abs / qmax
    q = torch.clamp(torch.round(x_f / scale), qmin, qmax)
    return q * scale


def _quant_dequant_groupwise_lastdim_2d(x: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    if bits >= 16:
        return x.float()
    if bits <= 0:
        raise ValueError(f"Invalid bits: {bits}")
    if group_size <= 0:
        raise ValueError("group_size must be > 0")

    x_f = x.float()
    rows, k = x_f.shape
    out = torch.empty_like(x_f)

    qmax = float((1 << (bits - 1)) - 1)
    qmin = -qmax - 1.0

    for start in range(0, k, group_size):
        end = min(start + group_size, k)
        block = x_f[:, start:end]
        max_abs = torch.max(torch.abs(block), dim=1, keepdim=True).values
        safe_scale = torch.where(max_abs > 0.0, max_abs / qmax, torch.ones_like(max_abs))
        q = torch.clamp(torch.round(block / safe_scale), qmin, qmax)
        out[:, start:end] = q * safe_scale

    return out


class SoftQuantLinear(nn.Module):
    def __init__(
        self,
        original_linear: nn.Linear,
        weight_bits: int,
        act_bits: int,
        weight_granularity: str,
        act_granularity: str,
        group_size: int,
    ):
        super().__init__()
        self.in_features = int(original_linear.in_features)
        self.out_features = int(original_linear.out_features)
        self.weight = nn.Parameter(original_linear.weight.detach().clone(), requires_grad=False)
        if original_linear.bias is not None:
            self.bias = nn.Parameter(original_linear.bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

        self.weight_bits = int(weight_bits)
        self.act_bits = int(act_bits)
        self.weight_granularity = str(weight_granularity)
        self.act_granularity = str(act_granularity)
        self.group_size = int(group_size)

    def _quant_act(self, x_2d: torch.Tensor) -> torch.Tensor:
        if self.act_granularity == "tensor":
            return _quant_dequant_tensorwise(x_2d, self.act_bits)
        if self.act_granularity == "group_k":
            return _quant_dequant_groupwise_lastdim_2d(x_2d, self.act_bits, self.group_size)
        raise ValueError(f"Unsupported act granularity: {self.act_granularity}")

    def _quant_weight(self, w_out_by_k: torch.Tensor) -> torch.Tensor:
        if self.weight_granularity == "tensor":
            return _quant_dequant_tensorwise(w_out_by_k, self.weight_bits)
        if self.weight_granularity == "group_k":
            return _quant_dequant_groupwise_lastdim_2d(w_out_by_k, self.weight_bits, self.group_size)
        raise ValueError(f"Unsupported weight granularity: {self.weight_granularity}")

    def forward(self, x):
        orig_shape = x.shape
        if x.dim() == 3:
            x_2d = x.reshape(-1, orig_shape[-1])
        else:
            x_2d = x

        x_q = self._quant_act(x_2d)
        w_q = self._quant_weight(self.weight)
        out = x_q.matmul(w_q.t())
        if self.bias is not None:
            out = out + self.bias

        if len(orig_shape) == 3:
            out = out.reshape(orig_shape[0], orig_shape[1], self.out_features)
        return out


def _replace_module_by_path(root: nn.Module, module_path: str, new_module: nn.Module):
    parts = module_path.split(".")
    parent = root
    for name in parts[:-1]:
        parent = getattr(parent, name)
    setattr(parent, parts[-1], new_module)


def replace_candidate_linears_with_soft_quant(
    model: nn.Module,
    layer_suffixes: Tuple[str, ...],
    weight_bits: int,
    act_bits: int,
    weight_granularity: str,
    act_granularity: str,
    group_size: int,
) -> int:
    replacements: List[Tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if not name.endswith(layer_suffixes):
            continue
        replacements.append((name, module))

    for name, module in replacements:
        sq = SoftQuantLinear(
            original_linear=module,
            weight_bits=weight_bits,
            act_bits=act_bits,
            weight_granularity=weight_granularity,
            act_granularity=act_granularity,
            group_size=group_size,
        )
        _replace_module_by_path(model, name, sq)

    return len(replacements)


def evaluate_text_classification_dataset(
    model,
    tokenizer,
    dataset,
    text_column: str,
    label_column: str,
    batch_size: int,
    max_length: int,
):
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")

    total = 0
    correct = 0
    total_infer_s = 0.0
    total_tokenize_s = 0.0
    total_tokens = 0

    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            end = min(start + batch_size, len(dataset))
            rows = dataset[start:end]
            texts = rows[text_column]
            labels = torch.tensor([int(x) for x in rows[label_column]], dtype=torch.long)

            t0 = time.perf_counter()
            model_inputs = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            total_tokenize_s += (time.perf_counter() - t0)

            if "attention_mask" in model_inputs:
                total_tokens += int(model_inputs["attention_mask"].sum().item())
            else:
                total_tokens += int(model_inputs["input_ids"].numel())

            t1 = time.perf_counter()
            logits = model(**model_inputs).logits
            total_infer_s += (time.perf_counter() - t1)

            preds = torch.argmax(logits, dim=-1).cpu()
            correct += int((preds == labels).sum().item())
            total += int(labels.numel())

    acc = float(correct / total) if total > 0 else 0.0
    sps = float(total / total_infer_s) if total_infer_s > 0 else 0.0
    tps = float(total_tokens / total_infer_s) if total_infer_s > 0 else 0.0
    return {
        "accuracy": acc,
        "correct": int(correct),
        "total": int(total),
        "infer_total_time_s": float(total_infer_s),
        "tokenize_total_time_s": float(total_tokenize_s),
        "samples_per_sec": sps,
        "tokens_per_sec": tps,
    }


def print_metrics(tag: str, metrics: dict):
    print(f"\n[{tag}]")
    print(f"accuracy      : {metrics['accuracy']:.4f} ({metrics['correct']}/{metrics['total']})")
    print(f"infer_time_s  : {metrics['infer_total_time_s']:.6f}")
    print(f"tokenize_s    : {metrics['tokenize_total_time_s']:.6f}")
    print(f"samples/s     : {metrics['samples_per_sec']:.3f}")
    print(f"tokens/s      : {metrics['tokens_per_sec']:.3f}")


def run_one_experiment(
    cfg: ModelConfig,
    load_mode: str,
    model_name_override: str,
    dataset,
    text_column: str,
    label_column: str,
    batch_size: int,
    max_length: int,
    quant_scheme: str,
    weight_bits: int,
    act_bits: int,
    group_size: int,
):
    _, tokenizer, model = _make_model_and_tokenizer(
        cfg=cfg,
        load_mode=load_mode,
        model_name_override=model_name_override,
    )

    if quant_scheme == "fp32":
        replaced = 0
    elif quant_scheme == "tensor":
        replaced = replace_candidate_linears_with_soft_quant(
            model=model,
            layer_suffixes=cfg.layer_suffixes,
            weight_bits=weight_bits,
            act_bits=act_bits,
            weight_granularity="tensor",
            act_granularity="tensor",
            group_size=group_size,
        )
    elif quant_scheme == "group_k":
        replaced = replace_candidate_linears_with_soft_quant(
            model=model,
            layer_suffixes=cfg.layer_suffixes,
            weight_bits=weight_bits,
            act_bits=act_bits,
            weight_granularity="group_k",
            act_granularity="group_k",
            group_size=group_size,
        )
    else:
        raise ValueError(f"Unsupported quant scheme: {quant_scheme}")

    print(f"[{quant_scheme}] replaced layers: {replaced}")
    return evaluate_text_classification_dataset(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        text_column=text_column,
        label_column=label_column,
        batch_size=batch_size,
        max_length=max_length,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Pure-CPU software quantization comparison: per-tensor vs K-group-wise scale."
    )
    parser.add_argument("--arch", type=str, default="bert-base", choices=sorted(MODEL_CONFIGS.keys()))
    parser.add_argument("--load-mode", type=str, default="online", choices=["online", "offline"])
    parser.add_argument("--model-name", type=str, default=None, help="Optional model override path/name.")
    parser.add_argument("--dataset-name", type=str, default="glue")
    parser.add_argument("--dataset-config", type=str, default="sst2")
    parser.add_argument("--dataset-split", type=str, default="validation")
    parser.add_argument("--dataset-text-column", type=str, default=None)
    parser.add_argument("--dataset-label-column", type=str, default="label")
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--weight-bits", type=int, default=4, help="Weight quant bits, e.g. 8 or 4.")
    parser.add_argument("--act-bits", type=int, default=4, help="Activation quant bits, e.g. 8 or 4.")
    parser.add_argument("--group-size", type=int, default=64, help="K-group size for group-wise quantization.")
    parser.add_argument(
        "--schemes",
        type=str,
        default="fp32,tensor,group_k",
        help="Comma-separated experiments from {fp32,tensor,group_k}.",
    )
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    if args.weight_bits not in (4, 8, 16):
        raise ValueError("--weight-bits must be one of {4,8,16}")
    if args.act_bits not in (4, 8, 16):
        raise ValueError("--act-bits must be one of {4,8,16}")

    configure_hf_environment(args.load_mode)
    seed_everything(args.seed)
    cfg = MODEL_CONFIGS[args.arch]

    print("================== Soft Quant Eval (CPU only) ==================")
    print(f"Arch             : {cfg.arch}")
    print(f"Load Mode        : {args.load_mode}")
    print(f"Dataset          : {args.dataset_name}/{args.dataset_config} [{args.dataset_split}]")
    print(f"Max Samples      : {args.max_samples}")
    print(f"Batch Size       : {args.batch_size}")
    print(f"Max Length       : {args.max_length}")
    print(f"Weight Bits      : {args.weight_bits}")
    print(f"Act Bits         : {args.act_bits}")
    print(f"Group Size (K)   : {args.group_size}")

    dataset, text_column, has_labels = load_text_classification_dataset(
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        split=args.dataset_split,
        text_column=args.dataset_text_column,
        label_column=args.dataset_label_column,
        max_samples=args.max_samples,
    )
    if not has_labels:
        raise RuntimeError(
            f"Dataset split has no `{args.dataset_label_column}` labels; this script expects labeled eval."
        )
    print(f"Loaded Samples   : {len(dataset)}")
    print(f"Text Column      : {text_column}")

    schemes = [s.strip() for s in str(args.schemes).split(",") if s.strip()]
    valid = {"fp32", "tensor", "group_k"}
    for s in schemes:
        if s not in valid:
            raise ValueError(f"Invalid scheme: {s}, valid={sorted(valid)}")

    results = {}
    t_start = time.time()
    for scheme in schemes:
        print(f"\n--- Running scheme: {scheme} ---")
        metrics = run_one_experiment(
            cfg=cfg,
            load_mode=args.load_mode,
            model_name_override=args.model_name,
            dataset=dataset,
            text_column=text_column,
            label_column=args.dataset_label_column,
            batch_size=args.batch_size,
            max_length=args.max_length,
            quant_scheme=scheme,
            weight_bits=args.weight_bits,
            act_bits=args.act_bits,
            group_size=args.group_size,
        )
        results[scheme] = metrics
        print_metrics(scheme, metrics)

    print("\n================== Summary ==================")
    print("scheme        accuracy    delta_vs_tensor")
    tensor_acc = results.get("tensor", {}).get("accuracy")
    for scheme in schemes:
        acc = results[scheme]["accuracy"]
        if tensor_acc is None:
            delta = 0.0
        else:
            delta = acc - float(tensor_acc)
        print(f"{scheme:<12} {acc:>8.4f}   {delta:+.4f}")

    print(f"\nElapsed: {time.time() - t_start:.2f}s")


if __name__ == "__main__":
    main()
