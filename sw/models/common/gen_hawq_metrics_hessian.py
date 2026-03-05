import argparse
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from sw.models.common.hawq_ilp import collect_linear_layer_specs
from sw.models.common.hf_dataset_eval import load_text_classification_dataset


# ================== Runtime Defaults ================== #
MODEL_LOAD_MODE = "online"
HF_ENDPOINT = "https://hf-mirror.com"

MODE_BITS = {
    "FP16": 16,
    "INT8": 8,
    "INT4": 4,
}


@dataclass(frozen=True)
class ModelConfig:
    arch: str
    task_type: str
    offline_model_name: str
    online_model_name: str
    layer_suffixes: Tuple[str, ...]
    needs_conv1d_to_linear: bool = False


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
    "gpt2": ModelConfig(
        arch="gpt2",
        task_type="causal_lm",
        offline_model_name="/home/aihuachun/models/gpt2",
        online_model_name="gpt2",
        layer_suffixes=(
            "attn.c_attn",
            "attn.c_proj",
            "mlp.c_fc",
            "mlp.c_proj",
        ),
        needs_conv1d_to_linear=True,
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


def _infer_text_column(column_names):
    preferred = ("sentence", "text", "review", "content")
    for name in preferred:
        if name in column_names:
            return name
    raise KeyError(
        "Could not infer text column automatically. "
        f"Please pass --dataset-text-column. Available columns: {list(column_names)}"
    )


def _load_calibration_texts_from_hf_dataset(
    cfg: ModelConfig,
    dataset_name: str,
    dataset_config: str,
    dataset_split: str,
    dataset_text_column: str,
    dataset_label_column: str,
    max_samples: int,
) -> Tuple[List[str], str]:
    if max_samples <= 0:
        raise ValueError("--max-samples must be > 0")

    if cfg.task_type == "sequence_classification":
        dataset, resolved_text_column, _ = load_text_classification_dataset(
            dataset_name=dataset_name,
            dataset_config=dataset_config,
            split=dataset_split,
            text_column=dataset_text_column,
            label_column=dataset_label_column,
            max_samples=max_samples,
        )
    elif cfg.task_type == "causal_lm":
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "This mode requires `datasets`. Install it first, e.g. `pip install datasets`."
            ) from exc

        dataset = load_dataset(dataset_name, dataset_config, split=dataset_split)
        if len(dataset) == 0:
            raise RuntimeError(f"Dataset split is empty: {dataset_name}/{dataset_config}:{dataset_split}")

        resolved_text_column = dataset_text_column or _infer_text_column(dataset.column_names)
        if resolved_text_column not in dataset.column_names:
            raise KeyError(
                f"Text column `{resolved_text_column}` not found. Available: {dataset.column_names}"
            )

        limit = min(int(max_samples), len(dataset))
        dataset = dataset.select(range(limit))
    else:
        raise ValueError(f"Unsupported task_type for dataset loading: {cfg.task_type}")

    texts: List[str] = []
    for row in dataset:
        text = row.get(resolved_text_column, "")
        if isinstance(text, str):
            text = text.strip()
            if text:
                texts.append(text)
        if len(texts) >= int(max_samples):
            break

    if not texts:
        raise RuntimeError(
            f"No valid non-empty text found in {dataset_name}/{dataset_config}:{dataset_split} "
            f"(column={resolved_text_column})."
        )

    return texts, resolved_text_column


def fake_quantize_tensor_symmetric(t: torch.Tensor, bits: int) -> torch.Tensor:
    if bits == 16:
        return t.detach().to(torch.float16).to(dtype=t.dtype, device=t.device)
    if bits not in (8, 4):
        raise ValueError(f"Unsupported fake quant mode bits: {bits}")

    t_f32 = t.detach().float()
    max_abs = torch.max(torch.abs(t_f32))
    if float(max_abs.item()) == 0.0:
        return torch.zeros_like(t)

    qmax = float((1 << (bits - 1)) - 1)
    scale = max_abs / qmax
    q = torch.clamp(torch.round(t_f32 / scale), -qmax, qmax)
    deq = q * scale
    return deq.to(dtype=t.dtype, device=t.device)


def weight_quant_delta(weight: torch.Tensor, bits: int) -> float:
    quantized_weight = fake_quantize_tensor_symmetric(weight, bits)
    return float(torch.mean((quantized_weight.float() - weight.float()) ** 2).item())


def sample_rademacher_like(t: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    rnd = torch.randint(
        low=0,
        high=2,
        size=t.shape,
        device=t.device,
        dtype=torch.int8,
        generator=generator,
    )
    return rnd.to(dtype=t.dtype).mul_(2.0).add_(-1.0)


def _resolve_output_path(output: str, arch: str) -> str:
    if output:
        return output
    arch_to_folder = {
        "bert-base": "bert_base",
        "bert-large": "bert_large",
        "distilbert": "distilbert",
        "gpt2": "gpt2",
    }
    folder = arch_to_folder.get(arch, "common")
    safe_arch = arch.replace("-", "_")
    return f"sw/models/{folder}/hawq_metrics_{safe_arch}_hessian.json"


def _build_encoded_inputs(tokenizer, texts: List[str], device: torch.device, max_length: int = 0):
    encoded_samples = []
    seq_lens = []
    for text in texts:
        kwargs = {
            "return_tensors": "pt",
            "truncation": True,
        }
        if max_length and max_length > 0:
            kwargs["max_length"] = int(max_length)
        enc = tokenizer(text, **kwargs)
        seq_lens.append(int(enc["input_ids"].shape[1]))
        encoded_samples.append({k: v.to(device) for k, v in enc.items()})
    return encoded_samples, seq_lens


def _make_model_and_tokenizer(cfg: ModelConfig, load_mode: str, model_name_override: str = None):
    try:
        if cfg.arch in ("bert-base", "bert-large"):
            from transformers import BertForSequenceClassification, BertTokenizer

            model_cls = BertForSequenceClassification
            tokenizer_cls = BertTokenizer
        elif cfg.arch == "distilbert":
            from transformers import DistilBertForSequenceClassification, DistilBertTokenizer

            model_cls = DistilBertForSequenceClassification
            tokenizer_cls = DistilBertTokenizer
        elif cfg.arch == "gpt2":
            from transformers import GPT2LMHeadModel, GPT2Tokenizer

            model_cls = GPT2LMHeadModel
            tokenizer_cls = GPT2Tokenizer
        else:
            raise ValueError(f"Unsupported arch: {cfg.arch}")
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency `transformers`. Install required packages first, "
            "e.g. `pip install transformers torch`."
        ) from exc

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
    model_kwargs = {
        "local_files_only": local_only,
    }
    # Hessian trace needs double-backward. Fused SDPA/flash attention kernels may not
    # implement higher-order gradients on some CPU builds.
    model_kwargs["attn_implementation"] = "eager"
    try:
        model = model_cls.from_pretrained(model_name, **model_kwargs)
        print("[Model] Attention backend forced to eager for Hessian stability.")
    except TypeError:
        model_kwargs.pop("attn_implementation", None)
        model = model_cls.from_pretrained(model_name, **model_kwargs)
        if hasattr(model, "config"):
            if hasattr(model.config, "_attn_implementation"):
                model.config._attn_implementation = "eager"
            if hasattr(model.config, "attn_implementation"):
                model.config.attn_implementation = "eager"
        print("[Model][WARN] transformers does not accept `attn_implementation` in from_pretrained; "
              "set config attention backend to eager as fallback.")

    if cfg.arch == "gpt2" and tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()
    return model_name, tokenizer, model


def _convert_hf_conv1d_to_linear(model, path: str = "", verbose: bool = True) -> int:
    try:
        from transformers.pytorch_utils import Conv1D as HFConv1D
    except Exception:
        return 0

    converted = 0
    for name, module in model.named_children():
        curr_path = f"{path}.{name}" if path else name

        if isinstance(module, HFConv1D):
            in_features, out_features = module.weight.shape
            linear = torch.nn.Linear(
                int(in_features),
                int(out_features),
                bias=(module.bias is not None),
            ).to(device=module.weight.device, dtype=module.weight.dtype)

            with torch.no_grad():
                linear.weight.copy_(module.weight.data.t().contiguous())
                if module.bias is not None:
                    linear.bias.copy_(module.bias.data)

            linear.train(module.training)
            setattr(model, name, linear)
            converted += 1
            if verbose:
                print(
                    f"Converted {curr_path} from HF Conv1D to nn.Linear "
                    f"({in_features} -> {out_features})"
                )
        else:
            converted += _convert_hf_conv1d_to_linear(module, curr_path, verbose=verbose)

    return converted


def _build_calibration_loss(model, sample_inputs: dict, task_type: str) -> torch.Tensor:
    outputs = model(**sample_inputs)
    logits = outputs.logits

    if task_type == "sequence_classification":
        pseudo_targets = torch.argmax(logits.detach(), dim=-1)
        return F.cross_entropy(logits, pseudo_targets)

    if task_type == "causal_lm":
        input_ids = sample_inputs.get("input_ids")
        if input_ids is None:
            raise KeyError("Causal LM mode requires `input_ids` in sample inputs.")
        if logits.shape[1] < 2:
            raise RuntimeError("Need sequence length >= 2 for causal LM calibration loss.")
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="mean",
        )

    raise ValueError(f"Unsupported task_type: {task_type}")


def estimate_hessian_trace_per_layer(
    model,
    layer_weights: Dict[str, torch.nn.Parameter],
    encoded_samples: List[dict],
    task_type: str,
    trace_samples: int,
    generator: torch.Generator,
) -> Dict[str, float]:
    if trace_samples <= 0:
        raise ValueError("trace_samples must be >= 1")

    layer_names = list(layer_weights.keys())
    trace_acc = {name: 0.0 for name in layer_names}
    estimates = 0

    for sample_idx, sample in enumerate(encoded_samples, start=1):
        print(f"[Trace] Sample {sample_idx}/{len(encoded_samples)}")
        model.zero_grad(set_to_none=True)
        loss = _build_calibration_loss(model, sample, task_type=task_type)

        for layer_idx, layer_name in enumerate(layer_names, start=1):
            param = layer_weights[layer_name]
            grad = torch.autograd.grad(
                loss,
                param,
                create_graph=True,
                retain_graph=True,
            )[0]

            layer_trace_sum = 0.0
            for trace_idx in range(trace_samples):
                v = sample_rademacher_like(param, generator)
                gv = torch.sum(grad * v)
                keep_graph = not (
                    layer_idx == len(layer_names) and trace_idx == trace_samples - 1
                )
                hv = torch.autograd.grad(
                    gv,
                    param,
                    retain_graph=keep_graph,
                )[0]
                layer_trace_sum += float(torch.sum(v * hv).detach().cpu().item())

            trace_acc[layer_name] += layer_trace_sum / float(trace_samples)

        estimates += 1

    for layer_name in layer_names:
        val = trace_acc[layer_name] / float(max(estimates, 1))
        if val < 0.0:
            if val >= -1e-6:
                val = 0.0
            else:
                print(
                    f"[WARN] Negative Hessian trace estimate for {layer_name}: {val:.6e}; "
                    "clamping to 0.0."
                )
                val = 0.0
        trace_acc[layer_name] = float(val)

    return trace_acc


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate HAWQ-compatible JSON with per-layer Hessian trace and "
            "quantization delta for Transformer models."
        )
    )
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
        help="Output JSON path. Default: hawq_metrics_<arch>_hessian.json",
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
        help="Optional override for HF model name/path.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="HF datasets dataset name. Defaults: glue (sequence classification), wikitext (causal LM).",
    )
    parser.add_argument(
        "--dataset-config",
        type=str,
        default=None,
        help="HF datasets config/subset name. Defaults: sst2 (sequence classification), wikitext-2-raw-v1 (causal LM).",
    )
    parser.add_argument(
        "--dataset-split",
        type=str,
        default="train",
        help="HF datasets split used for Hessian calibration text sampling.",
    )
    parser.add_argument(
        "--dataset-text-column",
        type=str,
        default=None,
        help="Text column name. Auto-infer if omitted.",
    )
    parser.add_argument(
        "--dataset-label-column",
        type=str,
        default="label",
        help="Label column name used by sequence classification dataset filtering.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=64,
        help="Number of calibration texts sampled from HF dataset.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=128,
        help="Tokenizer truncation length (0 means tokenizer default).",
    )
    parser.add_argument(
        "--trace-samples",
        type=int,
        default=1,
        help="Hutchinson vectors per calibration sample.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device, e.g. cpu / cuda / cuda:0.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed for reproducible trace estimation.",
    )
    parser.add_argument(
        "--include-fp16-delta",
        action="store_true",
        help="Also measure FP16 weight delta; default FP16 delta is 0.0.",
    )
    parser.add_argument(
        "--cost-seq-len",
        type=int,
        default=0,
        help="Representative seq_len used only for metadata MACs (0 means avg tokenized length rounded).",
    )
    parser.add_argument(
        "--disable-conv1d-convert",
        action="store_true",
        help="Disable automatic HF Conv1D -> nn.Linear conversion (relevant to GPT-2).",
    )
    args = parser.parse_args()

    t0 = time.time()
    cfg = MODEL_CONFIGS[args.arch]
    output_path = _resolve_output_path(args.output, cfg.arch)
    if cfg.task_type == "sequence_classification":
        dataset_name = args.dataset_name or "glue"
        dataset_config = args.dataset_config or "sst2"
    else:
        dataset_name = args.dataset_name or "wikitext"
        dataset_config = args.dataset_config or "wikitext-2-raw-v1"

    configure_hf_environment(args.load_mode)
    seed_everything(args.seed)
    device = torch.device(args.device)
    gen = torch.Generator(device=device.type if device.type in ("cpu", "cuda") else "cpu")
    gen.manual_seed(args.seed)

    print("================== HAWQ Hessian Metrics Gen ==================")
    print(f"Arch             : {cfg.arch}")
    print(f"Output Path      : {output_path}")
    print(f"Load Mode        : {args.load_mode}")
    print(f"Device           : {device}")
    print(f"Trace Samples    : {args.trace_samples}")
    print(f"Dataset          : {dataset_name}/{dataset_config} [{args.dataset_split}]")
    print(f"Dataset Text Col : {args.dataset_text_column or 'auto'}")
    print(f"Max Samples      : {args.max_samples}")
    print(f"Max Length       : {args.max_length}")

    texts, resolved_text_column = _load_calibration_texts_from_hf_dataset(
        cfg=cfg,
        dataset_name=dataset_name,
        dataset_config=dataset_config,
        dataset_split=args.dataset_split,
        dataset_text_column=args.dataset_text_column,
        dataset_label_column=args.dataset_label_column,
        max_samples=args.max_samples,
    )
    resolved_model_name, tokenizer, model = _make_model_and_tokenizer(
        cfg=cfg,
        load_mode=args.load_mode,
        model_name_override=args.model_name,
    )
    model.to(device)
    model.eval()

    if cfg.needs_conv1d_to_linear and not args.disable_conv1d_convert:
        converted = _convert_hf_conv1d_to_linear(model, verbose=True)
        print(f"[Model] Converted HF Conv1D -> nn.Linear modules: {converted}")

    encoded_samples, seq_lens = _build_encoded_inputs(
        tokenizer=tokenizer,
        texts=texts,
        device=device,
        max_length=args.max_length,
    )
    avg_seq_len = int(round(sum(seq_lens) / max(len(seq_lens), 1)))
    cost_seq_len = int(args.cost_seq_len) if args.cost_seq_len and args.cost_seq_len > 0 else avg_seq_len

    print(f"Calibration Samples: {len(texts)}")
    print(f"Resolved Text Col  : {resolved_text_column}")
    print(f"Token Lengths      : min={min(seq_lens)}, avg={avg_seq_len}, max={max(seq_lens)}")

    layer_specs = collect_linear_layer_specs(
        model=model,
        layer_suffixes=cfg.layer_suffixes,
        batch_size=1,
        seq_len=cost_seq_len,
    )
    if not layer_specs:
        raise RuntimeError(
            f"No candidate linear layers found for arch={cfg.arch}. "
            "Check layer suffix configuration and model conversion."
        )
    print(f"Candidate Layers   : {len(layer_specs)}")

    named_modules = dict(model.named_modules())
    layer_weights: Dict[str, torch.nn.Parameter] = {}
    for spec in layer_specs:
        layer_name = spec["name"]
        module = named_modules.get(layer_name)
        if not isinstance(module, torch.nn.Linear):
            raise TypeError(f"Layer `{layer_name}` is not nn.Linear at runtime.")
        layer_weights[layer_name] = module.weight

    traces = estimate_hessian_trace_per_layer(
        model=model,
        layer_weights=layer_weights,
        encoded_samples=encoded_samples,
        task_type=cfg.task_type,
        trace_samples=args.trace_samples,
        generator=gen,
    )

    layers_json: Dict[str, dict] = {}
    for idx, spec in enumerate(layer_specs, start=1):
        layer_name = spec["name"]
        weight = layer_weights[layer_name].detach()
        trace_val = float(traces[layer_name])

        delta_fp16 = 0.0
        if args.include_fp16_delta:
            delta_fp16 = weight_quant_delta(weight, MODE_BITS["FP16"])
        delta_int8 = weight_quant_delta(weight, MODE_BITS["INT8"])
        delta_int4 = weight_quant_delta(weight, MODE_BITS["INT4"])

        scores = {
            "FP16": float(trace_val * delta_fp16),
            "INT8": float(trace_val * delta_int8),
            "INT4": float(trace_val * delta_int4),
        }
        deltas = {
            "FP16": float(delta_fp16),
            "INT8": float(delta_int8),
            "INT4": float(delta_int4),
        }

        layers_json[layer_name] = {
            "hessian_trace": float(trace_val),
            "delta": deltas,
            "scores": scores,
            "metadata": {
                "weight_params": int(spec["weight_params"]),
                "macs": int(spec["macs"]),
                "in_features": int(spec["in_features"]),
                "out_features": int(spec["out_features"]),
            },
        }

        print(
            f"[{idx:03d}/{len(layer_specs)}] {layer_name}: "
            f"trace={trace_val:.6e}, delta(INT8)={delta_int8:.6e}, delta(INT4)={delta_int4:.6e}"
        )

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    output_payload = {
        "meta": {
            "generator": "gen_hawq_metrics_hessian.py",
            "method": "hutchinson_hessian_trace_plus_weight_delta",
            "arch": cfg.arch,
            "task_type": cfg.task_type,
            "model_name": resolved_model_name,
            "load_mode": args.load_mode,
            "dataset_name": dataset_name,
            "dataset_config": dataset_config,
            "dataset_split": args.dataset_split,
            "dataset_text_column": resolved_text_column,
            "calibration_samples": len(texts),
            "token_length_min": int(min(seq_lens)),
            "token_length_avg": int(avg_seq_len),
            "token_length_max": int(max(seq_lens)),
            "cost_seq_len": int(cost_seq_len),
            "trace_samples": int(args.trace_samples),
            "seed": int(args.seed),
            "modes": ["FP16", "INT8", "INT4"],
            "fp16_delta_measured": bool(args.include_fp16_delta),
            "elapsed_seconds": float(time.time() - t0),
        },
        "layers": layers_json,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)

    print(f"\nSaved HAWQ metrics JSON to: {output_path}")
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
