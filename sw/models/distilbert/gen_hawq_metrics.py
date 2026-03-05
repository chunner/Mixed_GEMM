import argparse
import json
import os
import time
from typing import Dict, List

import torch
import torch.nn.functional as F

from sw.models.common.hawq_ilp import collect_linear_layer_specs


# ================== Runtime Config ================== #
MODEL_LOAD_MODE = "online"
HF_ENDPOINT = "https://hf-mirror.com"

OFFLINE_MODEL_NAME = "/home/aihuachun/models/distilbert_sst2"
ONLINE_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

# DistilBERT transformer linear layers used by Quant_distilBERT.py
LAYER_SUFFIXES = (
    "attention.q_lin",
    "attention.k_lin",
    "attention.v_lin",
    "attention.out_lin",
    "ffn.lin1",
    "ffn.lin2",
)

MODE_BITS = {
    "FP16": 16,
    "INT8": 8,
    "INT4": 4,
}

DEFAULT_CALIB_SENTENCES = [
    "A touching and warm performance with strong emotional payoff.",
    "The plot feels predictable, but the acting keeps it watchable.",
    "An uneven film that starts slow and never fully recovers.",
    "Sharp dialogue and confident direction make this surprisingly fun.",
    "Despite a few clever moments, the pacing drags badly.",
    "A solid sequel that improves the action while keeping the humor.",
    "The visuals are impressive, but the story is forgettable.",
    "A smart and engaging thriller with excellent performances.",
]


def configure_hf_environment(load_mode: str):
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
    if load_mode == "offline":
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
    else:
        os.environ.pop("TRANSFORMERS_OFFLINE", None)
        os.environ.pop("HF_HUB_OFFLINE", None)


configure_hf_environment(MODEL_LOAD_MODE)

from transformers import DistilBertForSequenceClassification, DistilBertTokenizer


def load_model_and_tokenizer(load_mode: str):
    if load_mode == "offline":
        model_name = OFFLINE_MODEL_NAME
        local_only = True
    elif load_mode == "online":
        model_name = ONLINE_MODEL_NAME
        local_only = False
    else:
        raise ValueError(f"Unsupported load mode: {load_mode}")

    print(f"[Model] load_mode={load_mode}, source={model_name}")
    tokenizer = DistilBertTokenizer.from_pretrained(model_name, local_files_only=local_only)
    model = DistilBertForSequenceClassification.from_pretrained(model_name, local_files_only=local_only)
    model.eval()
    return tokenizer, model


def _load_texts_from_file(path: str) -> List[str]:
    """
    Supports:
    - .txt: one sample per line
    - .json: list[str] OR {"texts":[...]}
    - .jsonl: one JSON object per line with `text` field OR raw JSON string line
    """
    ext = os.path.splitext(path)[1].lower()
    texts: List[str] = []

    with open(path, "r", encoding="utf-8") as f:
        if ext == ".txt":
            texts = [line.strip() for line in f if line.strip()]
        elif ext == ".json":
            raw = json.load(f)
            if isinstance(raw, list):
                texts = [str(x).strip() for x in raw if str(x).strip()]
            elif isinstance(raw, dict) and isinstance(raw.get("texts"), list):
                texts = [str(x).strip() for x in raw["texts"] if str(x).strip()]
            else:
                raise ValueError("JSON file must be list[str] or {'texts': [...]} for calibration texts.")
        elif ext == ".jsonl":
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, str):
                    text = obj.strip()
                elif isinstance(obj, dict) and "text" in obj:
                    text = str(obj["text"]).strip()
                else:
                    raise ValueError("JSONL lines must be JSON string or object with `text` field.")
                if text:
                    texts.append(text)
        else:
            raise ValueError(f"Unsupported text file extension: {ext}")

    return texts


def load_calibration_texts(texts_file: str = None, max_samples: int = 0) -> List[str]:
    if texts_file:
        texts = _load_texts_from_file(texts_file)
    else:
        texts = list(DEFAULT_CALIB_SENTENCES)

    if max_samples and max_samples > 0:
        texts = texts[: max_samples]
    if not texts:
        raise RuntimeError("Calibration text list is empty.")
    return texts


def build_encoded_inputs(tokenizer, texts: List[str], device: torch.device, max_length: int = 0):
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


def run_logits_batch(model, encoded_samples) -> List[torch.Tensor]:
    logits_list = []
    with torch.no_grad():
        for sample in encoded_samples:
            logits = model(**sample).logits.detach().cpu()
            logits_list.append(logits)
    return logits_list


def fake_quantize_tensor_symmetric(t: torch.Tensor, bits: int) -> torch.Tensor:
    """
    Per-tensor symmetric fake quantization (dequantized tensor returned).
    """
    if bits == 16:
        return t.detach().to(torch.float16).to(dtype=t.dtype, device=t.device)

    if bits not in (8, 4):
        raise ValueError(f"Unsupported fake quant mode bits: {bits}")

    t_f32 = t.detach().float()
    max_abs = torch.max(torch.abs(t_f32))
    if float(max_abs.item()) == 0.0:
        return torch.zeros_like(t)

    qmax = float((1 << (bits - 1)) - 1)  # 127 or 7
    scale = max_abs / qmax
    q = torch.clamp(torch.round(t_f32 / scale), -qmax, qmax)
    deq = q * scale
    return deq.to(dtype=t.dtype, device=t.device)


def compute_output_drift_score(
    baseline_logits_list: List[torch.Tensor],
    perturbed_logits_list: List[torch.Tensor],
    metric: str,
) -> float:
    if len(baseline_logits_list) != len(perturbed_logits_list):
        raise ValueError("baseline and perturbed logits list lengths do not match.")

    values = []
    for base_logits, pert_logits in zip(baseline_logits_list, perturbed_logits_list):
        if metric == "mse_logits":
            val = torch.mean((pert_logits - base_logits) ** 2).item()
        elif metric == "mae_logits":
            val = torch.mean(torch.abs(pert_logits - base_logits)).item()
        elif metric == "kl_prob":
            p = torch.softmax(base_logits, dim=-1)
            log_q = torch.log_softmax(pert_logits, dim=-1)
            val = F.kl_div(log_q, p, reduction="batchmean").item()  # KL(p || q)
        elif metric == "l1_prob":
            p = torch.softmax(base_logits, dim=-1)
            q = torch.softmax(pert_logits, dim=-1)
            val = torch.mean(torch.abs(p - q)).item()
        else:
            raise ValueError(f"Unsupported score metric: {metric}")
        # All supported metrics here are non-negative in theory. Tiny negative
        # values can appear from floating-point roundoff (commonly with KL).
        if val < 0.0:
            if val >= -1e-6:
                val = 0.0
            else:
                print(
                    f"[WARN] Negative score ({val:.6e}) for metric={metric}; "
                    "clamping to 0.0. Check numeric stability / calibration data."
                )
                val = 0.0
        values.append(float(val))

    return float(sum(values) / max(len(values), 1))


def _get_module_by_name(model, module_name: str):
    modules = dict(model.named_modules())
    if module_name not in modules:
        raise KeyError(f"Module `{module_name}` not found in model.named_modules().")
    return modules[module_name]


def evaluate_single_layer_perturbation(
    model,
    layer_name: str,
    bits: int,
    encoded_samples,
    baseline_logits_list,
    score_metric: str,
):
    layer = _get_module_by_name(model, layer_name)
    if not isinstance(layer, torch.nn.Linear):
        raise TypeError(f"Target layer `{layer_name}` is not nn.Linear.")

    with torch.no_grad():
        original_weight = layer.weight.detach().clone()
        quantized_weight = fake_quantize_tensor_symmetric(original_weight, bits)
        weight_mse = torch.mean((quantized_weight.float() - original_weight.float()) ** 2).item()

        layer.weight.copy_(quantized_weight)
        try:
            perturbed_logits_list = run_logits_batch(model, encoded_samples)
        finally:
            layer.weight.copy_(original_weight)

    score = compute_output_drift_score(baseline_logits_list, perturbed_logits_list, metric=score_metric)
    return float(score), float(weight_mse)


def main():
    parser = argparse.ArgumentParser(
        description="Generate HAWQ-style per-layer scores JSON for DistilBERT using single-layer perturbation."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="sw/models/distilbert/hawq_metrics_distilbert_scores.json",
        help="Output JSON path.",
    )
    parser.add_argument(
        "--load-mode",
        type=str,
        default=MODEL_LOAD_MODE,
        choices=["offline", "online"],
        help="Model loading mode.",
    )
    parser.add_argument(
        "--texts-file",
        type=str,
        default=None,
        help="Calibration texts file (.txt/.json/.jsonl). If omitted, use built-in examples.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Limit number of calibration samples (0 means all).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=0,
        help="Tokenizer truncation length (0 means tokenizer default).",
    )
    parser.add_argument(
        "--score-metric",
        type=str,
        default="kl_prob",
        choices=["kl_prob", "mse_logits", "mae_logits", "l1_prob"],
        help="Single-layer perturbation score metric used for `scores` JSON.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device, e.g. `cpu`, `cuda`, `cuda:0`.",
    )
    parser.add_argument(
        "--include-fp16-score",
        action="store_true",
        help="Actually perturb with FP16 cast and measure score (default FP16 score is 0.0).",
    )
    parser.add_argument(
        "--cost-seq-len",
        type=int,
        default=0,
        help="Representative seq_len used only for metadata MACs (0 means avg tokenized length rounded).",
    )
    args = parser.parse_args()

    t0 = time.time()
    configure_hf_environment(args.load_mode)

    device = torch.device(args.device)
    print("================== HAWQ Metrics Gen (DistilBERT) ==================")
    print(f"Output Path       : {args.output}")
    print(f"Load Mode         : {args.load_mode}")
    print(f"Device            : {device}")
    print(f"Score Metric      : {args.score_metric}")
    print(f"Texts File        : {args.texts_file}")
    print(f"Max Samples       : {args.max_samples}")
    print(f"Max Length        : {args.max_length}")

    texts = load_calibration_texts(texts_file=args.texts_file, max_samples=args.max_samples)
    tokenizer, model = load_model_and_tokenizer(args.load_mode)
    model.to(device)
    model.eval()

    encoded_samples, seq_lens = build_encoded_inputs(
        tokenizer,
        texts,
        device=device,
        max_length=args.max_length,
    )
    avg_seq_len = int(round(sum(seq_lens) / max(len(seq_lens), 1)))
    cost_seq_len = int(args.cost_seq_len) if args.cost_seq_len and args.cost_seq_len > 0 else avg_seq_len

    print(f"Calibration Samples: {len(texts)}")
    print(f"Token Lengths      : min={min(seq_lens)}, avg={avg_seq_len}, max={max(seq_lens)}")
    print("Running baseline logits...")
    baseline_logits_list = run_logits_batch(model, encoded_samples)

    layer_specs = collect_linear_layer_specs(
        model=model,
        layer_suffixes=LAYER_SUFFIXES,
        batch_size=1,
        seq_len=cost_seq_len,
    )
    if not layer_specs:
        raise RuntimeError("No DistilBERT candidate linear layers found.")

    print(f"Candidate Layers   : {len(layer_specs)}")

    layers_json: Dict[str, dict] = {}
    for idx, spec in enumerate(layer_specs, start=1):
        layer_name = spec["name"]
        print(f"[{idx:02d}/{len(layer_specs)}] {layer_name}")

        entry = {
            "scores": {"FP16": 0.0},
            "metadata": {
                "weight_params": int(spec["weight_params"]),
                "macs": int(spec["macs"]),
                "in_features": int(spec["in_features"]),
                "out_features": int(spec["out_features"]),
            },
            "weight_mse": {},
        }

        if args.include_fp16_score:
            fp16_score, fp16_weight_mse = evaluate_single_layer_perturbation(
                model=model,
                layer_name=layer_name,
                bits=16,
                encoded_samples=encoded_samples,
                baseline_logits_list=baseline_logits_list,
                score_metric=args.score_metric,
            )
            entry["scores"]["FP16"] = float(fp16_score)
            entry["weight_mse"]["FP16"] = float(fp16_weight_mse)

        for mode_name in ("INT8", "INT4"):
            bits = MODE_BITS[mode_name]
            score, weight_mse = evaluate_single_layer_perturbation(
                model=model,
                layer_name=layer_name,
                bits=bits,
                encoded_samples=encoded_samples,
                baseline_logits_list=baseline_logits_list,
                score_metric=args.score_metric,
            )
            entry["scores"][mode_name] = float(score)
            entry["weight_mse"][mode_name] = float(weight_mse)
            print(
                f"  {mode_name}: score={score:.6e}, weight_mse={weight_mse:.6e}"
            )

        layers_json[layer_name] = entry

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    output_payload = {
        "meta": {
            "generator": "gen_hawq_metrics_distilbert.py",
            "method": "single_layer_weight_perturbation_scores",
            "model_name": OFFLINE_MODEL_NAME if args.load_mode == "offline" else ONLINE_MODEL_NAME,
            "load_mode": args.load_mode,
            "score_metric": args.score_metric,
            "calibration_samples": len(texts),
            "token_length_min": int(min(seq_lens)),
            "token_length_avg": int(avg_seq_len),
            "token_length_max": int(max(seq_lens)),
            "cost_seq_len": int(cost_seq_len),
            "modes": ["FP16", "INT8", "INT4"],
            "fp16_score_measured": bool(args.include_fp16_score),
            "elapsed_seconds": float(time.time() - t0),
        },
        "layers": layers_json,
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)

    print(f"\nSaved HAWQ metrics JSON to: {args.output}")
    print(f"Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
