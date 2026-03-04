import math
import os
import time

import torch


def load_text_classification_dataset(
    dataset_name: str = "glue",
    dataset_config: str = "sst2",
    split: str = "validation",
    text_column: str = None,
    label_column: str = "label",
    max_samples: int = None,
    dataset_local_path: str = None,
):
    """
    Load a text-classification dataset from Hugging Face `datasets`.

    Returns:
      dataset, resolved_text_column, has_labels
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "This evaluation mode requires `datasets`. Install it first, e.g. `pip install datasets`."
        ) from exc

    dataset = None
    if dataset_local_path:
        local_path = os.path.abspath(os.path.expanduser(dataset_local_path))
        if not os.path.exists(local_path):
            raise FileNotFoundError(f"Local dataset path does not exist: {local_path}")

        load_from_disk_error = None
        try:
            from datasets import load_from_disk

            ds_or_dict = load_from_disk(local_path)
            if hasattr(ds_or_dict, "keys"):
                split_names = list(ds_or_dict.keys())
                if split in ds_or_dict:
                    dataset = ds_or_dict[split]
                elif len(split_names) == 1:
                    dataset = ds_or_dict[split_names[0]]
                else:
                    raise KeyError(
                        f"Split `{split}` not found in local dataset. Available splits: {split_names}"
                    )
            else:
                dataset = ds_or_dict
        except Exception as exc:
            load_from_disk_error = exc

        if dataset is None:
            try:
                if dataset_config:
                    dataset = load_dataset(local_path, dataset_config, split=split)
                else:
                    dataset = load_dataset(local_path, split=split)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load local dataset from `{local_path}`. "
                    "Expected a `datasets.save_to_disk` directory or a valid local dataset source."
                ) from (load_from_disk_error or exc)
    else:
        dataset = load_dataset(dataset_name, dataset_config, split=split)

    if len(dataset) == 0:
        source = dataset_local_path or f"{dataset_name}/{dataset_config}"
        raise RuntimeError(f"Dataset split is empty: {source}:{split}")

    if text_column is None:
        text_column = _infer_text_column(dataset.column_names)
    elif text_column not in dataset.column_names:
        raise KeyError(f"Text column `{text_column}` not found. Available: {dataset.column_names}")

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

    if max_samples is not None and int(max_samples) > 0:
        limit = min(int(max_samples), len(dataset))
        dataset = dataset.select(range(limit))

    return dataset, text_column, has_labels


def collect_calibration_sentences(dataset, text_column: str, num_sentences: int, fallback_sentences):
    """
    Use dataset text samples for calibration if available; otherwise fall back.
    """
    out = []
    if dataset is not None and text_column:
        for row in dataset:
            text = row.get(text_column, "")
            if not isinstance(text, str):
                continue
            text = text.strip()
            if not text:
                continue
            out.append(text)
            if len(out) >= int(num_sentences):
                break
    if out:
        return out
    return list(fallback_sentences)


def evaluate_text_classification_dataset(
    model,
    tokenizer,
    dataset,
    text_column: str,
    label_column: str = "label",
    batch_size: int = 8,
    max_length: int = 128,
    warmup_batches: int = 1,
):
    """
    Evaluate text classification model on a HF dataset and return accuracy + performance metrics.

    Timing metrics are reported for model forward only and end-to-end (tokenize + forward).
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    if max_length <= 0:
        raise ValueError("max_length must be > 0")

    num_samples = len(dataset)
    if num_samples == 0:
        raise RuntimeError("Evaluation dataset is empty.")

    num_batches = (num_samples + batch_size - 1) // batch_size
    warmup_batches = max(0, min(int(warmup_batches), num_batches))
    has_labels = label_column in dataset.column_names

    # Warmup on first few batches (excluded from timing stats).
    for batch_idx in range(warmup_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, num_samples)
        rows = dataset[start:end]
        model_inputs, _labels, _ = _build_batch(
            rows,
            tokenizer=tokenizer,
            text_column=text_column,
            label_column=label_column,
            has_labels=has_labels,
            max_length=max_length,
        )
        with torch.no_grad():
            _ = model(**model_inputs)

    latencies_s = []
    total_infer_time_s = 0.0
    total_tokenize_time_s = 0.0
    total_e2e_start = time.perf_counter()

    total_count = 0
    total_tokens = 0
    correct = 0
    label_count = 0

    for batch_idx in range(num_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, num_samples)
        rows = dataset[start:end]

        tokenize_start = time.perf_counter()
        model_inputs, labels, batch_tokens = _build_batch(
            rows,
            tokenizer=tokenizer,
            text_column=text_column,
            label_column=label_column,
            has_labels=has_labels,
            max_length=max_length,
        )
        total_tokenize_time_s += time.perf_counter() - tokenize_start

        infer_start = time.perf_counter()
        with torch.no_grad():
            outputs = model(**model_inputs)
            logits = outputs.logits
        infer_elapsed_s = time.perf_counter() - infer_start

        latencies_s.append(infer_elapsed_s)
        total_infer_time_s += infer_elapsed_s
        total_count += int(logits.shape[0])
        total_tokens += int(batch_tokens)

        if labels is not None:
            preds = torch.argmax(logits, dim=-1).cpu()
            correct += int((preds == labels).sum().item())
            label_count += int(labels.numel())

    total_e2e_time_s = time.perf_counter() - total_e2e_start

    accuracy = (correct / label_count) if label_count > 0 else None
    avg_batch_latency_ms = (1000.0 * total_infer_time_s / num_batches) if num_batches > 0 else 0.0
    avg_sample_latency_ms = (1000.0 * total_infer_time_s / total_count) if total_count > 0 else 0.0

    return {
        "num_samples": int(total_count),
        "num_batches": int(num_batches),
        "total_tokens": int(total_tokens),
        "has_labels": bool(label_count > 0),
        "accuracy": accuracy,
        "correct": int(correct),
        "label_count": int(label_count),
        "warmup_batches": int(warmup_batches),
        "infer_total_time_s": float(total_infer_time_s),
        "tokenize_total_time_s": float(total_tokenize_time_s),
        "e2e_total_time_s": float(total_e2e_time_s),
        "samples_per_sec": _safe_div(total_count, total_infer_time_s),
        "tokens_per_sec": _safe_div(total_tokens, total_infer_time_s),
        "e2e_samples_per_sec": _safe_div(total_count, total_e2e_time_s),
        "avg_batch_latency_ms": float(avg_batch_latency_ms),
        "avg_sample_latency_ms": float(avg_sample_latency_ms),
        "p50_batch_latency_ms": float(_percentile_ms(latencies_s, 50.0)),
        "p95_batch_latency_ms": float(_percentile_ms(latencies_s, 95.0)),
        "max_batch_latency_ms": float(_percentile_ms(latencies_s, 100.0)),
    }


def print_text_classification_eval_summary(metrics: dict, tag: str):
    print(f"\n================== {tag} Dataset Eval ==================")
    print(f"Samples       : {metrics['num_samples']}")
    print(f"Batches       : {metrics['num_batches']} (warmup excluded from timing: {metrics['warmup_batches']})")
    print(f"Tokens        : {metrics['total_tokens']}")
    if metrics.get("has_labels", False):
        print(f"Accuracy      : {metrics['accuracy']:.4f} ({metrics['correct']}/{metrics['label_count']})")
    else:
        print("Accuracy      : N/A (dataset split has no labels)")

    print(f"Infer Time    : {metrics['infer_total_time_s']:.6f} s (model forward only)")
    print(f"Tokenize Time : {metrics['tokenize_total_time_s']:.6f} s")
    print(f"E2E Time      : {metrics['e2e_total_time_s']:.6f} s (tokenize + forward)")
    print(f"Avg Batch Lat : {metrics['avg_batch_latency_ms']:.3f} ms")
    print(f"P50/P95 Batch : {metrics['p50_batch_latency_ms']:.3f} / {metrics['p95_batch_latency_ms']:.3f} ms")
    print(f"Avg Sample Lat: {metrics['avg_sample_latency_ms']:.3f} ms")
    print(f"Throughput    : {metrics['samples_per_sec']:.3f} samples/s, {metrics['tokens_per_sec']:.3f} tokens/s")
    print(f"E2E Throughput: {metrics['e2e_samples_per_sec']:.3f} samples/s")


def print_text_classification_eval_comparison(cpu_metrics: dict, fpga_metrics: dict):
    print("\n================== Dataset Eval Comparison ==================")
    cpu_infer = float(cpu_metrics["infer_total_time_s"])
    fpga_infer = float(fpga_metrics["infer_total_time_s"])
    speedup = (cpu_infer / fpga_infer) if fpga_infer > 0 else float("inf")
    print(f"Infer Speedup  : {speedup:.3f}x (CPU / FPGA)")

    cpu_sps = float(cpu_metrics["samples_per_sec"])
    fpga_sps = float(fpga_metrics["samples_per_sec"])
    print(f"Samples/s      : CPU={cpu_sps:.3f}, FPGA={fpga_sps:.3f}")

    cpu_tps = float(cpu_metrics["tokens_per_sec"])
    fpga_tps = float(fpga_metrics["tokens_per_sec"])
    print(f"Tokens/s       : CPU={cpu_tps:.3f}, FPGA={fpga_tps:.3f}")

    if cpu_metrics.get("has_labels") and fpga_metrics.get("has_labels"):
        cpu_acc = float(cpu_metrics["accuracy"])
        fpga_acc = float(fpga_metrics["accuracy"])
        print(f"Accuracy       : CPU={cpu_acc:.4f}, FPGA={fpga_acc:.4f}, delta={fpga_acc - cpu_acc:+.4f}")


def _infer_text_column(column_names):
    preferred = ("sentence", "text", "review", "content")
    for name in preferred:
        if name in column_names:
            return name
    raise KeyError(
        "Could not infer text column automatically. "
        f"Please pass --dataset-text-column. Available columns: {list(column_names)}"
    )


def _build_batch(rows, tokenizer, text_column, label_column, has_labels, max_length):
    texts = rows[text_column]
    model_inputs = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=int(max_length),
    )

    if "attention_mask" in model_inputs:
        token_count = int(model_inputs["attention_mask"].sum().item())
    else:
        token_count = int(model_inputs["input_ids"].numel())

    labels = None
    if has_labels and label_column in rows:
        labels = torch.tensor([int(x) for x in rows[label_column]], dtype=torch.long)

    return model_inputs, labels, token_count


def _safe_div(num, den):
    den = float(den)
    if den <= 0:
        return 0.0
    return float(num) / den


def _percentile_ms(latencies_s, percentile):
    if not latencies_s:
        return 0.0
    vals = sorted(float(x) for x in latencies_s)
    if len(vals) == 1:
        return 1000.0 * vals[0]

    percentile = max(0.0, min(100.0, float(percentile)))
    rank = (percentile / 100.0) * (len(vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return 1000.0 * vals[lo]
    w = rank - lo
    return 1000.0 * (vals[lo] * (1.0 - w) + vals[hi] * w)
