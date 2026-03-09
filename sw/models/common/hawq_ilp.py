import json

import torch


DEFAULT_MODE_NAME_MAP = {
    0: "FP16",
    1: "INT8",
    2: "INT4",
}
DEFAULT_MODE_BITS_MAP = {
    0: 16,
    1: 8,
    2: 4,
}
DEFAULT_SEARCH_MODES = (0, 1, 2)
DEFAULT_HAWQ_LATENCY_PROXY_COEFFS = {
    0: 1.00,
    1: 0.65,
    2: 0.45,
}


def collect_linear_layer_specs(model, layer_suffixes, batch_size: int, seq_len: int):
    """
    Collect nn.Linear layer specs for candidate mixed-precision search.

    Returns a list of dicts with keys:
      name, in_features, out_features, weight_params, macs
    """
    specs = []
    suffixes = tuple(layer_suffixes)
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if not name.endswith(suffixes):
            continue

        in_features = int(module.in_features)
        out_features = int(module.out_features)
        weight_params = int(module.weight.numel())
        macs = int(batch_size) * int(seq_len) * in_features * out_features

        specs.append(
            {
                "name": name,
                "in_features": in_features,
                "out_features": out_features,
                "weight_params": weight_params,
                "macs": macs,
            }
        )
    return specs


def load_hawq_metrics_json(path: str) -> dict:
    """
    Load per-layer HAWQ metrics.

    Supported JSON formats:
    1) {"layers": {"layer.name": {"score": {"INT8": ..., "INT4": ...}}}}
    2) {"layer.name": {"scores": {"FP16":0, "INT8":..., "INT4":...}}}
    3) {"layer.name": {"hessian_trace": t, "delta": {"INT8": d8, "INT4": d4}}}
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "layers" in raw and isinstance(raw["layers"], dict):
        return raw["layers"]
    if not isinstance(raw, dict):
        raise ValueError("HAWQ metrics JSON must be a dict or contain a top-level `layers` dict.")
    return raw


def load_hawq_latency_table_json(path: str) -> dict:
    """
    Load per-layer hardware latency table.

    Supported JSON formats:
    1) {"layers": {"layer.name": {"latency_ms": {"FP16": ..., "INT8": ..., "INT4": ...}}}}
    2) {"layer.name": {"latency_ms": {...}}}
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "layers" in raw and isinstance(raw["layers"], dict):
        return raw["layers"]
    if not isinstance(raw, dict):
        raise ValueError("Latency table JSON must be a dict or contain a top-level `layers` dict.")
    return raw


def _mode_aliases(mode: int, mode_name_map: dict, mode_bits_map: dict):
    bit = int(mode_bits_map[mode])
    name = str(mode_name_map[mode])
    return (name, name.lower(), str(bit), f"w{bit}", f"int{bit}")


def _lookup_mode_value(table: dict, mode: int, mode_name_map: dict, mode_bits_map: dict):
    for key in _mode_aliases(mode, mode_name_map, mode_bits_map):
        if key in table:
            return table[key]
    return None


def _parse_hawq_latency_proxy_coeffs(
    spec: str,
    search_modes,
    mode_name_map: dict,
    default_latency_proxy_coeffs: dict,
) -> dict:
    """
    Parse `FP16=1.0,INT8=0.65,INT4=0.45` into a mode->float dictionary.
    """
    coeffs = {int(mode): float(default_latency_proxy_coeffs[int(mode)]) for mode in search_modes}
    if not spec:
        return coeffs

    alias_to_mode = {}
    for mode in search_modes:
        mode_int = int(mode)
        name = str(mode_name_map[mode_int])
        alias_to_mode[name.upper()] = mode_int
        alias_to_mode[name.lower()] = mode_int

    for item in spec.split(","):
        token = item.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(f"Invalid --hawq-latency-proxy-coeffs token: {token}")
        key, value = token.split("=", 1)
        key = key.strip()
        if key not in alias_to_mode and key.upper() not in alias_to_mode:
            valid = ", ".join(str(mode_name_map[int(m)]) for m in search_modes)
            raise ValueError(
                f"Unsupported mode in --hawq-latency-proxy-coeffs: {key}. Valid: {valid}"
            )
        mode = alias_to_mode.get(key, alias_to_mode.get(key.upper()))
        coeffs[int(mode)] = float(value.strip())
    return coeffs


def _extract_hawq_objective_score(
    layer_name: str,
    entry: dict,
    mode: int,
    mode_name_map: dict,
    mode_bits_map: dict,
) -> float:
    if not isinstance(entry, dict):
        raise ValueError(f"HAWQ metrics for layer {layer_name} must be a dict.")

    for key in ("score", "scores", "objective", "objectives"):
        score_table = entry.get(key)
        if isinstance(score_table, dict):
            value = _lookup_mode_value(score_table, mode, mode_name_map, mode_bits_map)
            if value is not None:
                return float(value)

    top_value = _lookup_mode_value(entry, mode, mode_name_map, mode_bits_map)
    if top_value is not None:
        return float(top_value)

    trace_value = None
    for trace_key in ("hessian_trace", "trace", "trace_avg"):
        if trace_key in entry:
            trace_value = float(entry[trace_key])
            break

    for delta_key in ("delta", "deltas", "quant_error", "quant_errors"):
        delta_table = entry.get(delta_key)
        if trace_value is not None and isinstance(delta_table, dict):
            delta_value = _lookup_mode_value(delta_table, mode, mode_name_map, mode_bits_map)
            if delta_value is not None:
                return trace_value * float(delta_value)

    if str(mode_name_map[int(mode)]).upper() == "FP16":
        return 0.0

    raise KeyError(
        f"Missing HAWQ score for layer `{layer_name}` mode `{mode_name_map[int(mode)]}`. "
        "Provide `score/scores` or (`hessian_trace` + `delta`)."
    )


def _estimate_hawq_cost(
    spec: dict,
    mode: int,
    budget_kind: str,
    mode_bits_map: dict,
    latency_proxy_coeffs: dict,
) -> float:
    bits = int(mode_bits_map[int(mode)])
    weight_params = int(spec["weight_params"])
    macs = int(spec["macs"])

    if budget_kind == "weight_bytes":
        return float((weight_params * bits + 7) // 8)
    if budget_kind == "bitops":
        return float(macs * bits * bits)
    if budget_kind == "latency_proxy":
        return float(macs) * float(latency_proxy_coeffs[int(mode)])
    raise ValueError(f"Unsupported HAWQ budget kind: {budget_kind}")


def _extract_hardware_latency_cost(
    layer_name: str,
    entry: dict,
    mode: int,
    mode_name_map: dict,
    mode_bits_map: dict,
) -> float:
    if not isinstance(entry, dict):
        raise ValueError(f"Latency table entry for layer {layer_name} must be a dict.")

    for key in ("latency_ms", "latencies", "cost_ms", "costs"):
        latency_table = entry.get(key)
        if isinstance(latency_table, dict):
            value = _lookup_mode_value(latency_table, mode, mode_name_map, mode_bits_map)
            if value is not None:
                return float(value)

    stats_table = entry.get("latency_stats_ms")
    if isinstance(stats_table, dict):
        stats = _lookup_mode_value(stats_table, mode, mode_name_map, mode_bits_map)
        if isinstance(stats, dict):
            for stats_key in ("mean", "avg", "mean_ms", "latency_ms"):
                if stats_key in stats:
                    return float(stats[stats_key])

    top_value = _lookup_mode_value(entry, mode, mode_name_map, mode_bits_map)
    if top_value is not None and not isinstance(top_value, dict):
        return float(top_value)

    raise KeyError(
        f"Missing hardware latency for layer `{layer_name}` mode `{mode_name_map[int(mode)]}`. "
        "Provide `latency_ms/latencies` or `latency_stats_ms`."
    )


def solve_hawq_ilp(layer_candidates, budget: float, search_modes, mode_name_map: dict):
    """
    Solve:
      min sum_i,sum_b score[i,b] * x[i,b]
      s.t. sum_b x[i,b] = 1
           sum_i,sum_b cost[i,b] * x[i,b] <= budget
           x[i,b] in {0,1}
    """
    try:
        import pulp
    except ImportError as exc:
        raise RuntimeError(
            "HAWQ ILP requires `pulp` (CBC). Install it first, e.g. `pip install pulp`."
        ) from exc

    prob = pulp.LpProblem("hawq_v3_mixed_precision", pulp.LpMinimize)
    x = {}

    for i, layer in enumerate(layer_candidates):
        layer_name = layer["name"]
        for mode in search_modes:
            mode_int = int(mode)
            var_name = f"x_{i}_{mode_name_map[mode_int]}"
            x[(layer_name, mode_int)] = pulp.LpVariable(var_name, lowBound=0, upBound=1, cat="Binary")

    prob += pulp.lpSum(
        layer["candidates"][int(mode)]["score"] * x[(layer["name"], int(mode))]
        for layer in layer_candidates
        for mode in search_modes
    ), "objective_score"

    for layer in layer_candidates:
        layer_name = layer["name"]
        prob += (
            pulp.lpSum(x[(layer_name, int(mode))] for mode in search_modes) == 1,
            f"one_mode_{layer_name.replace('.', '_')}",
        )

    prob += (
        pulp.lpSum(
            layer["candidates"][int(mode)]["cost"] * x[(layer["name"], int(mode))]
            for layer in layer_candidates
            for mode in search_modes
        ) <= float(budget),
        "budget_constraint",
    )

    status = prob.solve(pulp.PULP_CBC_CMD(msg=False))
    status_str = pulp.LpStatus.get(status, str(status))
    if status_str != "Optimal":
        raise RuntimeError(f"HAWQ ILP did not find an optimal solution. Solver status: {status_str}")

    selected = {}
    objective_score = 0.0
    total_cost = 0.0
    rows = []

    for layer in layer_candidates:
        layer_name = layer["name"]
        chosen_mode = None
        for mode in search_modes:
            mode_int = int(mode)
            if float(pulp.value(x[(layer_name, mode_int)])) > 0.5:
                chosen_mode = mode_int
                break
        if chosen_mode is None:
            raise RuntimeError(f"Solver returned no selected mode for layer `{layer_name}`.")

        cand = layer["candidates"][chosen_mode]
        selected[layer_name] = chosen_mode
        objective_score += float(cand["score"])
        total_cost += float(cand["cost"])
        rows.append(
            {
                "name": layer_name,
                "mode": chosen_mode,
                "mode_name": str(mode_name_map[chosen_mode]),
                "score": float(cand["score"]),
                "cost": float(cand["cost"]),
                "weight_params": int(layer["weight_params"]),
                "macs": int(layer["macs"]),
            }
        )

    return {
        "selected_modes": selected,
        "objective_score": objective_score,
        "total_cost": total_cost,
        "rows": rows,
    }


def solve_hawq_ilp_from_layer_specs(
    layer_specs,
    hawq_metrics_json: str,
    budget: float,
    budget_kind: str = "latency_proxy",
    latency_table_json: str = None,
    latency_proxy_coeffs_spec: str = "FP16=1.0,INT8=0.65,INT4=0.45",
    search_modes=DEFAULT_SEARCH_MODES,
    mode_name_map=None,
    mode_bits_map=None,
    default_latency_proxy_coeffs=None,
    print_summary: bool = True,
    summary_title: str = "HAWQ-V3 ILP Search",
):
    """
    Build per-layer HAWQ candidates from `layer_specs` and solve ILP.

    Args:
      layer_specs: list of dicts with at least `name`, `weight_params`, `macs`
      hawq_metrics_json: path to per-layer metrics JSON
    """
    if not hawq_metrics_json:
        raise ValueError("`--hawq-metrics-json` is required when using HAWQ ILP.")
    if budget is None:
        raise ValueError("`--hawq-budget` is required when using HAWQ ILP.")

    mode_name_map = dict(DEFAULT_MODE_NAME_MAP if mode_name_map is None else mode_name_map)
    mode_bits_map = dict(DEFAULT_MODE_BITS_MAP if mode_bits_map is None else mode_bits_map)
    default_latency_proxy_coeffs = dict(
        DEFAULT_HAWQ_LATENCY_PROXY_COEFFS
        if default_latency_proxy_coeffs is None
        else default_latency_proxy_coeffs
    )
    search_modes = tuple(int(mode) for mode in search_modes)

    if not layer_specs:
        raise RuntimeError("No candidate layers were provided for HAWQ ILP search.")

    latency_coeffs = _parse_hawq_latency_proxy_coeffs(
        latency_proxy_coeffs_spec,
        search_modes=search_modes,
        mode_name_map=mode_name_map,
        default_latency_proxy_coeffs=default_latency_proxy_coeffs,
    )
    metrics_by_layer = load_hawq_metrics_json(hawq_metrics_json)
    latency_by_layer = {}
    if budget_kind == "hw_latency":
        if not latency_table_json:
            raise ValueError("`--hawq-latency-table-json` is required when --hawq-budget-kind=hw_latency.")
        latency_by_layer = load_hawq_latency_table_json(latency_table_json)

    missing_metrics_layers = []
    missing_latency_layers = []
    layer_candidates = []
    for spec in layer_specs:
        layer_name = spec["name"]
        entry = metrics_by_layer.get(layer_name)
        if entry is None:
            missing_metrics_layers.append(layer_name)
            continue
        latency_entry = latency_by_layer.get(layer_name) if budget_kind == "hw_latency" else None
        if budget_kind == "hw_latency" and latency_entry is None:
            missing_latency_layers.append(layer_name)
            continue

        candidates = {}
        for mode in search_modes:
            score = _extract_hawq_objective_score(
                layer_name,
                entry,
                mode,
                mode_name_map=mode_name_map,
                mode_bits_map=mode_bits_map,
            )
            if budget_kind == "hw_latency":
                cost = _extract_hardware_latency_cost(
                    layer_name,
                    latency_entry,
                    mode,
                    mode_name_map=mode_name_map,
                    mode_bits_map=mode_bits_map,
                )
            else:
                cost = _estimate_hawq_cost(
                    spec,
                    mode,
                    budget_kind=budget_kind,
                    mode_bits_map=mode_bits_map,
                    latency_proxy_coeffs=latency_coeffs,
                )
            candidates[int(mode)] = {"score": score, "cost": cost}

        layer_candidates.append(
            {
                "name": layer_name,
                "weight_params": int(spec["weight_params"]),
                "macs": int(spec["macs"]),
                "candidates": candidates,
            }
        )

    if missing_metrics_layers:
        preview = ", ".join(missing_metrics_layers[:5])
        suffix = "" if len(missing_metrics_layers) <= 5 else f", ... (+{len(missing_metrics_layers) - 5} more)"
        raise KeyError(
            "HAWQ metrics JSON is missing layer entries for the current model: "
            f"{preview}{suffix}"
        )
    if missing_latency_layers:
        preview = ", ".join(missing_latency_layers[:5])
        suffix = "" if len(missing_latency_layers) <= 5 else f", ... (+{len(missing_latency_layers) - 5} more)"
        raise KeyError(
            "Hardware latency table is missing layer entries for the current model: "
            f"{preview}{suffix}"
        )

    solution = solve_hawq_ilp(
        layer_candidates,
        budget=float(budget),
        search_modes=search_modes,
        mode_name_map=mode_name_map,
    )

    if print_summary:
        cost_totals = {}
        for mode in search_modes:
            mode_int = int(mode)
            if budget_kind == "hw_latency":
                cost_totals[mode_int] = sum(
                    _extract_hardware_latency_cost(
                        str(spec["name"]),
                        latency_by_layer[str(spec["name"])],
                        mode_int,
                        mode_name_map=mode_name_map,
                        mode_bits_map=mode_bits_map,
                    )
                    for spec in layer_specs
                )
            else:
                cost_totals[mode_int] = sum(
                    _estimate_hawq_cost(
                        spec,
                        mode_int,
                        budget_kind=budget_kind,
                        mode_bits_map=mode_bits_map,
                        latency_proxy_coeffs=latency_coeffs,
                    )
                    for spec in layer_specs
                )

        print(f"\n================== {summary_title} ==================")
        print(f"Budget Kind    : {budget_kind}")
        print(f"Budget Limit   : {float(budget)}")
        print(f"Budget Used    : {solution['total_cost']}")
        print(f"Objective Score: {solution['objective_score']}")
        print(f"Layers Searched: {len(layer_candidates)}")
        if budget_kind == "hw_latency":
            baseline_parts = [
                f"all_{str(mode_name_map[int(mode)]).lower()}={cost_totals[int(mode)]:.3f} ms"
                for mode in search_modes
            ]
            print(f"Total Latency  : {', '.join(baseline_parts)}")
            print("Budget Meaning : sum of selected linear-layer hardware latencies")
        else:
            baseline_parts = [
                f"{mode_name_map[int(mode)]}={cost_totals[int(mode)]:.3f}"
                for mode in search_modes
            ]
            print(f"All-{budget_kind} Baselines: {', '.join(baseline_parts)}")
        print("Top assignments (first 12 layers):")
        for row in solution["rows"][:12]:
            print(
                f"  {row['name']}: {row['mode_name']}, "
                f"score={row['score']:.6e}, cost={row['cost']:.3f}"
            )

    return solution
