"""Normalize state dictionaries saved before the paper naming update."""


# Translate only top-level modules. Graph layers inside TCR keep their own names.
_ROOTS = {
    "graph_module": "tcr",
    "graph_pool_proj": "tcr_pool_proj",
    "graph_pool_score": "tcr_pool_score",
    "graph_conflict_temperature": "tcr_conflict_temperature",
    "graph_gate": "tcr_gate",
    "graph_logit_head": "tcr_logit_head",
    "causal_proj_v": "asi_proj_v",
    "causal_proj_t": "asi_proj_t",
    "causal_proj_t_back": "asi_proj_t_back",
    "causal_subspace": "asi",
    "causal_strength_gate": "asi_strength_gate",
    "causal_logit_head": "asi_logit_head",
}


def normalize_checkpoint_keys(state):
    """Return canonical keys without modifying or silently overwriting tensors.

    Earlier DCF classifiers stored the fusion block under an experimental
    name. Identify it by its learned scale, gated projections and output
    projection, both in a full model and in a standalone classifier.
    """
    keys = {name.removeprefix("module.") for name in state}
    prefixes = {}
    for key in keys:
        if not key.endswith(".beta"):
            continue
        parent, _, child = key.removesuffix(".beta").rpartition(".")
        if parent not in ("", "fusion_module") or child == "dcf":
            continue
        prefix = key.removesuffix("beta")
        markers = ("q_gate.attn_w.weight", "k_gate.attn_w.weight",
                   "v_gate.attn_w.weight", "out_proj.weight")
        if all(prefix + marker in keys for marker in markers):
            prefixes[prefix] = (parent + "." if parent else "") + "dcf."

    converted = {}
    for name, tensor in state.items():
        name = name.removeprefix("module.")
        root, dot, rest = name.partition(".")
        name = _ROOTS.get(root, root) + dot + rest
        for prefix, replacement in prefixes.items():
            if name.startswith(prefix):
                name = replacement + name[len(prefix):]
                break
        if name in converted:
            raise ValueError(f"Duplicate checkpoint key after conversion: {name}")
        converted[name] = tensor
    return converted
