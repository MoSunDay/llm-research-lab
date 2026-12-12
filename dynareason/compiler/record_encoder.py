"""Zero-vocabulary-leakage typed structural encoder for Typed Rule-KB v2 records.

Pure functional module (zero classes; strictly <= 400 lines).
Maps arbitrary entity_attr, relation_edge, effect_card, and global_rule records
to deterministic fixed-width float32 tensors using:
- UTF-8 Blake2b unit-sphere symbol hashing (zero learned ID table)
- Signed log1p + multi-frequency Fourier encoding for continuous numeric values
- Recursive structural pooling for condition predicate ASTs
"""

import hashlib
import math

import torch

from dynareason.kb_diff import extract_record_refs
from dynareason.kb_schema import RECORD_KINDS

_KIND_TO_IDX = {k: i for i, k in enumerate(RECORD_KINDS)}


def default_encoder_config(sym_dim=64, num_dim=16):
    """Return canonical encoder dimensions; enc_dim = 4 + 3*sym_dim + 2*num_dim."""
    if num_dim < 8 or num_dim % 2 != 0:
        raise ValueError("num_dim must be an even integer >= 8")
    return {
        "sym_dim": int(sym_dim),
        "num_dim": int(num_dim),
        "enc_dim": 4 + 3 * int(sym_dim) + 2 * int(num_dim),
    }


def hash_symbol(name, dim=64, cache=None, device="cpu"):
    """Deterministic UTF-8 Blake2b unit vector on S^{dim-1} (no learned IDs)."""
    key = (str(name), int(dim), str(device))
    if cache is not None and key in cache:
        return cache[key]
    digest = hashlib.blake2b(str(name).encode("utf-8"), digest_size=16).digest()
    seed = int.from_bytes(digest[:8], "little", signed=False)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    vec = torch.randn(int(dim), generator=gen, dtype=torch.float32)
    vec = vec / vec.norm().clamp_min(1e-12)
    vec = vec.to(device)
    if cache is not None:
        cache[key] = vec
    return vec


def pool_symbols(names, dim, cache, device):
    """Unit-normalized mean pool over a sequence of symbol names."""
    cleaned = [str(n) for n in names if n is not None and str(n)]
    if not cleaned:
        return torch.zeros(int(dim), dtype=torch.float32, device=device)
    stacked = torch.stack([hash_symbol(n, dim, cache, device) for n in cleaned], dim=0)
    mean = stacked.mean(dim=0)
    return mean / mean.norm().clamp_min(1e-12)


def encode_numeric(value, num_dim=16, device="cpu"):
    """Signed log1p + multi-scale tanh + multi-frequency Fourier numeric features."""
    x = float(value)
    slog = math.copysign(math.log1p(abs(x)), x)
    feats = [
        slog / 8.0,
        math.tanh(x / 10.0),
        math.tanh(x / 100.0),
        math.tanh(x / 1000.0),
    ]
    n_freq = (int(num_dim) - 4) // 2
    for k in range(n_freq):
        angle = slog * (2.0 ** (k - 1))
        feats.append(math.sin(angle))
        feats.append(math.cos(angle))
    return torch.tensor(feats[:int(num_dim)], dtype=torch.float32, device=device)


def pool_numerics(values, num_dim=16, device="cpu"):
    """Mean-pool numeric encodings across a non-empty list of floats."""
    if not values:
        return torch.zeros(int(num_dim), dtype=torch.float32, device=device)
    stacked = torch.stack([encode_numeric(v, num_dim, device) for v in values], dim=0)
    return stacked.mean(dim=0)


def encode_predicate_ast(ast, sym_dim=64, cache=None, device="cpu"):
    """Pure-functional recursive structural encoding of a validated predicate AST."""
    if ast is None:
        return torch.zeros(int(sym_dim), dtype=torch.float32, device=device)
    op = ast["op"]
    op_vec = hash_symbol("ast_op:" + op, sym_dim, cache, device)
    if op == "always":
        val_vec = hash_symbol("bool:" + str(ast["value"]), sym_dim, cache, device)
        out = 0.5 * (op_vec + val_vec)
    elif op in ("and", "or"):
        child_vecs = [encode_predicate_ast(a, sym_dim, cache, device) for a in ast["args"]]
        out = 0.5 * op_vec + 0.5 * torch.stack(child_vecs, dim=0).mean(dim=0)
    elif op == "not":
        out = 0.5 * op_vec - 0.5 * encode_predicate_ast(ast["arg"], sym_dim, cache, device)
    elif op == "cmp":
        lhs_v = hash_symbol("var:" + ast["lhs"], sym_dim, cache, device)
        cmp_v = hash_symbol("cmp:" + ast["cmp"], sym_dim, cache, device)
        rhs = ast["rhs"]
        if isinstance(rhs, dict) and "ref" in rhs:
            rhs_v = hash_symbol("var:" + rhs["ref"], sym_dim, cache, device)
        else:
            rhs_v = hash_symbol("lit:" + str(rhs), sym_dim, cache, device)
        out = (op_vec + lhs_v + cmp_v + rhs_v) / 4.0
    else:
        t_v = hash_symbol("target:" + ast["target"], sym_dim, cache, device)
        v_v = hash_symbol("val:" + ast["value"], sym_dim, cache, device)
        out = (op_vec + t_v + v_v) / 3.0
    return out / out.norm().clamp_min(1e-12)


def _extract_numeric_list(mapping):
    nums = []
    if isinstance(mapping, dict):
        for k in sorted(mapping):
            v = mapping[k]
            if type(v) in (int, float):
                nums.append(float(v))
            elif isinstance(v, bool):
                nums.append(1.0 if v else 0.0)
    return nums


def encode_kb_record(record, enc_cfg=None, cache=None, device="cpu"):
    """Encode one Typed Rule-KB v2 record into a canonical tensor [enc_dim]."""
    cfg = default_encoder_config() if enc_cfg is None else enc_cfg
    sym_dim, num_dim = cfg["sym_dim"], cfg["num_dim"]
    kind = record["kind"]
    payload = record["payload"]

    kind_oh = torch.zeros(4, dtype=torch.float32, device=device)
    kind_oh[_KIND_TO_IDX[kind]] = 1.0

    if kind == "entity_attr":
        s1 = hash_symbol(payload["entity"], sym_dim, cache, device)
        s2 = hash_symbol("attr:" + payload["attr"], sym_dim, cache, device)
        val = payload["value"]
        if payload["value_type"] in ("float", "int"):
            n1 = encode_numeric(float(val), num_dim, device)
            s3_syms = [payload["unit"], payload["value_type"]] + list(payload.get("tags", ()))
        elif payload["value_type"] == "bool":
            n1 = encode_numeric(1.0 if val else 0.0, num_dim, device)
            s3_syms = ["bool:" + str(val)] + list(payload.get("tags", ()))
        else:
            n1 = torch.zeros(num_dim, dtype=torch.float32, device=device)
            s3_syms = [str(val), payload["value_type"]] + list(payload.get("tags", ()))
        s3 = pool_symbols(s3_syms, sym_dim, cache, device)
        n2 = pool_numerics([record["confidence"], float(record["valid_time"])], num_dim, device)
    elif kind == "relation_edge":
        s1 = hash_symbol(payload["subject"], sym_dim, cache, device)
        s2 = hash_symbol("rel:" + payload["relation"], sym_dim, cache, device)
        obj_v = hash_symbol(payload["object"], sym_dim, cache, device)
        ast_v = encode_predicate_ast(payload.get("condition"), sym_dim, cache, device)
        s3 = obj_v + 0.35 * ast_v
        s3 = s3 / s3.norm().clamp_min(1e-12)
        n1 = encode_numeric(payload["weight"], num_dim, device)
        mod_nums = _extract_numeric_list(payload.get("modifiers"))
        n2 = pool_numerics(mod_nums or [record["confidence"]], num_dim, device)
    elif kind == "effect_card":
        s1 = pool_symbols([payload["owner"], "card:" + payload["card_id"]], sym_dim, cache, device)
        s2 = pool_symbols([
            "cat:" + payload["category"], "trig:" + payload["trigger"],
            "side:" + payload["target_filter"]["side"], "scope:" + payload["target_filter"]["scope"],
        ], sym_dim, cache, device)
        eff_syms = list(payload.get("tags", ()))
        eff_nums = [payload["primary_multiplier"], payload["secondary_multiplier"],
                    float(payload["target_filter"]["count"])]
        for eff in payload.get("effects", ()):
            eff_syms.append("eff:" + eff["kind"])
            for k, v in sorted(eff.get("params", {}).items()):
                if isinstance(v, str) and len(v) <= 64:
                    eff_syms.append("%s:%s" % (k, v))
                elif type(v) in (int, float):
                    eff_nums.append(float(v))
        ast_v = encode_predicate_ast(payload.get("condition"), sym_dim, cache, device)
        s3 = pool_symbols(eff_syms, sym_dim, cache, device) + 0.35 * ast_v
        s3 = s3 / s3.norm().clamp_min(1e-12)
        n1 = pool_numerics(eff_nums, num_dim, device)
        cost_nums = _extract_numeric_list(payload.get("costs"))
        n2 = pool_numerics(cost_nums or [record["confidence"]], num_dim, device)
    else:
        s1 = pool_symbols(["scope:" + payload["scope"], "rule:" + payload["rule_id"]], sym_dim, cache, device)
        s2 = hash_symbol("rule_type:" + payload["rule_type"], sym_dim, cache, device)
        tbl = payload["table"]
        rtype = payload["rule_type"]
        if rtype == "scalar":
            n1 = encode_numeric(float(tbl), num_dim, device)
            n2 = encode_numeric(record["confidence"], num_dim, device)
            s3 = hash_symbol("scalar:" + payload["rule_id"], sym_dim, cache, device)
        elif rtype == "piecewise_table":
            vals = [float(y) for y in tbl["values"]]
            bps = [float(x) for x in tbl["breakpoints"]]
            n1 = pool_numerics(vals, num_dim, device)
            n2 = pool_numerics([vals[0], vals[-1], max(vals), min(vals), bps[-1]], num_dim, device)
            s3 = hash_symbol("piecewise:" + payload["scope"], sym_dim, cache, device)
        elif rtype == "matrix":
            row_keys = sorted(tbl.keys())
            all_vals = [float(v) for r in row_keys for _, v in sorted(tbl[r].items())]
            n1 = pool_numerics(all_vals, num_dim, device)
            n2 = pool_numerics([min(all_vals), max(all_vals), float(len(row_keys))], num_dim, device)
            s3 = pool_symbols(row_keys, sym_dim, cache, device)
        elif rtype == "formula":
            s3 = hash_symbol("expr:" + tbl["expr"], sym_dim, cache, device)
            nums = _extract_numeric_list(tbl.get("params"))
            n1 = pool_numerics(nums or [0.0], num_dim, device)
            n2 = encode_numeric(record["confidence"], num_dim, device)
        else:
            nums = _extract_numeric_list(tbl)
            syms = [str(k) for k in sorted(tbl.keys())]
            s3 = pool_symbols(syms, sym_dim, cache, device)
            n1 = pool_numerics(nums or [0.0], num_dim, device)
            n2 = encode_numeric(float(len(tbl)), num_dim, device)

    return torch.cat((kind_oh, s1, s2, s3, n1, n2), dim=0)


def encode_kb_records_batch(records, enc_cfg=None, cache=None, device="cpu"):
    """Batch-encode a sequence of KB v2 records on CPU, then transfer once to device."""
    cfg = default_encoder_config() if enc_cfg is None else enc_cfg
    if not records:
        return torch.empty((0, cfg["enc_dim"]), dtype=torch.float32, device=device)
    rows = [encode_kb_record(rec, cfg, cache, "cpu") for rec in records]
    batch = torch.stack(rows, dim=0)
    return batch.to(device) if str(device) != "cpu" else batch


def record_routing_buckets(record):
    """Extract sparse inverted-index bucket keys for O(K) query routing."""
    refs = extract_record_refs(record)
    kind = record["kind"]
    payload = record["payload"]
    buckets = []
    for ent in refs["entities"]:
        buckets.append(("entity", ent))
    for rel in refs["relations"]:
        buckets.append(("relation", rel))
    for card in refs["cards"]:
        buckets.append(("card", card))
    for rule in refs["rules"]:
        buckets.append(("rule_scope", rule))
    if kind == "effect_card":
        buckets.append(("card_kind", payload["category"]))
        for tag in payload.get("tags", ()):
            buckets.append(("tag", tag))
    elif kind == "entity_attr":
        buckets.append(("attr", payload["attr"]))
        for tag in payload.get("tags", ()):
            buckets.append(("tag", tag))
    elif kind == "global_rule":
        buckets.append(("card_kind", "global_rule"))
    return tuple(sorted(set(buckets)))
