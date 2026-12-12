"""Zero-vocab tensorizer bridging procedural combat states/KB -> dynareason.core tensors.

Pure functional module (zero classes; strictly <= 400 lines).
Strictly separates observable battle state `s` from compiled KB rule records
`W_kb` so counterfactual rule mutations ONLY change Tier-1 KB inputs (never
leaking oracle features into `s`). Supports variable 3v3 / 5v5 / 10v10 scales.
"""

import numpy as np
import torch

from dynareason.core.hybrid_encoder import hash_typed_symbol, pool_typed_symbols
from dynareason.meta_combat.ruleset_gen import CARD_ARCHETYPES, TACTIC_FAMILIES

SYM_DIM = 24
ENT_NUM_DIM = 16
CARD_NUM_DIM = 12
GLOBAL_NUM_DIM = 12
KB_PRED_TO_IDX = {"counters": 0, "pierces": 1, "immune_to": 2}
KB_FACT_DIM = 2 * SYM_DIM + 4  # [subject_sym(24), object_sym(24), pred_oh(3), amp(1)] = 52
ARCH_TO_IDX = {a: i for i, a in enumerate(CARD_ARCHETYPES)}
TACTIC_TO_IDX = {t: i for i, t in enumerate(TACTIC_FAMILIES)}


def _sym_np(ns, name, cache):
    key = ("cf_sym", ns, name)
    if cache is not None and key in cache:
        return cache[key]
    arr = hash_typed_symbol(ns, name, sym_dim=SYM_DIM, cache=cache, device="cpu").numpy()
    if cache is not None:
        cache[key] = arr
    return arr


def _pool_np(ns, names, cache):
    if not names:
        return np.zeros(SYM_DIM, dtype=np.float32)
    if len(names) == 1:
        return _sym_np(ns, names[0], cache)
    acc = np.zeros(SYM_DIM, dtype=np.float32)
    for n in names:
        acc += _sym_np(ns, n, cache)
    norm = float(np.linalg.norm(acc))
    return (acc / norm) if norm > 1e-12 else acc


def featurize_combat_instance(state, ruleset, oracle_sample, symbol_cache=None):
    """Convert one (state, ruleset, oracle_sample) into NumPy arrays (zero vocab leakage)."""
    units = state["units"]
    n_u = len(units)
    cards = ruleset["cards"]
    n_c = len(cards)
    rels = ruleset["relations"]
    n_r = max(len(rels), 1)
    legal = oracle_sample["legal_actions"]
    n_k = len(legal)
    actor_uid = int(oracle_sample["actor_uid"])

    # 1. Observable battle state `s` (ZERO KB rule parameters leaked here!)
    ent_sym = np.zeros((n_u, SYM_DIM), dtype=np.float32)
    ent_tag = np.zeros((n_u, SYM_DIM), dtype=np.float32)
    ent_num = np.zeros((n_u, ENT_NUM_DIM), dtype=np.float32)
    for i, u in enumerate(units):
        ent_sym[i] = _sym_np("arch", u["arch_id"], symbol_cache)
        ent_tag[i] = _pool_np("tag", u["tags"], symbol_cache)
        hp_r = u["hp"] / max(u["max_hp"], 1.0)
        ent_num[i] = (
            u["hp"], u["max_hp"], hp_r, u["mp"], u["atk"], u["def"], u["spd"],
            u["shield"], u["rage"], 1.0 if u["alive"] else 0.0,
            float(u["side"]), 1.0 if u["is_pet"] else 0.0,
            float(u["sealed"]), float(u["stealth"]),
            float(u["anti_revive"]), float(u["med_used"]),
        )

    # 2. Tier-1 KB Effect Card records (compiled from ruleset KB!)
    card_sym = np.zeros((n_c, SYM_DIM), dtype=np.float32)
    card_tag = np.zeros((n_c, SYM_DIM), dtype=np.float32)
    card_num = np.zeros((n_c, CARD_NUM_DIM), dtype=np.float32)
    for ci, c in enumerate(cards):
        card_sym[ci] = _sym_np("card", c["id"], symbol_cache)
        card_tag[ci] = _sym_np("tag", c["tag"], symbol_cache)
        tside = 0.0 if c["target_side"] == "enemy" else (1.0 if c["target_side"] == "ally" else 2.0)
        card_num[ci] = (
            c["power_pct"], c["heal_pct"], c["shield_pct"], float(c["target_count"]),
            c["mp_cost"], float(c["cooldown"]), c["def_ignore"], c["shield_pierce"],
            c["speed_mod"], 1.0 if c["is_med"] else 0.0,
            float(ARCH_TO_IDX.get(c["archetype"], 0)) / 9.0, tside,
        )

    # 3. Tier-1 KB Relation Edge records (counters / pierces / immune_to)
    kb_facts = np.zeros((n_r, KB_FACT_DIM), dtype=np.float32)
    kb_mask = np.zeros(n_r, dtype=np.bool_)
    for ri, rel in enumerate(rels):
        kb_facts[ri, :SYM_DIM] = _sym_np("tag", rel["subject"], symbol_cache)
        kb_facts[ri, SYM_DIM:2 * SYM_DIM] = _sym_np("tag", rel["object"], symbol_cache)
        pidx = KB_PRED_TO_IDX.get(rel["predicate"], 0)
        kb_facts[ri, 2 * SYM_DIM + pidx] = 1.0
        kb_facts[ri, 2 * SYM_DIM + 3] = float(rel["amp"])
        kb_mask[ri] = True

    # 4. Tier-1 KB Global Rules vector
    gr = ruleset["global_rules"]
    md = gr["med_decay"]
    glob_num = np.array([
        gr["dmg_scale"], gr["def_coeff"], gr["shield_absorb"], gr["burn_dmg_bonus"],
        gr["revive_hp_ratio"], gr["thorns_reflect"], float(gr["med_battle_cap"]),
        float(md[0]), float(md[1]), float(md[2]), float(md[3]), float(state["turn"]),
    ], dtype=np.float32)
    glob_sym = _sym_np("tag", gr["anti_revive_tag"], symbol_cache)

    # 5. Legal (actor, card, target) candidates + Oracle supervision & mechanics GT
    a_idx = np.array([a[0] for a in legal], dtype=np.int64)
    c_idx = np.array([a[1] for a in legal], dtype=np.int64)
    t_idx = np.array([a[2] for a in legal], dtype=np.int64)
    pi = np.array(oracle_sample["pi_oracle"], dtype=np.float32)

    dyn_gt = oracle_sample["dynamics_gt"]
    gt_dmg = np.zeros(n_k, dtype=np.float32)
    gt_lethal = np.zeros(n_k, dtype=np.float32)
    gt_counter = np.zeros(n_k, dtype=np.float32)
    gt_shd_brk = np.zeros(n_k, dtype=np.float32)
    for ki, m in enumerate(dyn_gt):
        tgt = units[int(t_idx[ki])]
        gt_dmg[ki] = np.log1p(max(float(m["damage"]), 0.0) / max(float(tgt["max_hp"]), 1.0))
        gt_lethal[ki] = 1.0 if m["lethal"] else 0.0
        gt_counter[ki] = 1.0 if m["counter_triggered"] else 0.0
        gt_shd_brk[ki] = 1.0 if m["shield_broken"] else 0.0

    # Pairwise unit base speed order [N_u, N_u]
    spds = np.array([u["spd"] for u in units], dtype=np.float32)
    gt_spd_order = (spds[:, None] > spds[None, :]).astype(np.float32)

    return {
        "ent_sym": ent_sym, "ent_tag": ent_tag, "ent_num": ent_num,
        "card_sym": card_sym, "card_tag": card_tag, "card_num": card_num,
        "kb_facts": kb_facts, "kb_mask": kb_mask,
        "glob_sym": glob_sym, "glob_num": glob_num,
        "actor_uid": actor_uid,
        "a_idx": a_idx, "c_idx": c_idx, "t_idx": t_idx,
        "pi_oracle": pi, "v_oracle": float(oracle_sample["v_oracle"]),
        "best_idx": int(oracle_sample["best_idx"]),
        "tactic_id": int(TACTIC_TO_IDX.get(oracle_sample["tactic_family"], 0)),
        "gt_dmg": gt_dmg, "gt_lethal": gt_lethal, "gt_counter": gt_counter,
        "gt_shd_brk": gt_shd_brk, "gt_spd_order": gt_spd_order,
    }


def collate_combat_batch(items, device="cpu"):
    """Pad variable-size (3v3/5v5/10v10, variable catalog C, variable legal K) into GPU tensors."""
    bsz = len(items)
    max_u = max(it["ent_num"].shape[0] for it in items)
    max_c = max(it["card_num"].shape[0] for it in items)
    max_r = max(it["kb_facts"].shape[0] for it in items)
    max_k = max(it["a_idx"].shape[0] for it in items)

    ent_sym = np.zeros((bsz, max_u, SYM_DIM), dtype=np.float32)
    ent_tag = np.zeros((bsz, max_u, SYM_DIM), dtype=np.float32)
    ent_num = np.zeros((bsz, max_u, ENT_NUM_DIM), dtype=np.float32)
    ent_mask = np.zeros((bsz, max_u), dtype=np.bool_)

    card_sym = np.zeros((bsz, max_c, SYM_DIM), dtype=np.float32)
    card_tag = np.zeros((bsz, max_c, SYM_DIM), dtype=np.float32)
    card_num = np.zeros((bsz, max_c, CARD_NUM_DIM), dtype=np.float32)
    card_mask = np.zeros((bsz, max_c), dtype=np.bool_)

    kb_facts = np.zeros((bsz, max_r, KB_FACT_DIM), dtype=np.float32)
    kb_mask = np.zeros((bsz, max_r), dtype=np.bool_)

    glob_sym = np.zeros((bsz, SYM_DIM), dtype=np.float32)
    glob_num = np.zeros((bsz, GLOBAL_NUM_DIM), dtype=np.float32)

    a_idx = np.zeros((bsz, max_k), dtype=np.int64)
    c_idx = np.zeros((bsz, max_k), dtype=np.int64)
    t_idx = np.zeros((bsz, max_k), dtype=np.int64)
    cand_mask = np.zeros((bsz, max_k), dtype=np.bool_)
    pi = np.zeros((bsz, max_k), dtype=np.float32)
    gt_dmg = np.zeros((bsz, max_k), dtype=np.float32)
    gt_lethal = np.zeros((bsz, max_k), dtype=np.float32)
    gt_counter = np.zeros((bsz, max_k), dtype=np.float32)
    gt_shd_brk = np.zeros((bsz, max_k), dtype=np.float32)
    gt_spd = np.zeros((bsz, max_u, max_u), dtype=np.float32)

    v_oracle = np.zeros(bsz, dtype=np.float32)
    best_idx = np.zeros(bsz, dtype=np.int64)
    tactic_id = np.zeros(bsz, dtype=np.int64)
    actor_uid = np.zeros(bsz, dtype=np.int64)

    for b, it in enumerate(items):
        nu, nc, nr, nk = it["ent_num"].shape[0], it["card_num"].shape[0], it["kb_facts"].shape[0], it["a_idx"].shape[0]
        ent_sym[b, :nu] = it["ent_sym"]
        ent_tag[b, :nu] = it["ent_tag"]
        ent_num[b, :nu] = it["ent_num"]
        ent_mask[b, :nu] = True
        card_sym[b, :nc] = it["card_sym"]
        card_tag[b, :nc] = it["card_tag"]
        card_num[b, :nc] = it["card_num"]
        card_mask[b, :nc] = True
        kb_facts[b, :nr] = it["kb_facts"]
        kb_mask[b, :nr] = it["kb_mask"]
        glob_sym[b] = it["glob_sym"]
        glob_num[b] = it["glob_num"]
        a_idx[b, :nk] = it["a_idx"]
        c_idx[b, :nk] = it["c_idx"]
        t_idx[b, :nk] = it["t_idx"]
        cand_mask[b, :nk] = True
        pi[b, :nk] = it["pi_oracle"]
        gt_dmg[b, :nk] = it["gt_dmg"]
        gt_lethal[b, :nk] = it["gt_lethal"]
        gt_counter[b, :nk] = it["gt_counter"]
        gt_shd_brk[b, :nk] = it["gt_shd_brk"]
        gt_spd[b, :nu, :nu] = it["gt_spd_order"]
        v_oracle[b] = it["v_oracle"]
        best_idx[b] = it["best_idx"]
        tactic_id[b] = it["tactic_id"]
        actor_uid[b] = it["actor_uid"]

    def _t(arr):
        return torch.from_numpy(arr).to(device)

    return {
        "ent_sym": _t(ent_sym), "ent_tag": _t(ent_tag), "ent_num": _t(ent_num), "ent_mask": _t(ent_mask),
        "card_sym": _t(card_sym), "card_tag": _t(card_tag), "card_num": _t(card_num), "card_mask": _t(card_mask),
        "kb_facts": _t(kb_facts), "kb_mask": _t(kb_mask),
        "glob_sym": _t(glob_sym), "glob_num": _t(glob_num),
        "a_idx": _t(a_idx), "c_idx": _t(c_idx), "t_idx": _t(t_idx), "cand_mask": _t(cand_mask),
        "pi_oracle": _t(pi), "v_oracle": _t(v_oracle), "best_idx": _t(best_idx),
        "tactic_id": _t(tactic_id), "actor_uid": _t(actor_uid),
        "gt_dmg": _t(gt_dmg), "gt_lethal": _t(gt_lethal), "gt_counter": _t(gt_counter),
        "gt_shd_brk": _t(gt_shd_brk), "gt_spd_order": _t(gt_spd),
    }
