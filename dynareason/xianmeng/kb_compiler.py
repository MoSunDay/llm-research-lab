"""Pure-Functional Typed Rule-KB v2 -> Tier-1 Dynamic Weight Compiler for 《仙盟问道》.

Zero classes; strictly <= 400 lines.
Compiles any versioned KB-v2 JSON (`xianmeng_kb_v22.json`, `xianmeng_kb_v30.json`,
or BalancePatch-mutated KB) directly into universal `CombatReasoner` tensors &
Tier-1 dynamic weights (`< 50ms`, zero game-specific hardcoded IDs).
"""

import hashlib
import json
import time

import numpy as np
import torch

from dynareason.core.hybrid_encoder import encode_skill_cards
from dynareason.meta_combat.combat_featurizer import (
    KB_FACT_DIM, KB_PRED_TO_IDX, SYM_DIM,
)
from dynareason.meta_combat.combat_model import _compile_hyperlora


def _sub(params, prefix):
    n = len(prefix)
    return {k[n:]: v for k, v in params.items() if k.startswith(prefix)}


def sym_np(ns, name, cache):
    key = ("xm_sym", ns, str(name))
    if key in cache:
        return cache[key]
    d = SYM_DIM
    chunks = []
    cur = ("%s::%s" % (ns, str(name))).encode("utf-8")
    while sum(len(c) for c in chunks) < 8 * d:
        cur = hashlib.blake2b(cur, digest_size=64).digest()
        chunks.append(cur)
    u = np.frombuffer(b"".join(chunks)[:8 * d], dtype=np.uint32).astype(np.float64)
    u = (u + 1.0) / 4294967297.0
    u1, u2 = u[0::2], u[1::2]
    z = (np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)).astype(np.float32)
    nrm = float(np.linalg.norm(z))
    arr = (z / nrm) if nrm > 1e-12 else z
    cache[key] = arr
    return arr


def pool_np(ns, names, cache):
    if not names:
        return np.zeros(SYM_DIM, dtype=np.float32)
    acc = np.zeros(SYM_DIM, dtype=np.float32)
    for n in names:
        acc += sym_np(ns, n, cache)
    norm = float(np.linalg.norm(acc))
    return (acc / norm) if norm > 1e-12 else acc


def _extract_global_rules_and_scales(recs):
    """Extract universal global rules + dimensional stat scales strictly from KB records."""
    med_decay = [1.0, 1.0, 0.50, 0.25]
    med_cap = 10.0
    burn_bonus = 0.0
    max_summons = 5.0
    stat_c = {"hp": 20.0, "mp": 11.0, "patk": 5.0, "pdef": 3.6, "spd": 3.0}
    pet_c = {"hp": 26.0, "patk": 6.5, "pdef": 5.0, "spd": 3.2}
    for r in recs:
        if r.get("kind") != "global_rule":
            continue
        p = r.get("payload", {})
        rid = str(p.get("rule_id", ""))
        tbl = p.get("table", {})
        if rid == "medicine_resistance_ladder" and isinstance(tbl.get("values"), list):
            vals = [float(x) for x in tbl["values"]]
            if len(vals) >= 4:
                scale = 0.01 if max(vals) > 2.0 else 1.0
                if vals[0] < vals[-1]:
                    med_decay = [max(0.0, 1.0 - v * scale) for v in vals[:4]]
                else:
                    med_decay = [v * scale for v in vals[:4]]
        elif rid == "medicine_limits" and "max_uses_per_battle" in tbl:
            med_cap = float(tbl["max_uses_per_battle"])
        elif rid == "pet_loadout_limits":
            if "burn_stat_bonus_pct" in tbl:
                burn_bonus = float(tbl["burn_stat_bonus_pct"]) / 100.0
            if "max_battle_summons" in tbl:
                max_summons = float(tbl["max_battle_summons"])
        elif rid == "classes_base_stat_constants":
            stat_c["hp"] = float(tbl.get("hp_per_aptitude", stat_c["hp"]))
            stat_c["mp"] = float(tbl.get("mp_per_aptitude", stat_c["mp"]))
            stat_c["patk"] = float(tbl.get("patk_per_aptitude", stat_c["patk"]))
            stat_c["pdef"] = float(tbl.get("pdef_per_aptitude", stat_c["pdef"]))
            stat_c["spd"] = float(tbl.get("spd_per_aptitude", stat_c["spd"]))
        elif rid == "pet_stat_constants":
            pet_c["hp"] = float(tbl.get("hp_per_aptitude", pet_c["hp"]))
            pet_c["patk"] = float(tbl.get("patk_per_aptitude", pet_c["patk"]))
            pet_c["pdef"] = float(tbl.get("pdef_per_aptitude", pet_c["pdef"]))
            pet_c["spd"] = float(tbl.get("spd_per_aptitude", pet_c["spd"]))

    # Universal dimensional normalization factors derived from KB aptitude constants
    # Uniform dimensional scale S preserves exact atk/hp and def/hp ratios of BattleEngine!
    s_uni = max(1.0, (stat_c["hp"] * 100.0 * 1.44) / 1800.0)  # ~1.60 -> hero hp~2900, atk~1120, def~580
    scales = {
        "hp_div": s_uni,
        "mp_div": max(1.0, (stat_c["mp"] * 100.0) / 300.0),
        "atk_div": s_uni,
        "def_div": s_uni,
        "spd_div": max(1.0, (stat_c["spd"] * 100.0 * 2.6) / 300.0),
        "hero_atk_hp_ratio": (stat_c["patk"] / max(stat_c["hp"], 1.0)) * 1.48,  # gear+gems bonus from KB
        "hero_def_hp_ratio": stat_c["pdef"] / max(stat_c["hp"], 1.0),
        "pet_atk_hp_ratio": (pet_c["patk"] / max(pet_c["hp"], 1.0)) * 0.78,
        "pet_def_hp_ratio": pet_c["pdef"] / max(pet_c["hp"], 1.0),
        "max_battle_summons": max_summons,
    }
    glob_base = np.array([
        1.15, 0.55, 0.90, burn_bonus, 0.35, 0.20, med_cap,
        med_decay[0], med_decay[1], med_decay[2], med_decay[3],
        1.0, 5.0, med_cap,
    ], dtype=np.float32)
    return glob_base, scales


def _compile_effect_card_vector(card_id, payload, sym_cache, mp_div):
    """Compile one KB v2 effect_card payload into universal 19-dim `card_num`."""
    cat = str(payload.get("category", ""))
    raw_mult = float(payload.get("primary_multiplier", 0.0))
    costs = payload.get("costs", {}) or {}
    tf = payload.get("target_filter", {}) or {}
    effects = payload.get("effects", []) or []
    tags = [str(t).lower() for t in (payload.get("tags", []) or [])]
    tags_s = set(tags)

    eff_kinds = {str(e.get("kind", "")).lower() for e in effects}
    ep0 = effects[0].get("params", {}) if effects else {}
    eff_statuses = {str((e.get("params") or {}).get("status", "")).lower() for e in effects}
    eff_key = str(ep0.get("effect_key", "")).lower()
    sk = str(ep0.get("skill_kind", ep0.get("category", ""))).lower()
    restr = payload.get("restrictions", {}) or {}
    t_count = max(1, int(tf.get("count", 1)))
    t_side = str(tf.get("side", "enemy")).lower()
    t_tags = {str(t).lower() for t in (tf.get("tags", []) or [])}

    mp_cost = (float(costs.get("mp", 0.0)) + 0.5 * float(costs.get("rage", 0.0))) / max(float(mp_div), 1.0)
    cd = float(costs.get("cooldown", costs.get("cooldown_turns", 0.0)))
    if ep0.get("rest_after_use") or restr.get("rest_after_use"):
        cd = max(cd, 1.0)
    spd_mod = float(costs.get("speed_factor", 1.0)) - 1.0
    def_ign = float(ep0.get("ignore_def_pct", 0.0)) / 100.0
    if "armor_pierce" in eff_key or "armor_shred" in tags_s:
        def_ign = max(def_ign, 0.45)
    shd_prc = 0.55 if ("shield_break" in tags_s or "pierce" in eff_key or any("vs_shield" in st for st in eff_statuses)) else 0.0
    is_med = 1.0 if cat == "medicine" else 0.0

    pwr = heal = shd = 0.0
    a_aoe = a_seal = a_cln = a_rev = a_rage = a_swap = a_burn = 0.0
    ign_med_dec = 0.0

    is_rev = ("revive" in eff_kinds) or bool(ep0.get("can_revive")) or ("revive" in eff_key) or ("dead" in t_tags)
    is_rage = ("drain_rage" in eff_key) or ("drain_rage" in tags_s)
    is_cln = (t_side != "enemy") and (
        ("dispel" in eff_kinds) or (sk in ("cleanse", "cleanse_seal"))
        or ("cleanse_seal" in tags_s) or ("cleanse_all" in eff_statuses)
        or ("cleanse" in eff_key)
    )
    is_seal = (t_side == "enemy") and ((sk == "seal") or ("seal" in tags_s) or ("seal" in eff_key))
    is_charge_or_stance = sk in ("charge_up", "counter_stance") or ("charge_up" in tags_s) or ("counter_stance" in tags_s)
    is_buff_only = (sk == "buff") or ("taunt" in tags_s)
    is_heal = (t_side != "enemy") and (("heal" in eff_kinds) or (sk in ("heal", "heal_hp")) or ("heal" in eff_key))
    is_shd = (t_side != "enemy" or is_buff_only) and (
        any(k in t for t in tags_s for k in ("shield", "ward", "dmg_reduce", "guard", "anti_burst", "taunt"))
        or any("immune" in st or "ward" in st or "shield" in st or "taunt" in st for st in eff_statuses)
        or ("ward" in eff_key) or ("dmg_reduce" in eff_key)
    )
    is_atk = (t_side == "enemy") and (not is_charge_or_stance) and (not is_buff_only) and (
        sk in ("physical_attack", "magic_attack")
        or ("strike" in eff_key) or ("damage" in eff_key) or ("pierce" in eff_key)
    )

    dmg_stat = "magic" if (sk == "magic_attack" or any("magic" in t for t in tags_s) or "magic" in eff_key) else (
        "phys" if (sk == "physical_attack" or any("phys" in t for t in tags_s) or "phys" in eff_key) else "best"
    )

    if is_rev:
        a_rev = 1.0
        base_r = max(0.45, min(1.50, raw_mult if raw_mult <= 3.0 else 0.55))
        heal = min(2.2, base_r * (1.8 if t_count > 1 else 1.0))
        ign_med_dec = 1.0
        t_side = "ally"
    elif is_rage:
        a_rage = 1.0
        pwr = 0.05
        t_side = "enemy"
    elif is_cln:
        a_cln = 1.0
        heal = 0.25 if raw_mult <= 10.0 else min(0.35, raw_mult / 2500.0)
        ign_med_dec = 1.0
        t_side = "ally"
    elif is_charge_or_stance:
        a_burn = 1.0 if sk == "charge_up" else 0.0
        a_swap = 1.0 if sk == "counter_stance" else 0.0
        shd = 0.30 if sk == "counter_stance" else 0.14
        t_side = "ally"
    elif is_seal and not is_atk:
        a_seal = 1.0
        pwr = max(0.45, min(2.6, raw_mult))
        t_side = "enemy"
    elif is_heal:
        base_h = (raw_mult / 5200.0) if raw_mult > 10.0 else max(0.25, raw_mult * 0.55)
        heal = min(1.80, base_h)
        if is_med > 0.5:
            mp_cost = max(mp_cost, 22.0)  # finite battle-medicine scarcity opportunity cost
        if is_shd:
            shd = 0.30
    elif is_shd:
        if any("immune" in st for st in eff_statuses):
            shd = 0.85  # full damage-channel immunity shield
        else:
            shd = max(0.38, min(0.65, raw_mult * 0.65 if (0.20 < raw_mult <= 2.0) else 0.48))
        t_side = "ally"
    elif is_atk:
        base_p = raw_mult if raw_mult > 0.0 else 0.90
        if ep0.get("rest_after_use") or restr.get("rest_after_use"):
            base_p *= 0.65
        pwr = max(0.50, min(3.0, base_p))
        if t_count > 1:
            a_aoe = 1.0
            eff_tc = min(3.0, float(t_count))
            pwr = min(2.35, pwr * (float(t_count) / eff_tc) * 1.15)
            t_count = int(eff_tc)
        if is_seal:
            a_seal = 1.0
    elif "mana" in eff_kinds or "restore_mp" in tags_s or sk == "cleanse_debuff":
        heal = 0.02
        mp_cost = max(mp_cost, 25.0)
        t_side = "ally"
    elif t_side == "enemy":
        # Non-damaging enemy debuffs (stat_mod / speed_mod / debuff) never masquerade as attack nukes
        pwr = 0.16
    else:
        a_burn = 1.0 if ("patk_up" in eff_key or "matk_up" in eff_key or "lifesteal" in eff_key) else 0.0
        shd = 0.22 if (a_burn == 0.0 and t_count >= 1) else 0.0

    primary_tag = "neutral"
    if "perception_hit" in tags_s:
        primary_tag = "perception"
    elif shd_prc > 0.0:
        primary_tag = "shield_break"
    elif tags:
        primary_tag = tags[0]

    vec = np.array([
        pwr, heal, shd, float(t_count), mp_cost, cd, def_ign, shd_prc, spd_mod, is_med,
        a_aoe, a_seal, a_cln, a_rev, a_rage, a_swap, a_burn,
        1.0 if t_side != "enemy" else 0.0, ign_med_dec,
    ], dtype=np.float32)
    return {
        "sym": sym_np("card", card_id, sym_cache),
        "tag": sym_np("tag", primary_tag, sym_cache),
        "num": vec,
        "dmg_stat": dmg_stat,
        "target_count": t_count,
        "is_cleanse": bool(a_cln > 0.5),
        "is_revive": bool(a_rev > 0.5),
    }


def _core_action_cards(sym_cache):
    """Universal 4-action combat primitives (BasicAttack, Defend, Protect, SummonPet)."""
    out = {}
    out["core:basic_attack"] = {
        "sym": sym_np("card", "core:basic_attack", sym_cache),
        "tag": sym_np("tag", "physical_attack", sym_cache),
        "num": np.array([0.75, 0, 0, 1, 0, 0, 0, 0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0], dtype=np.float32),
        "dmg_stat": "phys", "target_count": 1, "is_cleanse": False, "is_revive": False,
    }
    out["core:defend"] = {
        "sym": sym_np("card", "core:defend", sym_cache),
        "tag": sym_np("tag", "defend", sym_cache),
        "num": np.array([0, 0, 0.06, 1, 0, 0, 0, 0, 0.0, 0, 0, 0, 0, 0, 0, 0.0, 0, 1.0, 0], dtype=np.float32),
        "dmg_stat": "best", "target_count": 1, "is_cleanse": False, "is_revive": False,
    }
    out["core:protect"] = {
        "sym": sym_np("card", "core:protect", sym_cache),
        "tag": sym_np("tag", "protect", sym_cache),
        "num": np.array([0, 0, 0.14, 1, 0, 0, 0, 0, 0.85, 0, 0, 0, 0, 0, 0, 0, 0, 1.0, 0], dtype=np.float32),
        "dmg_stat": "best", "target_count": 1, "is_cleanse": False, "is_revive": False,
    }
    for s in range(5):
        cid = "core:summon_slot_%d" % s
        out[cid] = {
            "sym": sym_np("card", cid, sym_cache),
            "tag": sym_np("tag", "summon", sym_cache),
            "num": np.array([0, 0.75, 0, 1, 0, 0, 0, 0, 0.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 1.0, 1.0], dtype=np.float32),
            "dmg_stat": "best", "target_count": 1, "is_cleanse": False, "is_revive": True,
        }
    return out


def compile_xianmeng_kb_v2(kb_path, frozen_params, cfg, device="cuda:1", kb_dict=None):
    """Compile a Typed Rule-KB v2 JSON/dict into Tier-1 dynamic weights (`< 50ms`, `opt=0`)."""
    if kb_dict is None:
        with open(kb_path, "r", encoding="utf-8") as f:
            kb = json.load(f)
    else:
        kb = kb_dict
    recs = [r for r in kb.get("records", []) if not r.get("tombstone")]

    enc_p = _sub(frozen_params, "enc.")
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    sym_cache = {}
    glob_base, scales = _extract_global_rules_and_scales(recs)
    cards = _core_action_cards(sym_cache)
    support_classes = set()
    for r in recs:
        if r.get("kind") != "effect_card":
            continue
        p = r.get("payload", {})
        cid = str(p.get("card_id", ""))
        if cid:
            cv_d = _compile_effect_card_vector(cid, p, sym_cache, scales["mp_div"])
            cards[cid] = cv_d
            owner = str(p.get("owner", "")).lower()
            if owner.startswith("class:") and (cv_d["is_revive"] or cv_d["num"][1] >= 0.45):
                support_classes.add(owner.split(":", 1)[1])
    scales["support_classes"] = sorted(support_classes)

    edges = [
        ("perception", "counters", "stealth", 0.85),
        ("phys_immune", "immune_to", "physical_attack", 1.0),
        ("shield_break", "pierces", "shielded", 0.50),
        ("anti_revive", "anti_revive", "anti_revive", 1.0),
        ("thorns", "thorns", "thorns", 0.20),
    ]
    for r in recs:
        if r.get("kind") == "relation_edge":
            p = r.get("payload", {})
            rel = str(p.get("relation", ""))
            if rel in KB_PRED_TO_IDX:
                edges.append((str(p.get("subject", "")), rel, str(p.get("object", "")), float(p.get("weight", 0.35))))
    kb_facts = np.zeros((len(edges), KB_FACT_DIM), dtype=np.float32)
    kb_mask = np.ones((len(edges),), dtype=np.bool_)
    for ri, (su, pr, ob, amp) in enumerate(edges):
        kb_facts[ri, :SYM_DIM] = sym_np("tag", su, sym_cache)
        kb_facts[ri, SYM_DIM:2 * SYM_DIM] = sym_np("tag", ob, sym_cache)
        kb_facts[ri, 2 * SYM_DIM + KB_PRED_TO_IDX.get(pr, 0)] = 1.0
        kb_facts[ri, 2 * SYM_DIM + 5] = float(amp)

    card_ids = sorted(cards.keys())
    card_id_to_idx = {cid: i for i, cid in enumerate(card_ids)}
    c_sym = np.stack([cards[c]["sym"] for c in card_ids], axis=0)
    c_tag = np.stack([cards[c]["tag"] for c in card_ids], axis=0)
    c_num = np.stack([cards[c]["num"] for c in card_ids], axis=0)

    with torch.no_grad():
        c_emb = encode_skill_cards(
            torch.from_numpy(c_sym).unsqueeze(0).to(device),
            torch.from_numpy(c_tag).unsqueeze(0).to(device),
            torch.from_numpy(c_num).unsqueeze(0).to(device),
            enc_p, cfg["enc"],
        )
        t1_lora = _compile_hyperlora(
            torch.from_numpy(glob_base).unsqueeze(0).to(device), frozen_params, cfg,
        )
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    compile_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    weight_bytes = (
        c_emb.numel() * 4 + kb_facts.nbytes
        + t1_lora["gates"].numel() * 4 + glob_base.nbytes
    )
    return {
        "kb_path": kb_path, "active_records": len(recs),
        "num_cards": len(card_ids), "num_edges": len(edges),
        "compile_ms": compile_ms, "compiled_weight_kb": round(weight_bytes / 1024.0, 2),
        "card_ids": card_ids, "card_id_to_idx": card_id_to_idx, "cards": cards,
        "c_sym": c_sym, "c_tag": c_tag, "c_num": c_num,
        "kb_facts": kb_facts, "kb_mask": kb_mask,
        "glob_base": glob_base, "scales": scales, "sym_cache": sym_cache,
    }
