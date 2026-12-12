"""Unified Pure-Functional DynaReason Combat Reasoner (3v3 / 5v5 / 10v10).

Zero classes; strictly <= 400 lines.
Combines verified dynareason.core modules (Looped Reasoning Backbone + Zero-Vocab
Hybrid Encoder + Dynamic Pointer/CTDE/Mechanics Heads) with locked V3-Hybrid
Tier-1 compilation (Sparse Top-K DynFFN over KB relation edges + HyperLoRA over
global rules + Bilinear SkillOp M_op over KB cards) and optional Tier-2 Delta-Rule
episode fast weights. Shared across TODO #14, #15, #16, and Initiative 5.
"""

import math

import torch
import torch.nn.functional as F

from dynareason.core.backbone_presets import (
    backbone_param_summary, freeze_backbone_params, init_looped_backbone_params,
)
from dynareason.core.decision_heads import (
    default_decision_head_config, init_decision_head_params,
    predict_ctde_value, predict_mechanics_aux, score_legal_candidates,
)
from dynareason.core.hybrid_encoder import (
    default_hybrid_encoder_config, encode_entity_tokens,
    encode_global_context_token, encode_skill_cards, init_hybrid_encoder_params,
)
from dynareason.core.looped_backbone import looped_backbone_forward
from dynareason.meta_combat.combat_featurizer import (
    CARD_NUM_DIM, ENT_NUM_DIM, GLOBAL_NUM_DIM, KB_FACT_DIM, SYM_DIM,
)

D_REL_KEY = 2 * SYM_DIM


def _w(out_d, in_d, gen, device, scale=1.0):
    std = math.sqrt(2.0 / max(in_d + out_d, 1)) * float(scale)
    return (torch.randn((int(out_d), int(in_d)), generator=gen, dtype=torch.float32) * std).to(device).requires_grad_(True)


def _b(dim, device, fill=0.0):
    return torch.full((int(dim),), float(fill), dtype=torch.float32, device=device).requires_grad_(True)


def init_combat_reasoner(preset="micro", seed=101, device="cpu",
                         lora_rank=12, op_rank=8, d_op=24, n_unique_layers=None):
    """Initialize pure-functional CombatReasoner params & config (micro ~2.2M, small ~4.8M)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    ov = {"max_steps": 12, "default_steps": 4}
    if n_unique_layers is not None:
        ov["n_unique_layers"] = int(n_unique_layers)
    bb_p, bb_cfg = init_looped_backbone_params(preset, seed=seed, device=device, overrides=ov)
    d = int(bb_cfg["d_model"])
    n_l = int(bb_cfg["n_unique_layers"])

    enc_cfg = default_hybrid_encoder_config(
        d_model=d, sym_dim=SYM_DIM, entity_num_fields=ENT_NUM_DIM,
        card_num_fields=CARD_NUM_DIM, global_num_fields=GLOBAL_NUM_DIM,
    )
    enc_p, enc_cfg = init_hybrid_encoder_params(cfg=enc_cfg, seed=seed + 1, device=device)

    d_rel_out = 16
    head_cfg = default_decision_head_config(d_model=d, d_ptr=min(d, 160), d_op=int(d_op) + 2 * d_rel_out)
    head_p, head_cfg = init_decision_head_params(cfg=head_cfg, seed=seed + 2, device=device)

    params = {}
    for k, v in bb_p.items():
        params["bb." + k] = v
    for k, v in enc_p.items():
        params["enc." + k] = v
    for k, v in head_p.items():
        params["hd." + k] = v

    # Tier-1 V3-Hybrid Compiler weights:
    # 1. Sparse Top-K DynFFN over KB relation edges (counters / pierces / immune_to)
    params["t1.rk.w"] = _w(D_REL_KEY, D_REL_KEY, gen, device, scale=0.05)
    params["t1.rk.b"] = _b(D_REL_KEY, device)
    params["t1.rv.w"] = _w(d_rel_out, 4, gen, device)
    params["t1.rv.b"] = _b(d_rel_out, device)
    params["t1.rb.w"] = _w(1, 4, gen, device, scale=0.4)
    params["t1.rb.b"] = _b(1, device, fill=-3.2)  # threshold suppresses unrelated edges!
    params["t1.rel_log_tau"] = torch.tensor([2.5], dtype=torch.float32, device=device, requires_grad=True)

    # 2. Tier-1 HyperLoRA Delta W_l over global rules
    params["t1.lora_enc.w1"] = _w(64, GLOBAL_NUM_DIM, gen, device)
    params["t1.lora_enc.b1"] = _b(64, device)
    params["t1.lora_gate.w"] = _w(n_l * lora_rank, 64, gen, device, scale=0.5)
    params["t1.lora_gate.b"] = _b(n_l * lora_rank, device)
    params["t1.lora.U"] = (torch.randn((n_l, d, lora_rank), generator=gen) / math.sqrt(d)).to(device).requires_grad_(True)
    params["t1.lora.V"] = (torch.randn((n_l, d, lora_rank), generator=gen) / math.sqrt(d)).to(device).requires_grad_(True)
    params["t1.lora.alpha"] = torch.full((n_l,), 0.25, dtype=torch.float32, device=device, requires_grad=True)

    # 3. Tier-1 Bilinear SkillOp M_op(card_kb, global_rules, rel_hit) applied to log [u; v]
    d_uv = 2 * ENT_NUM_DIM
    op_in = CARD_NUM_DIM + GLOBAL_NUM_DIM + 2 * d_rel_out
    op_h = 128
    params["t1.op.w1"] = _w(op_h, op_in, gen, device)
    params["t1.op.b1"] = _b(op_h, device)
    params["t1.op.w2"] = _w(op_h, op_h, gen, device)
    params["t1.op.b2"] = _b(op_h, device)
    params["t1.op.A.w"] = _w(op_rank * d_uv, op_h, gen, device, scale=0.35)
    params["t1.op.A.b"] = _b(op_rank * d_uv, device)
    params["t1.op.B.w"] = _w(int(d_op) * op_rank, op_h, gen, device, scale=0.35)
    params["t1.op.B.b"] = _b(int(d_op) * op_rank, device)
    params["t1.op.c.w"] = _w(int(d_op), op_h, gen, device, scale=0.35)
    params["t1.op.c.b"] = _b(int(d_op), device)

    # Extra mechanics aux heads (shield break & continuous log damage from pair_h)
    dp = int(head_cfg["d_ptr"])
    params["hd.aux_shd.w"] = _w(1, dp, gen, device, scale=0.5)
    params["hd.aux_shd.b"] = _b(1, device)
    params["hd.aux_dmg_s.w"] = _w(1, dp, gen, device, scale=0.5)
    params["hd.aux_dmg_s.b"] = _b(1, device)
    params["hd.mech_boost.w"] = _w(1, 4, gen, device, scale=0.3)
    params["hd.mech_boost.b"] = _b(1, device)

    cfg = {
        "preset": preset, "bb": bb_cfg, "enc": enc_cfg, "hd": head_cfg,
        "d_model": d, "lora_rank": int(lora_rank), "op_rank": int(op_rank),
        "d_op": int(d_op), "d_rel_out": d_rel_out, "rel_top_k": 2,
    }
    return params, cfg


def freeze_combat_reasoner(params):
    return freeze_backbone_params(params)


def _sub(params, prefix):
    n = len(prefix)
    return {k[n:]: v for k, v in params.items() if k.startswith(prefix)}


def _gather_3d(src, idx):
    d = int(src.shape[-1])
    return src.gather(1, idx.unsqueeze(-1).expand(-1, -1, d))


def _compile_and_query_rel_dynffn(batch, params, cfg):
    """Compile KB relation edges -> Sparse Top-K DynFFN and query per (actor, card, target)."""
    kb = batch["kb_facts"]  # [B, R, 2*SYM+4]
    kb_mask = batch["kb_mask"]  # [B, R]
    so = kb[..., :D_REL_KEY]
    meta = kb[..., D_REL_KEY:]  # [B, R, 4]: pred_oh(3) + amp(1)

    w_k = F.normalize(so + F.linear(so, params["t1.rk.w"], params["t1.rk.b"]), dim=-1, eps=1e-6)
    w_v = F.gelu(F.linear(meta, params["t1.rv.w"], params["t1.rv.b"]))  # [B, R, d_rel]
    b_d = F.linear(meta, params["t1.rb.w"], params["t1.rb.b"]).squeeze(-1)  # [B, R]
    tau = (F.softplus(params["t1.rel_log_tau"]) + 4.0).squeeze()

    # Gather tags for each candidate (actor, card, target)
    act_tag = _gather_3d(batch["ent_tag"], batch["a_idx"])   # [B, K, SYM]
    crd_tag = _gather_3d(batch["card_tag"], batch["c_idx"])  # [B, K, SYM]
    tgt_tag = _gather_3d(batch["ent_tag"], batch["t_idx"])   # [B, K, SYM]
    att_tag = F.normalize(act_tag + crd_tag, dim=-1, eps=1e-6)

    q_fwd = F.normalize(torch.cat((att_tag, tgt_tag), dim=-1), dim=-1, eps=1e-6)  # counters/pierces
    q_rev = F.normalize(torch.cat((tgt_tag, att_tag), dim=-1), dim=-1, eps=1e-6)  # immune_to

    top_k = min(int(cfg["rel_top_k"]), int(w_k.shape[1]))
    d_rel = int(cfg["d_rel_out"])
    bsz, k_len = int(q_fwd.shape[0]), int(q_fwd.shape[1])

    def _query(q_mat):
        scores = torch.einsum("bkd,brd->bkr", q_mat, w_k) * tau + b_d.unsqueeze(1)
        scores = scores.masked_fill(~kb_mask.unsqueeze(1), -1e9)
        ts, ti = torch.topk(scores, k=top_k, dim=-1)  # [B, K, top_k]
        # Hard-thresholded sparse sigmoid gate: unmatched/disjoint edges -> ~0!
        gates = torch.sigmoid(ts) * (ts > -1.5).to(ts.dtype)
        flat_i = ti.reshape(bsz, k_len * top_k)
        v_top = w_v.gather(1, flat_i.unsqueeze(-1).expand(-1, -1, d_rel)).view(bsz, k_len, top_k, d_rel)
        return (gates.unsqueeze(-1) * v_top).sum(dim=2), ti, gates

    out_fwd, ti_f, g_f = _query(q_fwd)
    out_rev, ti_r, g_r = _query(q_rev)
    return torch.cat((out_fwd, out_rev), dim=-1), {"fwd_slots": ti_f, "fwd_gates": g_f, "rev_slots": ti_r, "rev_gates": g_r}


def _compile_hyperlora(glob_num, params, cfg):
    g_s = torch.sign(glob_num) * torch.log1p(glob_num.abs()) * 0.125
    h = F.gelu(F.linear(g_s, params["t1.lora_enc.w1"], params["t1.lora_enc.b1"]))
    n_l = int(cfg["bb"]["n_unique_layers"])
    r = int(cfg["lora_rank"])
    gates = torch.tanh(F.linear(h, params["t1.lora_gate.w"], params["t1.lora_gate.b"])).view(glob_num.shape[0], n_l, r)
    return {"U": params["t1.lora.U"], "V": params["t1.lora.V"], "gates": gates, "alpha": params["t1.lora.alpha"]}


def _compile_apply_skill_ops(batch, rel_feat, params, cfg):
    """Compile bilinear SkillOp M_op for every candidate (actor, card, target)."""
    c_num = _gather_3d(batch["card_num"], batch["c_idx"])  # [B, K, 12]
    c_s = torch.sign(c_num) * torch.log1p(c_num.abs()) * 0.125
    g_s = torch.sign(batch["glob_num"]) * torch.log1p(batch["glob_num"].abs()) * 0.125
    bsz, k_len, _ = c_s.shape
    g_exp = g_s.unsqueeze(1).expand(-1, k_len, -1)
    inp = torch.cat((c_s, g_exp, rel_feat), dim=-1)
    h = F.gelu(F.linear(inp, params["t1.op.w1"], params["t1.op.b1"]))
    h = F.gelu(F.linear(h, params["t1.op.w2"], params["t1.op.b2"]))

    r = int(cfg["op_rank"])
    d_op = int(cfg["d_op"])
    d_uv = 2 * ENT_NUM_DIM
    a_m = F.linear(h, params["t1.op.A.w"], params["t1.op.A.b"]).view(bsz, k_len, r, d_uv)
    b_m = F.linear(h, params["t1.op.B.w"], params["t1.op.B.b"]).view(bsz, k_len, d_op, r)
    c_v = F.linear(h, params["t1.op.c.w"], params["t1.op.c.b"]).view(bsz, k_len, d_op)

    u_num = _gather_3d(batch["ent_num"], batch["a_idx"])
    v_num = _gather_3d(batch["ent_num"], batch["t_idx"])
    uv_raw = torch.cat((u_num, v_num), dim=-1)
    uv = torch.sign(uv_raw) * torch.log1p(uv_raw.abs()) * 0.125
    z = torch.einsum("bkri,bki->bkr", a_m, uv)
    return torch.einsum("bkdr,bkr->bkd", b_m, z) + c_v


def forward_combat_reasoner(batch, params, cfg, num_steps=4, coord_ctx=None,
                            tier2_fast_weights=None, return_trace=False):
    """Forward pass over arbitrary 3v3/5v5/10v10 battle batch returning policy, value & aux."""
    bb_p = _sub(params, "bb.")
    enc_p = _sub(params, "enc.")
    hd_p = _sub(params, "hd.")
    bb_cfg, enc_cfg, hd_cfg = cfg["bb"], cfg["enc"], cfg["hd"]

    # 1. Zero-vocab Hybrid Encoding of state `s` and KB cards
    e_tok = encode_entity_tokens(batch["ent_sym"], batch["ent_tag"], batch["ent_num"], enc_p, enc_cfg)
    g_tok = encode_global_context_token(batch["glob_sym"], batch["glob_num"], enc_p, enc_cfg)
    c_emb = encode_skill_cards(batch["card_sym"], batch["card_tag"], batch["card_num"], enc_p, enc_cfg)

    # 2. Tier-1 V3-Hybrid dynamic weights (HyperLoRA + Sparse Rel DynFFN + Bilinear SkillOp)
    tier1_lora = _compile_hyperlora(batch["glob_num"], params, cfg)
    rel_feat, rel_trace = _compile_and_query_rel_dynffn(batch, params, cfg)
    op_delta = _compile_apply_skill_ops(batch, rel_feat, params, cfg)

    # 3. Tier-0 Weight-Shared Looped Backbone (+ Tier-1 HyperLoRA + optional Tier-2 Fast Weights)
    bsz = int(e_tok.shape[0])
    tok_in = torch.cat((g_tok, e_tok), dim=1)
    g_mask = torch.ones((bsz, 1), dtype=torch.bool, device=e_tok.device)
    tok_mask = torch.cat((g_mask, batch["ent_mask"].to(torch.bool)), dim=1)
    bb_out = looped_backbone_forward(
        tok_in, bb_p, bb_cfg, num_steps=num_steps, token_mask=tok_mask,
        tier1_lora=tier1_lora, tier2_fast_weights=tier2_fast_weights,
        return_trajectory=return_trace,
    )
    # Residual skip preserves undistorted multi-scale Log-Scale entity numerics
    ent_h = bb_out["tokens"][:, 1:, :] + e_tok
    pooled = bb_out["pooled"]

    # 4. Dynamic Legal Candidate Pointer Head + CTDE Value + Mechanics Aux
    op_cat = torch.cat((op_delta, rel_feat), dim=-1)
    dec = score_legal_candidates(
        ent_h, pooled, c_emb, batch["a_idx"], batch["c_idx"], batch["t_idx"],
        batch["cand_mask"], hd_p, hd_cfg, coord_ctx=coord_ctx,
        skill_op_delta=op_cat, return_pair_h=True,
    )
    val = predict_ctde_value(ent_h, pooled, hd_p, entity_mask=batch["ent_mask"])
    aux = predict_mechanics_aux(ent_h, dec["pair_h"], hd_p)
    aux["shield_break_logits"] = F.linear(dec["pair_h"], params["hd.aux_shd.w"], params["hd.aux_shd.b"]).squeeze(-1)
    aux["dmg_pred"] = F.linear(dec["pair_h"], params["hd.aux_dmg_s.w"], params["hd.aux_dmg_s.b"]).squeeze(-1)

    mech_sig = torch.stack((
        torch.sigmoid(aux["lethal_logits"]),
        torch.sigmoid(aux["counter_logits"]),
        torch.sigmoid(aux["shield_break_logits"]),
        aux["dmg_pred"],
    ), dim=-1)
    boost = F.linear(mech_sig, params["hd.mech_boost.w"], params["hd.mech_boost.b"]).squeeze(-1)
    raw_logits = dec["raw_logits"] + boost
    mask_b = batch["cand_mask"].to(torch.bool)
    logits = raw_logits.masked_fill(~mask_b, -1e9)
    probs = F.softmax(logits, dim=-1) * mask_b.to(logits.dtype)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    out = {
        "logits": logits, "raw_logits": raw_logits, "probs": probs,
        "value": val["value"], "ent_h": ent_h, "card_h": c_emb, "pooled": pooled,
        "aux": aux, "ponder_kl": bb_out["ponder_kl"],
    }
    if return_trace:
        out["rel_trace"] = rel_trace
        out["trajectory_slots"] = bb_out.get("trajectory_slots", [])
    return out
