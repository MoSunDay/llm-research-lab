"""Procedural Combat Ruleset Generator, Deterministic Engine & Fast Oracle (Initiative 4)."""

from .ruleset_gen import (
    CARD_ARCHETYPES,
    SCALE_CONFIGS,
    TACTIC_FAMILIES,
    extract_ruleset_symbols,
    generate_procedural_ruleset,
    kb_v2_to_ruleset,
    ruleset_to_kb_v2,
)
from .sim_engine import (
    battle_state_hash,
    clone_battle_state,
    estimate_action_mechanics,
    evaluate_state_value,
    init_battle_state,
    legal_actions_for_unit,
    resolve_turn,
)
from .sim_oracle import (
    batch_generate_oracle_samples,
    compute_oracle_sample,
    greedy_team_actions,
    random_team_actions,
    score_action_1ply,
    sm_mcts_oracle,
)

__all__ = [
    "SCALE_CONFIGS", "CARD_ARCHETYPES", "TACTIC_FAMILIES",
    "generate_procedural_ruleset", "ruleset_to_kb_v2", "kb_v2_to_ruleset",
    "extract_ruleset_symbols",
    "clone_battle_state", "init_battle_state", "legal_actions_for_unit",
    "estimate_action_mechanics", "resolve_turn", "evaluate_state_value", "battle_state_hash",
    "score_action_1ply", "greedy_team_actions", "random_team_actions",
    "compute_oracle_sample", "sm_mcts_oracle", "batch_generate_oracle_samples",
]
