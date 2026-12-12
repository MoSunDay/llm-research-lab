"""Knowledge HyperCompiler modules: KB -> Dynamic FFN, HyperLoRA, Skill Ops, Fast Weights."""

from .ffn_weights import (
    compare_compiled_ffn_weights, compile_kb_ffn_weights, compile_record_rows,
    dynamic_ffn_forward, freeze_hypercompiler_params, init_hypercompiler_params,
    patch_kb_ffn_weights, route_candidate_slots,
)
from .hyper_lora import (
    apply_hyperlora_layer, compile_hyperlora_from_records, compile_kb_hyperlora,
    freeze_hyperlora_params, init_hyperlora_params, materialize_delta_w,
    patch_kb_hyperlora, pool_global_rules,
)
from .record_encoder import (
    default_encoder_config, encode_kb_record, encode_kb_records_batch,
    encode_numeric, encode_predicate_ast, hash_symbol, record_routing_buckets,
)
from .skill_ops import (
    apply_skill_operator, compare_compiled_skill_ops, compile_kb_skill_ops,
    compile_skill_op_from_features, compile_skill_op_rows, eval_compiled_skill_op,
    freeze_skill_op_params, init_skill_op_params, patch_kb_skill_ops,
)

__all__ = [
    "default_encoder_config", "hash_symbol", "encode_numeric",
    "encode_predicate_ast", "encode_kb_record", "encode_kb_records_batch",
    "record_routing_buckets",
    "init_hypercompiler_params", "freeze_hypercompiler_params",
    "compile_record_rows", "compile_kb_ffn_weights", "patch_kb_ffn_weights",
    "route_candidate_slots", "dynamic_ffn_forward", "compare_compiled_ffn_weights",
    "init_hyperlora_params", "freeze_hyperlora_params", "pool_global_rules",
    "compile_hyperlora_from_records", "compile_kb_hyperlora", "patch_kb_hyperlora",
    "materialize_delta_w", "apply_hyperlora_layer",
    "init_skill_op_params", "freeze_skill_op_params",
    "compile_skill_op_from_features", "compile_skill_op_rows",
    "apply_skill_operator", "eval_compiled_skill_op",
    "compile_kb_skill_ops", "patch_kb_skill_ops", "compare_compiled_skill_ops",
]
