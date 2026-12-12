"""Knowledge HyperCompiler modules: KB -> Dynamic FFN, HyperLoRA, Skill Ops, Fast Weights."""

from .ffn_weights import (
    compare_compiled_ffn_weights, compile_kb_ffn_weights, compile_record_rows,
    dynamic_ffn_forward, freeze_hypercompiler_params, init_hypercompiler_params,
    patch_kb_ffn_weights, route_candidate_slots,
)
from .record_encoder import (
    default_encoder_config, encode_kb_record, encode_kb_records_batch,
    encode_numeric, encode_predicate_ast, hash_symbol, record_routing_buckets,
)

__all__ = [
    "default_encoder_config", "hash_symbol", "encode_numeric",
    "encode_predicate_ast", "encode_kb_record", "encode_kb_records_batch",
    "record_routing_buckets",
    "init_hypercompiler_params", "freeze_hypercompiler_params",
    "compile_record_rows", "compile_kb_ffn_weights", "patch_kb_ffn_weights",
    "route_candidate_slots", "dynamic_ffn_forward", "compare_compiled_ffn_weights",
]
