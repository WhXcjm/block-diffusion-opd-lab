"""Fail closed on quantized metadata, effective methods, or actual KV dtype."""

UNQUANTIZED_METHODS = {
    "vllm.model_executor.layers.linear.UnquantizedLinearMethod",
    "vllm.model_executor.layers.vocab_parallel_embedding.UnquantizedEmbeddingMethod",
    "vllm_ascend.ops.linear.AscendUnquantizedLinearMethod",
}


def validate_observation(observation):
    for name in ["model_quantization", "engine_quant_config", "hf_quantization_config", "hf_compression_config"]:
        if observation[name] is not None:
            raise RuntimeError(f"Quantization metadata is forbidden: {name}={observation[name]}")
    unknown = set(observation["quant_methods"]) - UNQUANTIZED_METHODS
    if unknown:
        raise RuntimeError(f"Unverified or quantized compute methods: {sorted(unknown)}")
    if not observation["quant_methods"]:
        raise RuntimeError("No actual linear/embedding methods were inspected")
    if any(observation["quant_fusions"].values()):
        raise RuntimeError("A compiler quantization fusion is enabled")
    if set(observation["parameter_dtypes"]) != {"torch.bfloat16"}:
        raise RuntimeError(f"Inference parameters must be BF16: {observation['parameter_dtypes']}")
    if observation["model_dtype"] != "torch.bfloat16" or observation["resolved_cache_dtype"] != "torch.bfloat16":
        raise RuntimeError("Effective model or resolved cache dtype is not BF16")
    if not observation["kv_tensor_count"] or set(observation["kv_dtypes"]) != {"torch.bfloat16"}:
        raise RuntimeError(f"Actual KV tensors are absent or not BF16: {observation['kv_dtypes']}")
    if observation["engine_cache_setting"] not in ["auto", "bfloat16"]:
        raise RuntimeError("Quantized KV cache setting is forbidden")
    if observation["kv_scales"] != [1.0]:
        raise RuntimeError("Unexpected quantization scale in the attention cache")
    return observation


def validate_compute_observation(observation):
    for key in ['input_dtypes', 'output_dtypes']:
        counts = observation[key]
        if set(counts) != {'torch.bfloat16'} or sum(counts.values()) < 1:
            raise RuntimeError(f'Actual unquantized linear activations are absent or not BF16: {key}={counts}')
    return observation
