"""Resolve the shared experiment contract and reject semantic drift."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

from .env import environment, expand

TASK_COUNTS = {"mmlu": 14042, "mmlu_pro": 12032, "gpqa_diamond": 198,
               "gsm8k": 1319, "math500": 500, "aime25": 30}
METHODS = ["opdlm-top16", "dopd-top16", "sft", "eopdlm", "visopd"]
REQUIRED_ACCEPTANCE = (
    "dependency_compatibility", "real_training_rollout_weight_sync_chain", "real_checkpoint_eval_resume_chain",
    "precision_and_no_quantization", "all_16_npus_and_stage_release", "all_methods_update_and_save",
    "checkpoint_boundary_recovery", "periodic_archive_independent_reload", "eval_triggers_retries_and_identity",
    "all_six_task_protocols", "independent_review",
)
IDENTITY_FIELDS = {"configuration_sha256", "code_sha256", "dependencies_sha256", "weights_sha256",
                   "data_sha256", "protocol_sha256"}


class ConfigurationError(ValueError):
    pass


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ConfigurationError(message)


def validate(config):
    require(config["schema_version"] == 1, "Unsupported configuration schema")
    for role, backend in {"controller": "verl", "training": "mindspeed_mm",
                          "generation": "vllm_ascend", "evaluation": "lm_eval_harness"}.items():
        require(config["backends"][role] == backend, f"{role}: backend replacement requires an approved contract")
    require("backbone_study" not in config, "Select visopd and set its method configuration instead")
    require(config["methods"] == METHODS, "Expected all five methods in the frozen order")
    require(set(config["method_configs"]) == set(METHODS), "Method configurations do not match the method list")
    require(config["acceptance"]["required"] == list(REQUIRED_ACCEPTANCE), "Required acceptance checks cannot be removed")
    require(config["resources"]["npu_count"] == 16, "The resource pool must contain 16 NPUs")
    require(config["resources"]["exclusive_phases"] is True and
            config["resources"]["wait_when_other_jobs_active"] is True, "Resource isolation cannot be disabled")
    require(0 < config['resources']['distributed_timeout_seconds'] < config['resources']['worker_timeout_seconds'] <= 3600,
            'Distributed failures and worker lifetimes must have finite ordered deadlines')
    for phase in ["candidate_training", "candidate_generation"]:
        layout = config["resources"][phase]
        require(layout["tp"] * layout["dp"] * layout["pp"] == 16, f"{phase}: incomplete NPU mapping")
    train = config["training"]
    fixed = {"final_round": 483, "samples_per_round": 128, "effective_batch": 8,
             "updates_per_round": 16, "total_updates": 7728, "prompt_count": 61740,
             "sample_positions": 61824, "repeated_prefix_count": 84, "shuffle": False}
    for key, expected in fixed.items():
        require(train[key] == expected, f"training.{key} differs from the approved experiment")
    require(train["seed"] == 10086 and train["sample_order"] == "existing_order_cyclic", "Sample identity/order changed")
    require(train["effective_batch"] * train["updates_per_round"] == train["samples_per_round"],
            "Batching changes the sample budget")
    expected_precision = {"parameter_storage": "float32", "master_weights": "original_fp32_parameters",
                          "optimizer_moments": "float32", "gradient_storage": "float32",
                          "gradient_reduction": "bfloat16", "forward_backward": "bfloat16",
                          "loss_softmax": "float32", "gradient_norm": "float32"}
    require(train["precision"] == expected_precision, "Training precision differs from the frozen baseline")
    expected_optimizer = {"name": "adamw", "learning_rate": 1e-5, "min_learning_rate": 1e-6,
                          "betas": [0.9, 0.999], "epsilon": 1e-8, "weight_decay": 0.0,
                          "foreach": False, "fused": False, "gradient_clip_norm": 1.0,
                          "warmup_updates": 80, "warmup_start": "zero", "schedule": "cosine_by_optimizer_update"}
    require(train["optimizer"] == expected_optimizer, "Optimizer or learning-rate semantics changed")
    require(train["recompute"] == {"enabled": True, "granularity": "decoder_layer",
                                   "use_reentrant": False, "preserve_rng_state": True}, "Recompute semantics changed")
    diffusion = config["diffusion"]
    expected_diffusion = {"block_size": 4, "denoising_steps": 4, "mask_token_id": 151669, "eos_token_id": 151645,
                          "block_alignment": "response", "reconstruction_alignment": "response",
                          "reveal_confidence_threshold": 0.9, "minimum_reveals": "ceil_remaining_over_steps_left",
                          "exclude_eos_from_loss": True, "training_sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0},
                          "evaluation_decoding": "greedy"}
    require(diffusion == expected_diffusion, "Diffusion generation or supervision semantics changed")
    inf = config["inference"]
    for key in ["weight_quantization", "activation_quantization", "kv_quantization"]:
        require(inf[key] is None, f"inference.{key}: quantization is forbidden")
    for key in ["weight_dtype", "compute_dtype", "kv_cache_dtype"]:
        require(inf[key] == "bfloat16", f"inference.{key}: expected unquantized BF16")
    require(inf["reject_quantized_metadata"] is True, "Model metadata checks must remain enabled")
    require(inf["engine_kv_cache_setting"] in ["auto", "bfloat16"], "Quantized engine KV cache setting is forbidden")
    require(inf["attest_at"] == ["startup", "weight_sync", "resume"], "All three inference precision attestations are required")
    checkpoints = config["checkpoints"]
    require((checkpoints["rolling_full_interval"], checkpoints["rolling_full_keep"],
             checkpoints["model_archive_interval"]) == (10, 1, 50), "Checkpoint retention changed")
    for field in ["atomic_publish", "verify_before_latest", "protect_active_references", "final_full_permanent"]:
        require(checkpoints[field] is True, f"checkpoints.{field} cannot be disabled")
    evaluation = config["evaluation"]
    require(evaluation["tasks"] == list(TASK_COUNTS), "All six evaluation tasks are required")
    require(evaluation["periodic_task"] == "gsm8k" and evaluation["periodic_interval"] == 50 and
            evaluation["final_tasks"] == "all", "Evaluation trigger policy changed")
    require(evaluation["retries"] == 2 and evaluation["pause_dependency_chain_on_failure"] is True and
            evaluation["resume_requires_exact_identity"] is True and evaluation["publish_summary_only_when_complete"] is True,
            "Retry, identity or completion protection changed")
    protocol = evaluation["protocol"]
    require(protocol["do_sample"] is False and protocol["temperature"] == 0.0, "Evaluation must be greedy")
    require(protocol["natural_eos"] is True and protocol["stop_on_boxed_answer"] is False,
            "Evaluation must stop on natural EOS, not a detected answer")
    require(protocol["max_new_tokens_excludes_prompt"] is True and protocol["require_prompt_plus_budget_fit"] is True,
            "Generation budget must exclude the prompt and fit the context")
    require(protocol["num_fewshot"] == 0 and protocol["generations_per_doc"] == 1,
            "Expected 0-shot, one generation per document")
    for name, count in TASK_COUNTS.items():
        task = config["task_configs"][name]
        require(task["name"] == name and task["doc_count"] == count, f"{name}: wrong task identity or question count")
        require(task["max_new_tokens"] == 4096, f"{name}: generation budget differs from the frozen protocol")
    for name, method in config["method_configs"].items():
        require(method["name"] == name, f"{name}: method identity mismatch")
    visopd = config["method_configs"]["visopd"]
    require(visopd.get("arm") in ("visible", "suffix", "dense") and
            type(visopd.get("right_paths")) is int and
            visopd == {"name": "visopd", "objective": "visible_conditioned_marginal_cross_entropy",
                       "arm": visopd["arm"], "right_paths": 4, "student_normalization": "full_vocabulary"},
            "Invalid visopd arm, path count, objective or normalization")
    for name in ["opdlm-top16", "dopd-top16"]:
        method = config["method_configs"][name]
        require(method["top_k"] == 16 and method["teacher_topk_normalization"] == "full_vocabulary_mass" and
                method["student_normalization"] == "full_vocabulary", f"{name}: KL normalization changed")
        require(method["future_aware"] == (name == "dopd-top16"), f"{name}: future-aware branch changed")
    eopd = config["method_configs"]["eopdlm"]
    future=config['method_configs']['dopd-top16']
    require(future['future_candidate_top_k']==16 and future['future_correction_strength']==0.5
            and future['future_cache_budget_bytes']>0,'d-OPD candidate correction semantics changed')
    eopd_common = {"name": "eopdlm", "top_k": 16, "student_normalization": "full_vocabulary",
                   "entropy_threshold_nats": 0.8, "reverse_weight": 1.0, "forward_weight": 1.0}
    eopd_v2 = dict(eopd_common, objective="forward_kl_plus_prefix_aligned_low_entropy_skewed_reverse_kl",
                   teacher_topk_normalization="full_vocabulary_mass", entropy_comparison="less_than_or_equal",
                   prefix_alignment="left_complete_only", reverse_skew_alpha=0.05)
    # Historical releases still load their published resolved configuration.
    eopd_v1 = dict(eopd_common, objective="reverse_surrogate_plus_entropy_gated_forward_kl",
                   teacher_topk_normalization="conditional_topk", entropy_comparison="strictly_greater")
    require(eopd in (eopd_v2, eopd_v1) and type(eopd["top_k"]) is int
            and all(type(eopd[key]) in (int, float) for key in ("reverse_weight", "forward_weight")),
            "EOPDLM objective, normalization, gate or coefficients changed")
    require(config["method_configs"]["sft"] == {"name": "sft", "objective": "teacher_label_cross_entropy",
            "labels": "frozen_teacher_sampled", "label_generation": {"temperature": 1.0, "top_p": 1.0,
                "top_k": -1, "seed": 10086, "max_tokens": 4000, "ignore_eos": True, "stop_token_ids": [151645]},
            "supervision": "existing_block_mask_reconstruction",
            "exclude_eos_from_loss": True}, "SFT label or supervision semantics changed")
    monitor = config["monitoring"]
    require(config['logging'] == {'schema_version':1,'metrics_file':'metrics.jsonl','writer':'verl_controller',
            'flush_fsync':True,'distinguish_diagnostic_runs':True,'keep_raw_outputs_for_rescoring':True},
            'The common metric journal and evidence retention policy cannot be disabled')
    require((monitor["collect_interval_seconds"], monitor["inspection_interval_seconds"],
             monitor["collection_stale_seconds"]) == (300, 7200, 600), "Unexpected monitoring intervals")
    require(monitor["stale_interpretation"] == "collection_interrupted", "Stale collection cannot imply a training failure")
    return config


def load(path):
    path = Path(path)
    if path.name == "resolved-config.json":
        return validate(json.loads(path.read_text(encoding="utf-8")))
    import yaml
    if path.name == "experiment.yaml" and not path.exists():
        path = path.with_name("experiment.example.yaml")
    variables = environment(path.parent.parent)

    def read_yaml(source):
        return expand(yaml.safe_load(source.read_text(encoding="utf-8")), variables)

    config = read_yaml(path)
    require(config["methods"] == METHODS, "Expected all five methods in the frozen order")
    require(config["evaluation"]["tasks"] == list(TASK_COUNTS), "Expected the six configured tasks")
    config["method_configs"] = {name: read_yaml(path.parent / "methods" / f"{name}.yaml")
                                for name in config["methods"]}
    config["task_configs"] = {name: read_yaml(path.parent / "tasks" / f"{name}.yaml")
                              for name in config["evaluation"]["tasks"]}
    return validate(config)


def context_request(config, task, prompt_ids, max_model_len):
    """One request budget calculation shared by AR and diffusion adapters."""
    budget = config["task_configs"][task]["max_new_tokens"]
    require(len(prompt_ids) + budget <= max_model_len, f"{task}: complete prompt plus generation exceeds model context")
    return {"prompt_token_ids": list(prompt_ids), "max_tokens": budget, "temperature": 0.0,
            "top_p": 1.0, "n": 1, "ignore_eos": False, "stop": []}


def formal_launch_blockers(config, version_lock, acceptance, *, evidence_root=None, runtime_identity=None):
    """Verify immutable acceptance receipts against the caller's runtime identity.

    Build runtime_identity independently from the frozen release, datasets,
    weights and dependencies before reviewing the evidence offline.
    """
    reasons = []
    try:
        validate(config)
    except (KeyError, TypeError, ConfigurationError) as exc:
        reasons.append(f"Invalid experiment contract: {exc}")
    if version_lock.get("status") != "runtime_verified" or version_lock.get("formal_launch_allowed") is not True:
        reasons.append("Pinned dependencies have not passed runtime compatibility checks")
    if not config["resources"]["layouts_frozen_after_performance_acceptance"]:
        reasons.append("16-NPU layouts and performance thresholds are not frozen")
    identity = fingerprint(config)
    if acceptance.get("configuration_sha256") != identity:
        reasons.append("Acceptance receipts do not match this resolved configuration")
    expected = runtime_identity or {}
    valid_identity = set(expected) == IDENTITY_FIELDS and all(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in expected.values())
    if not valid_identity or expected.get("configuration_sha256") != identity:
        reasons.append("A complete independently derived runtime identity is required")
    root = Path(evidence_root).resolve() if evidence_root is not None else None

    def verified_file(record):
        if root is None:
            raise ValueError("Evidence root is required")
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Evidence path must stay inside the acceptance directory")
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Evidence path escapes the acceptance directory")
        digest = record["sha256"]
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("Invalid evidence digest")
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                hasher.update(block)
        if hasher.hexdigest() != digest:
            raise ValueError("Evidence content hash mismatch")
        return path

    for name in REQUIRED_ACCEPTANCE:
        result = acceptance.get("checks", {}).get(name, {})
        try:
            path = verified_file({"path": result["evidence_path"], "sha256": result["evidence_sha256"]})
            receipt = json.loads(path.read_text(encoding="utf-8"))
            if (receipt.get("schema_version") != 1 or receipt.get("check") != name or
                    receipt.get("passed") is not True or receipt.get("identity") != expected or not valid_identity):
                raise ValueError("Receipt schema, result or runtime identity mismatch")
            artifacts = receipt.get("artifacts")
            if not isinstance(artifacts, list) or not artifacts:
                raise ValueError("Receipt has no underlying runtime artifacts")
            for artifact in artifacts:
                verified_file(artifact)
        except (KeyError, TypeError, ValueError, OSError) as exc:
            reasons.append(f"Unverified acceptance evidence: {name}: {exc}")
    return reasons
