import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from opd.checkpoint import round_actions
from opd.config import (ConfigurationError, IDENTITY_FIELDS, REQUIRED_ACCEPTANCE, context_request,
                        fingerprint, formal_launch_blockers, load, validate)
from opd.data import sample_position

CONFIG = Path(__file__).resolve().parents[1] / "configs/experiment.yaml"


class ContractTests(unittest.TestCase):
    def test_distributed_and_worker_failure_deadlines_are_bounded(self):
        for collective,worker in [(0,600),(600,180),(180,0),(180,7200)]:
            config=load(CONFIG)
            config['resources']['distributed_timeout_seconds']=collective
            config['resources']['worker_timeout_seconds']=worker
            with self.assertRaises(ConfigurationError):validate(config)

    def test_last_round_wrap_preserves_all_84_repeated_prompts(self):
        positions = [sample_position(p, prompt_count=61740, samples_per_round=128, effective_batch=8)
                     for p in range(61824)]
        self.assertEqual([r["source_index"] for r in positions[-84:]], list(range(84)))
        self.assertEqual(len({r["source_index"] for r in positions}), 61740)
        self.assertEqual(positions[-1]["round"], 483)
        self.assertEqual(positions[-1]["optimizer_step"], 7728)
        self.assertEqual(sum(r["round"] == 483 for r in positions), 128)

    def test_only_50_rounds_trigger_periodic_evaluation(self):
        events = {n: round_actions(n, final_round=483) for n in range(1, 484)}
        self.assertEqual([n for n, a in events.items() if a.evaluate and n < 483], list(range(50, 451, 50)))
        self.assertTrue(events[10].save_full)
        self.assertEqual(events[10].evaluate, ())
        self.assertTrue(events[50].save_model_archive)
        self.assertTrue(events[483].permanent_full)
        self.assertEqual(len(events[483].evaluate), 6)

    def test_final_periodic_overlap_is_single_gsm8k(self):
        action = round_actions(500, final_round=500)
        self.assertTrue(action.save_full and action.permanent_full)
        self.assertFalse(action.save_model_archive)
        self.assertEqual(action.evaluate.count("gsm8k"), 1)

    def test_quantization_and_precision_drift_are_rejected(self):
        original = load(CONFIG)
        for field in ["weight_quantization", "activation_quantization", "kv_quantization"]:
            config = copy.deepcopy(original)
            config["inference"][field] = "fp8"
            with self.assertRaises(ConfigurationError):
                validate(config)
        original["training"]["precision"]["gradient_reduction"] = "float32"
        with self.assertRaises(ConfigurationError):
            validate(original)

    def test_budget_is_new_tokens_and_overflow_rejected(self):
        config = load(CONFIG)
        for task in config["evaluation"]["tasks"]:
            request = context_request(config, task, [1, 2, 3], 4099)
            self.assertEqual(request["max_tokens"], 4096)
            self.assertFalse(request["ignore_eos"])
            self.assertEqual(request["stop"], [])
            with self.assertRaises(ConfigurationError):
                context_request(config, task, [1, 2, 3, 4], 4099)

    def test_backend_and_engine_quantization_drift_are_rejected(self):
        config = load(CONFIG)
        config["backends"]["training"] = "hf"
        with self.assertRaises(ConfigurationError):
            validate(config)
        config = load(CONFIG)
        config["inference"]["engine_kv_cache_setting"] = "fp8"
        with self.assertRaises(ConfigurationError):
            validate(config)

    def test_loss_normalization_cannot_silently_change(self):
        config = load(CONFIG)
        config["method_configs"]["opdlm-top16"]["teacher_topk_normalization"] = "conditional_topk"
        with self.assertRaises(ConfigurationError):
            validate(config)

    def test_visopd_contract_and_method_isolation(self):
        config = load(CONFIG)
        self.assertEqual(config["methods"], ["opdlm-top16", "dopd-top16", "sft", "eopdlm", "visopd"])
        method = config["method_configs"]["visopd"]
        self.assertEqual((method["arm"], method["right_paths"]), ("visible", 4))
        for arm in ("visible", "suffix", "dense"):
            method["arm"] = arm
            validate(config)
        for change in (dict(arm="legacy"), dict(right_paths=1), dict(right_paths=4.0),
                       dict(student_normalization="top_k"), dict(objective="forward_kl")):
            with self.subTest(change=change), self.assertRaises(ConfigurationError):
                config["method_configs"]["visopd"] = dict(method, **change)
                validate(config)
        with self.assertRaises(ConfigurationError):
            validate(dict(load(CONFIG), backbone_study={"arm": "visible"}))

    def test_eopdlm_v2_contract(self):
        config = load(CONFIG)
        expected = {
            "name": "eopdlm", "objective": "forward_kl_plus_prefix_aligned_low_entropy_skewed_reverse_kl",
            "top_k": 16, "teacher_topk_normalization": "full_vocabulary_mass",
            "student_normalization": "full_vocabulary", "entropy_threshold_nats": 0.8,
            "entropy_comparison": "less_than_or_equal", "prefix_alignment": "left_complete_only",
            "reverse_skew_alpha": 0.05, "reverse_weight": 1.0, "forward_weight": 1.0,
        }
        self.assertEqual(config["method_configs"]["eopdlm"], expected)
        for key, value in {
            "objective": "reverse_surrogate_plus_entropy_gated_forward_kl", "top_k": 8,
            "teacher_topk_normalization": "conditional_topk", "student_normalization": "top_k",
            "entropy_threshold_nats": 0.9, "entropy_comparison": "strictly_greater",
            "prefix_alignment": "all_positions", "reverse_skew_alpha": 0.,
            "reverse_weight": 0.5, "forward_weight": True,
        }.items():
            with self.subTest(key=key):
                config["method_configs"]["eopdlm"] = dict(expected, **{key: value})
                with self.assertRaises(ConfigurationError):
                    validate(config)

    def test_unverified_stack_cannot_become_formal_run(self):
        blockers = formal_launch_blockers(load(CONFIG), {"status": "candidate_reused_sources"}, {})
        self.assertGreaterEqual(len(blockers), len(REQUIRED_ACCEPTANCE) + 3)

    def test_acceptance_list_cannot_be_emptied(self):
        config = load(CONFIG)
        config["acceptance"]["required"] = []
        with self.assertRaises(ConfigurationError):
            validate(config)
        blockers = formal_launch_blockers(config, {"status": "runtime_verified", "formal_launch_allowed": True}, {})
        self.assertTrue(any("real_training_rollout_weight_sync_chain" in r for r in blockers))

    def test_resource_isolation_and_failure_pause_are_required(self):
        for section, field, value in [("resources", "exclusive_phases", False),
                                      ("evaluation", "pause_dependency_chain_on_failure", False),
                                      ("monitoring", "stale_interpretation", "training_failed")]:
            config = load(CONFIG)
            config[section][field] = value
            with self.assertRaises(ConfigurationError):
                validate(config)

    def test_receipt_and_underlying_artifact_tampering_are_detected(self):
        config = load(CONFIG)
        config["resources"]["layouts_frozen_after_performance_acceptance"] = True
        identity = {key: "a" * 64 for key in IDENTITY_FIELDS}
        identity["configuration_sha256"] = fingerprint(config)
        lock = {"status": "runtime_verified", "formal_launch_allowed": True}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "synthetic-unit-test-artifact.json"
            artifact.write_bytes(b"{}")
            acceptance = {"configuration_sha256": fingerprint(config), "checks": {}}
            for name in REQUIRED_ACCEPTANCE:
                receipt = root / f"{name}.json"
                receipt.write_text(json.dumps({"schema_version": 1, "check": name, "passed": True,
                    "identity": identity, "artifacts": [{"path": artifact.name,
                        "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}]}))
                acceptance["checks"][name] = {"evidence_path": receipt.name,
                    "evidence_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()}
            self.assertEqual(formal_launch_blockers(config, lock, acceptance,
                              evidence_root=root, runtime_identity=identity), [])
            artifact.write_bytes(b'{"modified":true}')
            self.assertEqual(len(formal_launch_blockers(config, lock, acceptance,
                              evidence_root=root, runtime_identity=identity)), len(REQUIRED_ACCEPTANCE))
            artifact.write_bytes(b"{}")
            (root / f"{REQUIRED_ACCEPTANCE[0]}.json").write_text("{}")
            self.assertEqual(len(formal_launch_blockers(config, lock, acceptance,
                              evidence_root=root, runtime_identity=identity)), 1)


if __name__ == "__main__":
    unittest.main()
