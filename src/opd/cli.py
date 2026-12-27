"""Inspect experiment configuration and the formal task queue."""
import argparse
import json
from pathlib import Path

from .checkpoint import round_actions
from .config import fingerprint, load
from .queue import experiment_queue_plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["validate-config","queue-plan"])
    parser.add_argument("--config", required=True)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    config = load(args.config)
    if args.command=='queue-plan':
        value=json.dumps(experiment_queue_plan(config),ensure_ascii=False,indent=2)+'\n'
        if args.output:args.output.write_text(value,encoding='utf8')
        else:print(value)
        return
    final = config["training"]["final_round"]
    periodic = [i for i in range(1, final) if round_actions(i, final_round=final).evaluate]
    print(json.dumps({"configuration_valid": True, "configuration_sha256": fingerprint(config),
                      "periodic_gsm8k_rounds": periodic, "final_round": final,
                      "formal_launch_verified": False}, indent=2))
