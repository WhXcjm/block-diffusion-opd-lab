"""Freeze and verify the exact previously approved cyclic sampling order."""
import hashlib
import json
import os
from pathlib import Path

from .config import fingerprint, require


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_position(position, *, prompt_count, samples_per_round, effective_batch):
    require(position >= 0 and prompt_count > 0, "Invalid sample position")
    require(samples_per_round % effective_batch == 0, "Incomplete optimizer batch")
    return {"position": position, "round": position // samples_per_round + 1,
            "sample_index": position % samples_per_round, "source_index": position % prompt_count,
            "optimizer_step": position // effective_batch + 1,
            "sample_in_update": position % effective_batch}


def freeze_order(config):
    train = config["training"]
    root = Path(config["project_root"])
    prompts = root / train["prepared_prompts"]
    output = (root / train["sample_order_manifest"]).parent / "sample-order.jsonl"
    manifest = root / train["sample_order_manifest"]
    before = file_sha256(prompts)
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        require(previous["prepared_prompts_sha256"] == before and
                previous["sample_order_sha256"] == file_sha256(output), "Existing data identity mismatch")
        require(previous["positions"] == train["sample_positions"], "Existing sampling budget mismatch")
        return previous
    require(not output.exists(), "Unpublished sample order exists; inspect it before continuing")
    records = []
    with prompts.open() as stream:
        for line in stream:
            row = json.loads(line)
            require(isinstance(row["source_id"], int) and len(row["prompt_ids"]) > 0, "Malformed prepared prompt")
            records.append({"source_id": row["source_id"], "prompt_ids_sha256": fingerprint(row["prompt_ids"])})
    require(len(records) == train["prompt_count"], "Prepared prompt count changed")
    require(len({x["source_id"] for x in records}) == len(records), "Duplicate source IDs in prepared data")
    temporary = output.with_name("." + output.name + ".tmp")
    with temporary.open("x") as stream:
        for position in range(train["sample_positions"]):
            row = sample_position(position, prompt_count=len(records), samples_per_round=train["samples_per_round"],
                                  effective_batch=train["effective_batch"])
            row.update(records[row["source_index"]])
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    require(file_sha256(prompts) == before, "Prepared data changed during order generation")
    os.replace(temporary, output)
    result = {"schema_version": 1, "prepared_prompts_sha256": before,
              "source_data_sha256": train["source_data_sha256"],
              "sample_order_sha256": file_sha256(output), "prompt_count": len(records),
              "positions": train["sample_positions"], "final_round": train["final_round"],
              "updates": train["total_updates"], "repeated_prefix_count": train["repeated_prefix_count"],
              "order": train["sample_order"], "shuffle": False}
    temporary = manifest.with_name("." + manifest.name + ".tmp")
    with temporary.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, manifest)
    directory = os.open(manifest.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return result
