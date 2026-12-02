"""Explicit local resource placement; never start or stop inference services."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import socket

from filelock import FileLock
import os
import subprocess
import csv

from metric_toolkit.config import requires_dense


def cpu_auxiliary_config(config):
    """Force auxiliary compute onto CPU; preserve generator transport settings."""
    return replace(
        config,
        parsing=replace(config.parsing, device="cpu"),
        embedding=replace(config.embedding, device="cpu"),
        decision=replace(config.decision, device="cpu"),
    )


def isolate_cli_gpu():
    """Hide CUDA from this client and its children, not the existing server."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


def strategy_available(config, strategy, *, allow_external_decision=False):
    if requires_dense(strategy, config.retrieval.rrf_lexical_weight) and not config.embedding.model:
        raise ValueError("embedding model is not configured")
    if strategy in {"decision", "bm25_decision", "rrf_decision"}:
        if not config.decision.model:
            raise ValueError("decision model is not configured")
        if config.decision.backend != "cross_encoder" and not allow_external_decision:
            raise ValueError(
                "external decision server disabled: its physical GPU allocation "
                "cannot be verified by this CPU-only pilot"
            )


def describe_policy(config, *, allow_external_decision=False, configured_devices=False):
    """Expose effective placement and available strategies, not guessed VRAM."""
    strategies = {}
    for name in ("lexical", "dense", "rrf", "decision", "bm25_decision", "rrf_decision"):
        try:
            strategy_available(config, name, allow_external_decision=allow_external_decision)
            strategies[name] = {"available": True}
        except ValueError as exc:
            strategies[name] = {"available": False, "reason": str(exc)}
    return {
        "host": socket.gethostname(),
        "generator": "existing local-network inference service; placement managed externally",
        "auxiliary_device": "configured" if configured_devices else "cpu",
        "parsing_device": config.parsing.device,
        "embedding_device": config.embedding.device,
        "decision_device": config.decision.device,
        "decision_precision": config.decision.precision,
        "gpu_admission": "caller-owned placement"
        if configured_devices
        else "auxiliary CUDA disabled",
        "strategies": strategies,
    }


def gpu_inventory():
    """Read physical VRAM without reserving it; a snapshot is not a GPU lock."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        devices = []
        for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
            index, uuid, name, total, used, free = row
            devices.append(
                {
                    "index": int(index),
                    "uuid": uuid,
                    "name": name,
                    "total_mib": int(total),
                    "used_mib": int(used),
                    "free_mib": int(free),
                }
            )
        if not devices:
            return {"status": "unavailable", "reason": "no devices reported"}
        return {"status": "observed", "devices": devices}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"status": "unavailable", "reason": type(exc).__name__}


@contextmanager
def auxiliary_gpu(uuid, minimum_free_mib, lock_directory):
    """Lease one physical GPU among cooperating local clients, not unrelated processes."""
    if type(minimum_free_mib) is not int or minimum_free_mib < 1:
        raise ValueError("minimum free GPU memory must be positive")
    if (
        not isinstance(uuid, str)
        or not uuid.startswith("GPU-")
        or not uuid[4:].replace("-", "").isalnum()
    ):
        raise ValueError("provide an actual physical GPU UUID")
    lock_directory = Path(lock_directory)
    lock_directory.mkdir(parents=True, exist_ok=True)
    with FileLock(lock_directory / (uuid + ".lock"), timeout=0):
        snapshot = gpu_inventory()
        devices = [d for d in snapshot.get("devices", []) if d["uuid"] == uuid]
        if len(devices) != 1:
            raise RuntimeError("requested GPU is not present on this physical host")
        if devices[0]["free_mib"] < minimum_free_mib:
            raise RuntimeError("requested GPU has insufficient free VRAM")
        previous = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        try:
            yield devices[0]
        finally:
            if previous is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous
