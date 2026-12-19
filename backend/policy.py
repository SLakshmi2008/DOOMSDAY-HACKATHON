"""Single configuration & rules engine for ShuriNet (i7 hub).

All routing weights, reliability (Obj 2), security/quarantine (Obj 3),
ML thresholds (Obj 4), and 2:00 PM Doomsday Twist switches live here so
the entire system can be re-tuned live via POST /api/policy without
rewriting core modules.
"""

from __future__ import annotations

from copy import deepcopy
from threading import RLock
from typing import Any

DEFAULT_POLICY: dict[str, Any] = {
    # --- Objective 2: Reliable Emergency Transmission ---
    "dtn_enabled": True,
    "max_retries": 3,
    "queue_ttl_sec": 3600,
    "priority_order": ["CRITICAL", "HIGH", "NORMAL"],
    "priority_ml_enabled": True,
    "priority_keyword_boost": True,
    "bandwidth_cap_bytes": 4096,
    "compression_enabled": False,
    # --- Objective 3: Security & Integrity ---
    "require_signature": True,
    "enforce_replay_check": True,
    "replay_window_sec": 120,
    "encryption_mode": "X25519-AES-256-GCM",
    "key_rotation_interval_sec": 300,
    # --- Objective 4: Failure Detection & Self-Healing Routing ---
    "routing_weights": {
        "latency": 0.4,
        "loss": 2.5,
        "trust": 1.5,
        "energy": 0.0,
    },
    "max_hops": 6,
    "anomaly_enabled": True,
    "quarantine_threshold": 0.72,
    "prediction_warning_threshold": 0.55,
    "auto_quarantine": True,
    "global_packet_loss": 0.0,
    # --- 2:00 PM Doomsday Twist Hooks (Two-Universe Relay Blackout) ---
    "twist_mode": False,
    "twist_label": "BASELINE_PRE_TWIST",
    "blackout_scenario": "none",
    "blackout_relays": [],
    "critical_only_degraded": False,
    "integrity_reverify_on_flush": True,
}

PRIORITY_RANK: dict[str, int] = {
    "CRITICAL": 0,
    "HIGH": 1,
    "NORMAL": 2,
}

_lock = RLock()
_POLICY: dict[str, Any] = deepcopy(DEFAULT_POLICY)


def _deep_merge(target: dict[str, Any], patch: dict[str, Any]) -> None:
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = deepcopy(value)


def get_policy() -> dict[str, Any]:
    """Return a deep copy of the active runtime policy."""
    with _lock:
        return deepcopy(_POLICY)


def update_policy(updates: dict[str, Any]) -> dict[str, Any]:
    """Validate and merge runtime policy updates (supports nested dicts)."""
    if not isinstance(updates, dict):
        raise ValueError("Policy update payload must be a JSON object.")

    with _lock:
        candidate = deepcopy(_POLICY)
        _deep_merge(candidate, updates)

        # Light sanity clamping so bad sliders/requests can't break routing
        if "quarantine_threshold" in candidate:
            candidate["quarantine_threshold"] = max(
                0.1, min(0.99, float(candidate["quarantine_threshold"]))
            )
        if "prediction_warning_threshold" in candidate:
            candidate["prediction_warning_threshold"] = max(
                0.05, min(0.95, float(candidate["prediction_warning_threshold"]))
            )
        if "global_packet_loss" in candidate:
            candidate["global_packet_loss"] = max(
                0.0, min(0.95, float(candidate["global_packet_loss"]))
            )
        if "max_retries" in candidate:
            candidate["max_retries"] = max(1, min(10, int(candidate["max_retries"])))
        if "max_hops" in candidate:
            candidate["max_hops"] = max(1, min(20, int(candidate["max_hops"])))
        if "replay_window_sec" in candidate:
            candidate["replay_window_sec"] = max(
                5, min(3600, int(candidate["replay_window_sec"]))
            )

        _POLICY.clear()
        _POLICY.update(candidate)
        return deepcopy(_POLICY)


def reset_policy() -> dict[str, Any]:
    """Restore policy to DEFAULT_POLICY."""
    with _lock:
        _POLICY.clear()
        _POLICY.update(deepcopy(DEFAULT_POLICY))
        return deepcopy(_POLICY)


def priority_sort_key(priority: str) -> int:
    """Lower number = sent first from the DTN offline queue."""
    with _lock:
        order = _POLICY.get("priority_order", ["CRITICAL", "HIGH", "NORMAL"])
    if priority in order:
        return order.index(priority)
    return PRIORITY_RANK.get(priority, 99)
