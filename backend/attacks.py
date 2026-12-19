"""Red-Team Attack Injectors for ShuriNet (Objective 3 & 4).

Executes 4 genuine attacks against the real crypto & mesh pipeline:
  1. tamper(envelope) — flips bytes in the real AES-256-GCM ciphertext
                        (caught by Ed25519 signature + GCM auth tag)
  2. replay(envelope) — resends an exact previously verified packet
                        (caught by replay nonce cache)
  3. spoof(registry, src, dst, text) — signs with an attacker's rogue Ed25519
                        key pretending to be `src` (caught by Ed25519 verify)
  4. jam(target)      — emits realistic RF jamming flood telemetry for the
                        ML RandomForest detector to classify & quarantine.
"""

from __future__ import annotations

import base64
from copy import deepcopy
from typing import Any

from cryptography.hazmat.primitives.asymmetric import ed25519


def tamper(envelope: dict[str, Any]) -> dict[str, Any]:
    """Flip a byte inside the real AES-256-GCM ciphertext (MITM tamper)."""
    corrupted = deepcopy(envelope)
    raw = bytearray(base64.b64decode(corrupted["ciphertext"].encode("ascii")))
    if raw:
        raw[0] ^= 0xFF
        if len(raw) > 2:
            raw[len(raw) // 2] ^= 0xAA
    corrupted["ciphertext"] = base64.b64encode(bytes(raw)).decode("ascii")
    hex_ct = bytes(raw).hex()
    corrupted["ciphertext_preview"] = (
        f"{hex_ct[:14]}...{hex_ct[-10:]}" if len(hex_ct) > 24 else hex_ct
    )
    corrupted["attack_type"] = "TAMPER"
    return corrupted


def replay(envelope: dict[str, Any]) -> dict[str, Any]:
    """Clone an old valid signed envelope verbatim (Replay attack)."""
    cloned = deepcopy(envelope)
    cloned["attack_type"] = "REPLAY"
    return cloned


def spoof(registry: Any, src: str, dst: str, text: str) -> dict[str, Any]:
    """Forge a message claiming to be from `src` using a rogue Ed25519 key."""
    rogue_private_key = ed25519.Ed25519PrivateKey.generate()
    forged = registry.encrypt_and_sign(
        src, dst, text, override_sig_private=rogue_private_key
    )
    forged["attack_type"] = "SPOOF"
    return forged


def jam(target: str) -> dict[str, Any]:
    """Generate RF jamming flood telemetry payload for ML anomaly detection."""
    return {
        "target": target,
        "attack_type": "JAM",
        "features": {
            "packet_loss_rate": 0.71,
            "latency_ms": 620.0,
            "jitter_ms": 175.0,
            "sig_fail_rate": 0.16,
            "replay_count": 2.0,
            "flood_rate": 185.0,
            "rssi_drop_db": 38.0,
            "malformed_rate": 0.26,
        },
    }
