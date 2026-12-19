"""Real Zero-Trust Cryptography Layer for ShuriNet (Objective 3).

Implements genuine, industry-standard cryptographic primitives using
Python's `cryptography` package (no fake Base64 or toy XOR!):
  - X25519 ECDH key agreement + HKDF-SHA256 key derivation
  - AES-256-GCM authenticated end-to-end encryption (relays see only ciphertext)
  - Ed25519 digital signatures (proves sender authenticity & integrity)
  - Replay protection (seen-nonce set + timestamp freshness window)
  - Twist-ready live key rotation (`rotate_node_keys` / `rotate_all_keys`)
"""

from __future__ import annotations

import base64
import hashlib
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

ENCRYPTION_MODE = "X25519-AES-256-GCM+Ed25519"
_DEFAULT_NODES = ["E-616", "R-1", "R-2", "R-3", "R-4", "R-5", "E-838"]


def _b64e(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


@dataclass
class NodeKeypair:
    node_id: str
    enc_private: x25519.X25519PrivateKey
    enc_public: x25519.X25519PublicKey
    sig_private: ed25519.Ed25519PrivateKey
    sig_public: ed25519.Ed25519PublicKey
    key_version: int = 1

    def fingerprint(self) -> str:
        raw = self.sig_public.public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        return hashlib.sha256(raw).hexdigest()[:12]


class KeyRegistry:
    """In-memory per-node X25519 + Ed25519 key registry with live rotation."""

    def __init__(self, node_ids: list[str] | None = None) -> None:
        self._keys: dict[str, NodeKeypair] = {}
        self.key_generation: int = 1
        for nid in node_ids or _DEFAULT_NODES:
            self.ensure_node(nid)

    def _new_pair(self, node_id: str, version: int = 1) -> NodeKeypair:
        enc_priv = x25519.X25519PrivateKey.generate()
        sig_priv = ed25519.Ed25519PrivateKey.generate()
        return NodeKeypair(
            node_id=node_id,
            enc_private=enc_priv,
            enc_public=enc_priv.public_key(),
            sig_private=sig_priv,
            sig_public=sig_priv.public_key(),
            key_version=version,
        )

    def ensure_node(self, node_id: str) -> NodeKeypair:
        if node_id not in self._keys:
            self._keys[node_id] = self._new_pair(node_id, version=1)
        return self._keys[node_id]

    def rotate_node(self, node_id: str) -> dict[str, Any]:
        old = self.ensure_node(node_id)
        new_pair = self._new_pair(node_id, version=old.key_version + 1)
        self._keys[node_id] = new_pair
        return {
            "node_id": node_id,
            "key_version": new_pair.key_version,
            "fingerprint": new_pair.fingerprint(),
        }

    def rotate_all(self) -> dict[str, Any]:
        self.key_generation += 1
        rotated = [self.rotate_node(nid) for nid in sorted(self._keys.keys())]
        return {
            "key_generation": self.key_generation,
            "rotated_count": len(rotated),
            "nodes": rotated,
        }

    def public_summary(self) -> dict[str, dict[str, Any]]:
        return {
            nid: {"key_version": kp.key_version, "fingerprint": kp.fingerprint()}
            for nid, kp in self._keys.items()
        }

    def _derive_aes_key(
        self, sender_priv: x25519.X25519PrivateKey, receiver_pub: x25519.X25519PublicKey
    ) -> bytes:
        shared_secret = sender_priv.exchange(receiver_pub)
        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=b"shurinet-e2ee-v1",
        )
        return hkdf.derive(shared_secret)

    def _signing_payload(
        self,
        src: str,
        dst: str,
        nonce_hex: str,
        timestamp: float,
        ciphertext_b64: str,
        key_version: int,
    ) -> bytes:
        return f"{src}|{dst}|{nonce_hex}|{timestamp:.3f}|{key_version}|{ciphertext_b64}".encode(
            "utf-8"
        )

    def encrypt_and_sign(
        self,
        src: str,
        dst: str,
        text: str,
        nonce: str | None = None,
        override_sig_private: ed25519.Ed25519PrivateKey | None = None,
    ) -> dict[str, Any]:
        """Encrypt `text` for `dst` (X25519 + AES-256-GCM) and sign as `src` (Ed25519)."""
        sender = self.ensure_node(src)
        receiver = self.ensure_node(dst)

        aes_key = self._derive_aes_key(sender.enc_private, receiver.enc_public)
        gcm_nonce = os.urandom(12)  # 96-bit unique GCM IV
        msg_nonce = nonce or uuid.uuid4().hex[:16]
        timestamp = time.time()
        aad = f"{src}->{dst}|{msg_nonce}".encode("utf-8")

        ct_bytes = AESGCM(aes_key).encrypt(gcm_nonce, text.encode("utf-8"), aad)
        ct_b64 = _b64e(ct_bytes)
        ct_hex = ct_bytes.hex()

        signing_data = self._signing_payload(
            src, dst, msg_nonce, timestamp, ct_b64, sender.key_version
        )
        signer = override_sig_private or sender.sig_private
        sig_bytes = signer.sign(signing_data)
        sig_hex = sig_bytes.hex()

        return {
            "src": src,
            "dst": dst,
            "nonce": msg_nonce,
            "gcm_iv": _b64e(gcm_nonce),
            "timestamp": round(timestamp, 3),
            "key_version": sender.key_version,
            "ciphertext": ct_b64,
            "ciphertext_preview": f"{ct_hex[:14]}...{ct_hex[-10:]}" if len(ct_hex) > 24 else ct_hex,
            "signature": _b64e(sig_bytes),
            "signature_preview": f"{sig_hex[:12]}...{sig_hex[-8:]}",
            "mode": ENCRYPTION_MODE,
            "signature_valid": True,
        }

    def verify_and_decrypt(
        self,
        envelope: dict[str, Any],
        replay_cache: set[str] | None = None,
        replay_window_sec: int = 120,
        require_signature: bool = True,
        enforce_replay_check: bool = True,
    ) -> dict[str, Any]:
        """Verify replay freshness, Ed25519 signature, and decrypt AES-256-GCM."""
        src = str(envelope["src"])
        dst = str(envelope["dst"])
        msg_nonce = str(envelope["nonce"])
        timestamp = float(envelope["timestamp"])
        key_version = int(envelope.get("key_version", 1))
        ct_b64 = str(envelope["ciphertext"])
        sig_b64 = str(envelope["signature"])
        gcm_iv = _b64d(str(envelope["gcm_iv"]))

        # 1. Replay & freshness check
        now = time.time()
        age = abs(now - timestamp)
        if enforce_replay_check:
            if age > float(replay_window_sec):
                return {
                    "ok": False,
                    "plaintext": None,
                    "signature_valid": False,
                    "replay_detected": True,
                    "tampered": False,
                    "error": f"EXPIRED_TIMESTAMP ({age:.1f}s > {replay_window_sec}s)",
                }
            if replay_cache is not None and msg_nonce in replay_cache:
                return {
                    "ok": False,
                    "plaintext": None,
                    "signature_valid": True,
                    "replay_detected": True,
                    "tampered": False,
                    "error": f"DUPLICATE_NONCE ({msg_nonce})",
                }

        sender = self.ensure_node(src)
        receiver = self.ensure_node(dst)

        # 2. Ed25519 digital signature check
        sig_valid = True
        if require_signature:
            signing_data = self._signing_payload(
                src, dst, msg_nonce, timestamp, ct_b64, key_version
            )
            try:
                sender.sig_public.verify(_b64d(sig_b64), signing_data)
            except (InvalidSignature, ValueError):
                sig_valid = False
                return {
                    "ok": False,
                    "plaintext": None,
                    "signature_valid": False,
                    "replay_detected": False,
                    "tampered": True,
                    "error": "INVALID_ED25519_SIGNATURE",
                }

        # 3. X25519 ECDH + AES-256-GCM authenticated decrypt
        aes_key = self._derive_aes_key(receiver.enc_private, sender.enc_public)
        aad = f"{src}->{dst}|{msg_nonce}".encode("utf-8")
        try:
            plaintext = AESGCM(aes_key).decrypt(gcm_iv, _b64d(ct_b64), aad).decode(
                "utf-8"
            )
        except (InvalidTag, ValueError):
            return {
                "ok": False,
                "plaintext": None,
                "signature_valid": sig_valid,
                "replay_detected": False,
                "tampered": True,
                "error": "AES_GCM_AUTH_TAG_FAILED",
            }

        if replay_cache is not None:
            replay_cache.add(msg_nonce)

        return {
            "ok": True,
            "plaintext": plaintext,
            "signature_valid": sig_valid,
            "replay_detected": False,
            "tampered": False,
            "error": None,
        }


# Shared module-level registry for plug-and-play imports from backend.main
default_registry = KeyRegistry()


def encrypt_and_sign(src: str, dst: str, text: str, nonce: str | None = None) -> dict[str, Any]:
    return default_registry.encrypt_and_sign(src, dst, text, nonce=nonce)


def verify_and_decrypt(
    envelope: dict[str, Any],
    replay_cache: set[str] | None = None,
    replay_window_sec: int = 120,
    require_signature: bool = True,
    enforce_replay_check: bool = True,
) -> dict[str, Any]:
    return default_registry.verify_and_decrypt(
        envelope,
        replay_cache=replay_cache,
        replay_window_sec=replay_window_sec,
        require_signature=require_signature,
        enforce_replay_check=enforce_replay_check,
    )


def rotate_node_keys(node_id: str) -> dict[str, Any]:
    return default_registry.rotate_node(node_id)


def rotate_all_keys() -> dict[str, Any]:
    return default_registry.rotate_all()


def get_key_summary() -> dict[str, dict[str, Any]]:
    return default_registry.public_summary()
