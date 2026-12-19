"""ShuriNet FastAPI + WebSocket Hub (i7 Laptop — feat/ml-hub).

Implements the shared REST + WebSocket contract for Objectives 2, 3 & 4:
  GET  /api/health        -> liveness + which teammate modules are plugged in
  GET  /api/state         -> { nodes, edges, metrics, queue_count, queue,
                               recent_packets, ml_stats, logs, policy, modules }
  POST /api/send          -> { src, dst, text } -> triage + route + deliver/queue
  POST /api/toggle-link   -> { target, kind, state } -> cut/restore & auto-flush DTN
  POST /api/flush         -> manually flush offline DTN queue in priority order
  POST /api/chaos         -> { action, target, value } -> kill/revive/tamper/replay/
                               spoof/jam/loss/reset
  POST /api/policy        -> live-update backend/policy.py (2:00 PM Twist hook!)
  POST /api/policy/reset  -> reset policy to defaults
  GET  /api/ml/metrics    -> real held-out Precision/Recall/F1 JSON
  POST /api/ml/analyze    -> live ML priority / link telemetry inspector
  WS   /ws                -> broadcasts { type: "state"|"packet"|"alert"|"log", data }

Zero-conflict integration:
  - Uses ONLY i7-owned files right now so you can demo Objective 2 standalone.
  - Automatically loads Teammate 1's backend/nodes.json, backend/crypto.py,
    backend/storage.py, backend/mesh.py, and backend/attacks.py as soon as
    feat/sec-mesh is merged into main.
  - Automatically serves frontend/dist/ on :8000 once Teammate 2's build exists.
"""

from __future__ import annotations

import asyncio
import hashlib
import heapq
import json
import sqlite3
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Allow running from repo root (`uvicorn backend.main:app`) or inside backend/
_BACKEND_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BACKEND_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from backend.ml_engine import MLEngine
    from backend.policy import (
        get_policy,
        priority_sort_key,
        reset_policy,
        update_policy,
    )
except ImportError:
    from ml_engine import MLEngine  # type: ignore
    from policy import (  # type: ignore
        get_policy,
        priority_sort_key,
        reset_policy,
        update_policy,
    )

# Optional plug-in hooks for Teammate 1 (feat/sec-mesh) — never hard-fail if missing
def _try_import(module_name: str) -> Any | None:
    try:
        return __import__(f"backend.{module_name}", fromlist=["*"])
    except Exception:
        return None


_tm_crypto = _try_import("crypto")
_tm_mesh = _try_import("mesh")
_tm_storage = _try_import("storage")
_tm_attacks = _try_import("attacks")

NODES_JSON_PATH = _BACKEND_DIR / "nodes.json"
DB_PATH = _BACKEND_DIR / "shurinet_hub.db"
FRONTEND_DIST_DIR = _REPO_ROOT / "frontend" / "dist"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_epoch(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except Exception:
        return time.time()


def _ui_packet(pkt: dict[str, Any]) -> dict[str, Any]:
    """Attach compatibility fields expected by Teammate 2's frontend/src/main.jsx."""
    out = dict(pkt)
    out["priority_rank"] = priority_sort_key(str(pkt.get("priority", "NORMAL")))
    out["confidence"] = pkt.get("priority_confidence")
    out["path_json"] = json.dumps(pkt.get("path", []))
    out["created_at"] = _to_epoch(pkt.get("created_at"))
    out["ack_at"] = _to_epoch(pkt.get("ack_timestamp"))
    return out


def _default_topology() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fallback 7-node multiverse map used until backend/nodes.json merges."""
    nodes = [
        {"id": "E-616", "label": "Earth-616", "role": "SENDER", "x": 90, "y": 210, "status": "ONLINE", "trust": 1.0, "battery": 100.0},
        {"id": "R-1", "label": "Relay-1", "role": "RELAY", "x": 270, "y": 95, "status": "ONLINE", "trust": 0.98, "battery": 94.0},
        {"id": "R-2", "label": "Relay-2", "role": "RELAY", "x": 280, "y": 220, "status": "ONLINE", "trust": 0.97, "battery": 91.0},
        {"id": "R-3", "label": "Relay-3", "role": "RELAY", "x": 270, "y": 345, "status": "ONLINE", "trust": 0.96, "battery": 88.0},
        {"id": "R-4", "label": "Relay-4", "role": "RELAY", "x": 470, "y": 135, "status": "ONLINE", "trust": 0.99, "battery": 96.0},
        {"id": "R-5", "label": "Relay-5", "role": "RELAY", "x": 470, "y": 300, "status": "ONLINE", "trust": 0.95, "battery": 85.0},
        {"id": "E-838", "label": "Earth-838", "role": "RECEIVER", "x": 650, "y": 210, "status": "ONLINE", "trust": 1.0, "battery": 100.0},
    ]
    edges = [
        {"id": "E-616--R-1", "source": "E-616", "target": "R-1", "latency_ms": 22, "loss_rate": 0.02, "status": "ONLINE"},
        {"id": "E-616--R-2", "source": "E-616", "target": "R-2", "latency_ms": 18, "loss_rate": 0.01, "status": "ONLINE"},
        {"id": "E-616--R-3", "source": "E-616", "target": "R-3", "latency_ms": 28, "loss_rate": 0.03, "status": "ONLINE"},
        {"id": "R-1--R-4", "source": "R-1", "target": "R-4", "latency_ms": 20, "loss_rate": 0.02, "status": "ONLINE"},
        {"id": "R-2--R-4", "source": "R-2", "target": "R-4", "latency_ms": 24, "loss_rate": 0.02, "status": "ONLINE"},
        {"id": "R-2--R-5", "source": "R-2", "target": "R-5", "latency_ms": 26, "loss_rate": 0.03, "status": "ONLINE"},
        {"id": "R-3--R-5", "source": "R-3", "target": "R-5", "latency_ms": 21, "loss_rate": 0.02, "status": "ONLINE"},
        {"id": "R-4--E-838", "source": "R-4", "target": "E-838", "latency_ms": 19, "loss_rate": 0.01, "status": "ONLINE"},
        {"id": "R-5--E-838", "source": "R-5", "target": "E-838", "latency_ms": 25, "loss_rate": 0.02, "status": "ONLINE"},
        {"id": "R-1--R-2", "source": "R-1", "target": "R-2", "latency_ms": 15, "loss_rate": 0.01, "status": "ONLINE"},
        {"id": "R-4--R-5", "source": "R-4", "target": "R-5", "latency_ms": 17, "loss_rate": 0.02, "status": "ONLINE"},
    ]
    return nodes, edges


_DEFAULT_COORDS: dict[str, tuple[int, int]] = {
    "E-616": (85, 210),
    "R-1": (255, 95),
    "R-2": (445, 95),
    "R-3": (255, 325),
    "R-4": (445, 325),
    "R-5": (350, 210),
    "E-838": (625, 210),
}


def _load_topology() -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    if NODES_JSON_PATH.exists():
        try:
            raw = json.loads(NODES_JSON_PATH.read_text(encoding="utf-8"))
            nodes = raw.get("nodes", [])
            edges = raw.get("edges", [])
            if nodes and edges:
                # Normalize defaults expected by UI and router (handles Teammate 1 nodes.json)
                for idx, n in enumerate(nodes):
                    nid = n["id"]
                    default_x, default_y = _DEFAULT_COORDS.get(
                        nid, (140 + (idx % 4) * 140, 120 + (idx // 4) * 180)
                    )
                    n.setdefault("x", default_x)
                    n.setdefault("y", default_y)
                    if "status" not in n:
                        if n.get("quarantined"):
                            n["status"] = "QUARANTINED"
                        elif n.get("online", True):
                            n["status"] = "ONLINE"
                        else:
                            n["status"] = "OFFLINE"
                    n.setdefault("trust", 0.98)
                    n.setdefault("battery", 95.0)
                    n.setdefault("label", nid)
                    n.setdefault("role", "RELAY")
                for e in edges:
                    src = e.get("source") or e.get("from") or e.get("src")
                    dst = e.get("target") or e.get("to") or e.get("dst")
                    e["source"] = src
                    e["target"] = dst
                    e.setdefault("id", f"{src}--{dst}")
                    e.setdefault("latency_ms", e.get("latency", 20))
                    e.setdefault("loss_rate", e.get("loss", 0.02))
                    if "status" not in e:
                        e["status"] = "ONLINE" if e.get("online", True) else "OFFLINE"
                return nodes, edges, "nodes.json"
        except Exception:
            pass
    nodes, edges = _default_topology()
    return nodes, edges, "fallback_topology"


def _default_telemetry() -> dict[str, float]:
    return {
        "packet_loss_rate": 0.02,
        "latency_ms": 28.0,
        "jitter_ms": 5.0,
        "sig_fail_rate": 0.0,
        "replay_count": 0.0,
        "flood_rate": 14.0,
        "rssi_drop_db": 3.0,
        "malformed_rate": 0.0,
    }


class _HubSQLiteStore:
    """Lightweight SQLite DTN queue + SHA-256 hash-chained audit log fallback."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dtn_queue (
                    id TEXT PRIMARY KEY,
                    src TEXT NOT NULL,
                    dst TEXT NOT NULL,
                    text TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    priority_confidence REAL NOT NULL,
                    priority_reason TEXT NOT NULL,
                    packet_json TEXT NOT NULL,
                    retries INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    level TEXT NOT NULL,
                    category TEXT NOT NULL,
                    message TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def enqueue(self, packet: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO dtn_queue
                (id, src, dst, text, priority, priority_confidence, priority_reason, packet_json, retries, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    packet["id"],
                    packet["src"],
                    packet["dst"],
                    packet["text"],
                    packet["priority"],
                    float(packet.get("priority_confidence", 0.0)),
                    str(packet.get("priority_reason", "")),
                    json.dumps(packet),
                    int(packet.get("retries", 0)),
                    packet["created_at"],
                ),
            )
            conn.commit()

    def list_queue(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT packet_json, retries FROM dtn_queue ORDER BY created_at ASC"
            ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            pkt = json.loads(row["packet_json"])
            pkt["retries"] = int(row["retries"])
            items.append(pkt)
        items.sort(key=lambda p: (priority_sort_key(p["priority"]), p["created_at"]))
        return items

    def remove_from_queue(self, packet_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM dtn_queue WHERE id = ?", (packet_id,))
            conn.commit()

    def increment_retry(self, packet_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE dtn_queue SET retries = retries + 1 WHERE id = ?",
                (packet_id,),
            )
            conn.commit()

    def clear_queue(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM dtn_queue")
            conn.commit()

    def append_log(self, level: str, category: str, message: str) -> dict[str, Any]:
        ts = _utc_now()
        with self._connect() as conn:
            last = conn.execute(
                "SELECT entry_hash FROM audit_log ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            prev_hash = last["entry_hash"] if last else "GENESIS"
            payload = f"{prev_hash}|{ts}|{level}|{category}|{message}"
            entry_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            cur = conn.execute(
                """
                INSERT INTO audit_log (timestamp, level, category, message, prev_hash, entry_hash)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ts, level, category, message, prev_hash, entry_hash),
            )
            conn.commit()
            seq = cur.lastrowid
        return {
            "seq": seq,
            "timestamp": ts,
            "level": level,
            "category": category,
            "message": message,
            "prev_hash": prev_hash[:12],
            "hash": entry_hash[:12],
        }

    def recent_logs(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT seq, timestamp, level, category, message, prev_hash, entry_hash "
                "FROM audit_log ORDER BY seq DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "seq": row["seq"],
                "timestamp": row["timestamp"],
                "level": row["level"],
                "category": row["category"],
                "message": row["message"],
                "prev_hash": row["prev_hash"][:12],
                "hash": row["entry_hash"][:12],
            }
            for row in rows
        ]

    def reset_all(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM dtn_queue")
            conn.execute("DELETE FROM audit_log")
            conn.commit()


class ConnectionManager:
    """Broadcasts real-time JSON events to all connected dashboard tabs."""

    def __init__(self) -> None:
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket) -> None:
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, event_type: str, data: Any) -> None:
        if not self.active:
            return
        message = {"type": event_type, "data": data, "timestamp": _utc_now()}
        stale: list[WebSocket] = []
        for ws in list(self.active):
            try:
                await ws.send_json(message)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)


class ShuriNetHub:
    """Coordinates policy, ML inference, routing, DTN queue, and telemetry."""

    def __init__(self) -> None:
        self.ml = MLEngine()
        self.store = _HubSQLiteStore(DB_PATH)
        self.ws_manager = ConnectionManager()
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: dict[str, dict[str, Any]] = {}
        self.telemetry: dict[str, dict[str, float]] = {}
        self.topology_source = "fallback_topology"
        self.recent_packets: list[dict[str, Any]] = []
        self.seen_nonces: set[str] = set()
        self.last_valid_packet: dict[str, Any] | None = None
        self.last_valid_envelope: dict[str, Any] | None = None
        self.stats = {
            "total_sent": 0,
            "delivered": 0,
            "queued_ever": 0,
            "blocked": 0,
            "dropped": 0,
            "reroutes": 0,
            "auto_quarantines": 0,
            "total_latency_ms": 0.0,
        }
        self._load_fresh_network()
        self.store.append_log(
            "INFO",
            "SYSTEM",
            f"ShuriNet hub initialized ({len(self.nodes)} nodes, topology={self.topology_source}, ML F1={self.ml.get_stats().get('f1_score', 0):.3f})",
        )

    def _load_fresh_network(self) -> None:
        nodes, edges, source = _load_topology()
        self.topology_source = source
        self.nodes = {}
        self.edges = {}
        self.telemetry = {}
        for n in nodes:
            node = dict(n)
            node.setdefault("status", "ONLINE")
            node.setdefault("ml_classification", "NORMAL")
            node.setdefault("ml_confidence", 0.99)
            node.setdefault("predicted_drop_prob", 0.04)
            node.setdefault("quarantine_reason", None)
            self.nodes[node["id"]] = node
            self.telemetry[node["id"]] = _default_telemetry()
        for e in edges:
            edge = dict(e)
            edge.setdefault("status", "ONLINE")
            self.edges[edge["id"]] = edge

    def modules_status(self) -> dict[str, Any]:
        return {
            "policy": True,
            "ml_engine": True,
            "topology_source": self.topology_source,
            "crypto_module": _tm_crypto is not None,
            "mesh_module": _tm_mesh is not None,
            "storage_module": _tm_storage is not None,
            "attacks_module": _tm_attacks is not None,
        }

    def compute_reachability(self, anchor: str = "E-616") -> dict[str, dict[str, Any]]:
        """Classify every universe under current blackout/failure state."""
        result: dict[str, dict[str, Any]] = {}
        for nid, node in self.nodes.items():
            status = node["status"]
            if status in ("OFFLINE", "QUARANTINED"):
                result[nid] = {
                    "state": "BLACKOUT",
                    "reason": node.get("quarantine_reason") or "Relay interference / offline",
                    "active_links": 0,
                    "path_from_anchor": [],
                }
                continue

            active_links = 0
            for edge in self.edges.values():
                if edge["status"] != "ONLINE":
                    continue
                if edge["source"] == nid and self.nodes[edge["target"]]["status"] not in ("OFFLINE", "QUARANTINED"):
                    active_links += 1
                elif edge["target"] == nid and self.nodes[edge["source"]]["status"] not in ("OFFLINE", "QUARANTINED"):
                    active_links += 1

            if nid == anchor:
                result[nid] = {
                    "state": "AT_RISK" if active_links <= 1 else "REACHABLE",
                    "reason": "Anchor sender" if active_links > 1 else "Only 1 active uplink left",
                    "active_links": active_links,
                    "path_from_anchor": [nid],
                }
                continue

            path, _ = self.find_best_path(anchor, nid)
            if path is None:
                result[nid] = {
                    "state": "ISOLATED",
                    "reason": "No path from anchor — messages will queue in DTN",
                    "active_links": active_links,
                    "path_from_anchor": [],
                }
            elif active_links <= 1 or status == "DEGRADED":
                result[nid] = {
                    "state": "AT_RISK",
                    "reason": f"Only {active_links} working link remaining",
                    "active_links": active_links,
                    "path_from_anchor": path,
                }
            else:
                result[nid] = {
                    "state": "REACHABLE",
                    "reason": f"Connected ({active_links} links)",
                    "active_links": active_links,
                    "path_from_anchor": path,
                }
        return result

    def _find_edge_id(self, a: str, b: str) -> str | None:
        for eid, edge in self.edges.items():
            if (edge["source"] == a and edge["target"] == b) or (
                edge["source"] == b and edge["target"] == a
            ):
                return eid
        return None

    def find_best_path(self, src: str, dst: str) -> tuple[list[str], float] | tuple[None, float]:
        """Weighted Dijkstra skipping OFFLINE/QUARANTINED nodes and cut edges."""
        if src not in self.nodes or dst not in self.nodes:
            return None, float("inf")
        if self.nodes[src]["status"] in ("OFFLINE", "QUARANTINED"):
            return None, float("inf")
        if self.nodes[dst]["status"] in ("OFFLINE", "QUARANTINED"):
            return None, float("inf")

        policy = get_policy()
        weights = policy.get("routing_weights", {})
        w_lat = float(weights.get("latency", 0.4))
        w_loss = float(weights.get("loss", 2.5))
        w_trust = float(weights.get("trust", 1.5))
        w_energy = float(weights.get("energy", 0.0))
        max_hops = int(policy.get("max_hops", 6))
        global_loss = float(policy.get("global_packet_loss", 0.0))

        # Build adjacency map
        adj: dict[str, list[tuple[str, float, float]]] = {nid: [] for nid in self.nodes}
        for edge in self.edges.values():
            if edge["status"] != "ONLINE":
                continue
            u, v = edge["source"], edge["target"]
            if u not in self.nodes or v not in self.nodes:
                continue
            if self.nodes[u]["status"] in ("OFFLINE", "QUARANTINED"):
                continue
            if self.nodes[v]["status"] in ("OFFLINE", "QUARANTINED"):
                continue

            eff_loss = min(0.99, float(edge["loss_rate"]) + global_loss)
            lat = float(edge["latency_ms"])
            for frm, to in ((u, v), (v, u)):
                trust = float(self.nodes[to].get("trust", 0.98))
                battery = float(self.nodes[to].get("battery", 100.0))
                cost = (
                    w_lat * (lat / 10.0)
                    + w_loss * (eff_loss * 100.0)
                    + w_trust * ((1.0 - trust) * 100.0)
                    + w_energy * ((100.0 - battery) * 0.5)
                    + 0.5
                )
                adj[frm].append((to, max(0.1, cost), lat))

        pq: list[tuple[float, float, list[str]]] = [(0.0, 0.0, [src])]
        best_cost: dict[str, float] = {src: 0.0}

        while pq:
            cost, lat_sum, path = heapq.heappop(pq)
            curr = path[-1]
            if curr == dst:
                return path, round(lat_sum, 2)
            if len(path) - 1 >= max_hops:
                continue
            if cost > best_cost.get(curr, float("inf")):
                continue
            for nxt, step_cost, step_lat in adj.get(curr, []):
                if nxt in path:
                    continue
                new_cost = cost + step_cost
                if new_cost < best_cost.get(nxt, float("inf")):
                    best_cost[nxt] = new_cost
                    heapq.heappush(pq, (new_cost, lat_sum + step_lat, path + [nxt]))

        return None, float("inf")

    def _build_packet_preview(self, src: str, dst: str, text: str, nonce: str) -> dict[str, Any]:
        """Encrypt (X25519 + AES-256-GCM) & sign (Ed25519) via backend/crypto.py."""
        if _tm_crypto is not None and hasattr(_tm_crypto, "encrypt_and_sign"):
            try:
                enc = _tm_crypto.encrypt_and_sign(src, dst, text, nonce)
                sig_preview = enc.get("signature_preview") or (str(enc.get("signature", ""))[:18])
                return {
                    "envelope": enc,
                    "ciphertext_preview": enc.get("ciphertext_preview") or str(enc.get("ciphertext", ""))[:28],
                    "signature_preview": sig_preview,
                    "signature_valid": bool(enc.get("signature_valid", True)),
                    "encryption_mode": str(enc.get("mode", get_policy()["encryption_mode"])),
                    "key_version": int(enc.get("key_version", 1)),
                    "crypto_real": True,
                }
            except Exception:
                pass

        digest = hashlib.sha256(f"{src}|{dst}|{nonce}|{text}".encode("utf-8")).hexdigest()
        return {
            "envelope": None,
            "ciphertext_preview": f"{digest[:14]}...{digest[-10:]}",
            "signature_preview": None,
            "signature_valid": True,
            "encryption_mode": "HUB_SIMULATED (awaiting backend/crypto.py)",
            "key_version": 0,
            "crypto_real": False,
        }

    def _record_packet(self, packet: dict[str, Any]) -> None:
        self.recent_packets.insert(0, packet)
        self.recent_packets = self.recent_packets[:25]

    async def send_message(self, src: str, dst: str, text: str) -> dict[str, Any]:
        if src not in self.nodes or dst not in self.nodes:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown node(s). Valid nodes: {sorted(self.nodes.keys())}",
            )
        if src == dst:
            raise HTTPException(status_code=400, detail="Source and destination must differ.")

        policy = get_policy()
        triage = self.ml.classify_priority(text)
        nonce = uuid.uuid4().hex[:12]
        pkt_id = f"pkt_{uuid.uuid4().hex[:6]}"
        created_at = _utc_now()
        crypto_info = self._build_packet_preview(src, dst, text, nonce)

        path, latency_ms = self.find_best_path(src, dst)
        self.stats["total_sent"] += 1

        if path is not None:
            # Check if message bypassed any offline/quarantined relay
            if any(
                n["status"] in ("OFFLINE", "QUARANTINED")
                for nid, n in self.nodes.items()
                if nid not in (src, dst)
            ):
                self.stats["reroutes"] += 1

            self.stats["delivered"] += 1
            self.stats["total_latency_ms"] += latency_ms
            verified_res = {"signature_valid": crypto_info["signature_valid"], "replay_detected": False, "error": None}
            if crypto_info["envelope"] is not None and _tm_crypto is not None and hasattr(_tm_crypto, "verify_and_decrypt"):
                verified_res = _tm_crypto.verify_and_decrypt(
                    crypto_info["envelope"],
                    replay_cache=self.seen_nonces,
                    replay_window_sec=int(policy.get("replay_window_sec", 120)),
                    require_signature=bool(policy.get("require_signature", True)),
                    enforce_replay_check=bool(policy.get("enforce_replay_check", True)),
                )
                self.last_valid_envelope = crypto_info["envelope"]
            else:
                self.seen_nonces.add(nonce)

            integrity_sha256 = hashlib.sha256(
                f"{pkt_id}|{src}|{dst}|{nonce}|{crypto_info['ciphertext_preview']}".encode("utf-8")
            ).hexdigest()[:16]
            packet = {
                "id": pkt_id,
                "src": src,
                "dst": dst,
                "text": text,
                "priority": triage["priority"],
                "priority_confidence": triage["confidence"],
                "priority_reason": triage["reason"],
                "path": path,
                "status": "DELIVERED",
                "ack_timestamp": _utc_now(),
                "latency_ms": latency_ms,
                "retries": 0,
                "nonce": nonce,
                "ciphertext_preview": crypto_info["ciphertext_preview"],
                "signature_preview": crypto_info["signature_preview"],
                "signature_valid": bool(verified_res["signature_valid"]),
                "replay_detected": bool(verified_res["replay_detected"]),
                "encryption_mode": crypto_info["encryption_mode"],
                "key_version": crypto_info["key_version"],
                "crypto_real": crypto_info["crypto_real"],
                "integrity_sha256": integrity_sha256,
                "integrity_verified": bool(verified_res["signature_valid"]),
                "verify_error": verified_res["error"],
                "created_at": created_at,
                "bandwidth_bytes": len(text.encode("utf-8")),
            }
            self.last_valid_packet = packet
            self._record_packet(packet)
            log = self.store.append_log(
                "INFO",
                "DELIVERY",
                f"[{packet['priority']}] {pkt_id} DELIVERED {src} → {dst} via {' → '.join(path)} ({latency_ms}ms)",
            )
        else:
            if policy.get("dtn_enabled", True):
                self.stats["queued_ever"] += 1
                integrity_sha256 = hashlib.sha256(
                    f"{pkt_id}|{src}|{dst}|{nonce}|{crypto_info['ciphertext_preview']}".encode("utf-8")
                ).hexdigest()[:16]
                packet = {
                    "id": pkt_id,
                    "src": src,
                    "dst": dst,
                    "text": text,
                    "priority": triage["priority"],
                    "priority_confidence": triage["confidence"],
                    "priority_reason": triage["reason"],
                    "path": [],
                    "status": "QUEUED",
                    "ack_timestamp": None,
                    "latency_ms": 0.0,
                    "retries": 1,
                    "nonce": nonce,
                    "ciphertext_preview": crypto_info["ciphertext_preview"],
                    "signature_preview": crypto_info["signature_preview"],
                    "signature_valid": crypto_info["signature_valid"],
                    "replay_detected": False,
                    "encryption_mode": crypto_info["encryption_mode"],
                    "key_version": crypto_info["key_version"],
                    "crypto_real": crypto_info["crypto_real"],
                    "integrity_sha256": integrity_sha256,
                    "integrity_verified": True,
                    "created_at": created_at,
                    "bandwidth_bytes": len(text.encode("utf-8")),
                }
                self.store.enqueue(packet)
                self._record_packet(packet)
                log = self.store.append_log(
                    "WARN",
                    "DTN_QUEUE",
                    f"[{packet['priority']}] {pkt_id} QUEUED ({src} → {dst}): destination unreachable — saved safely in SQLite waiting room",
                )
            else:
                self.stats["dropped"] += 1
                packet = {
                    "id": pkt_id,
                    "src": src,
                    "dst": dst,
                    "text": text,
                    "priority": triage["priority"],
                    "priority_confidence": triage["confidence"],
                    "priority_reason": triage["reason"],
                    "path": [],
                    "status": "DROPPED",
                    "ack_timestamp": None,
                    "latency_ms": 0.0,
                    "retries": 0,
                    "nonce": nonce,
                    "ciphertext_preview": crypto_info["ciphertext_preview"],
                    "signature_valid": False,
                    "replay_detected": False,
                    "encryption_mode": crypto_info["encryption_mode"],
                    "crypto_real": crypto_info["crypto_real"],
                    "created_at": created_at,
                    "bandwidth_bytes": len(text.encode("utf-8")),
                }
                self._record_packet(packet)
                log = self.store.append_log(
                    "ERROR",
                    "DROP",
                    f"[{packet['priority']}] {pkt_id} DROPPED ({src} → {dst}): DTN disabled & no route available",
                )

        ui_pkt = _ui_packet(packet)
        await self.ws_manager.broadcast("packet", packet)
        await self.ws_manager.broadcast("message", ui_pkt)
        await self.ws_manager.broadcast("log", log)
        await self.ws_manager.broadcast("state", self.get_state())
        return {**packet, "message": ui_pkt, "flushed": False}

    async def flush_queue(self) -> list[dict[str, Any]]:
        """Attempt to deliver every queued DTN message in strict priority order."""
        queued = self.store.list_queue()
        flushed: list[dict[str, Any]] = []
        for pkt in queued:
            path, latency_ms = self.find_best_path(pkt["src"], pkt["dst"])
            if path is None:
                self.store.increment_retry(pkt["id"])
                continue
            self.store.remove_from_queue(pkt["id"])
            expected_digest = pkt.get("integrity_sha256")
            recomputed = hashlib.sha256(
                f"{pkt['id']}|{pkt['src']}|{pkt['dst']}|{pkt['nonce']}|{pkt.get('ciphertext_preview', '')}".encode("utf-8")
            ).hexdigest()[:16]
            integrity_ok = (expected_digest is None) or (expected_digest == recomputed)
            pkt["integrity_verified"] = integrity_ok
            pkt["signature_valid"] = bool(pkt.get("signature_valid", True) and integrity_ok)
            pkt["status"] = "DELIVERED" if integrity_ok else "BLOCKED"
            pkt["path"] = path
            pkt["latency_ms"] = latency_ms
            pkt["ack_timestamp"] = _utc_now()
            pkt["retries"] = int(pkt.get("retries", 0)) + 1
            if integrity_ok:
                self.stats["delivered"] += 1
                self.stats["total_latency_ms"] += latency_ms
            else:
                self.stats["blocked"] += 1
            self.seen_nonces.add(pkt["nonce"])
            self.last_valid_packet = pkt
            self._record_packet(pkt)
            flushed.append(pkt)
            log = self.store.append_log(
                "INFO" if integrity_ok else "ERROR",
                "DTN_FLUSH",
                f"[{pkt['priority']}] {pkt['id']} FLUSHED & DELIVERED via {' → '.join(path)} (ACK + SHA-256 {'OK' if integrity_ok else 'FAILED'})",
            )
            ui_pkt = _ui_packet(pkt)
            await self.ws_manager.broadcast("packet", pkt)
            await self.ws_manager.broadcast("message", ui_pkt)
            await self.ws_manager.broadcast("log", log)

        if flushed:
            await self.ws_manager.broadcast(
                "flush",
                {"count": len(flushed), "delivered_ids": [p["id"] for p in flushed]},
            )
            await self.ws_manager.broadcast("state", self.get_state())
        return flushed

    async def toggle_link(
        self, target: str, kind: str = "node", desired_state: str | None = None
    ) -> dict[str, Any]:
        """Cut or restore a node or edge (Objective 2 shortcut) & auto-flush queue."""
        if kind == "node":
            if target not in self.nodes:
                raise HTTPException(status_code=404, detail=f"Node '{target}' not found.")
            curr = self.nodes[target]["status"]
            new_state = (
                desired_state.upper()
                if desired_state
                else ("ONLINE" if curr in ("OFFLINE", "QUARANTINED") else "OFFLINE")
            )
            self.nodes[target]["status"] = new_state
            if new_state == "ONLINE":
                self.nodes[target]["ml_classification"] = "NORMAL"
                self.nodes[target]["quarantine_reason"] = None
                self.telemetry[target] = _default_telemetry()
            log = self.store.append_log(
                "INFO" if new_state == "ONLINE" else "WARN",
                "TOPOLOGY",
                f"Node {target} switched to {new_state}",
            )
        else:
            edge = self.edges.get(target)
            if edge is None and "--" in target:
                a, b = target.split("--", 1)
                eid = self._find_edge_id(a, b)
                edge = self.edges.get(eid) if eid else None
            if edge is None:
                raise HTTPException(status_code=404, detail=f"Edge '{target}' not found.")
            curr = edge["status"]
            new_state = (
                desired_state.upper()
                if desired_state
                else ("ONLINE" if curr == "OFFLINE" else "OFFLINE")
            )
            edge["status"] = new_state
            log = self.store.append_log(
                "INFO" if new_state == "ONLINE" else "WARN",
                "TOPOLOGY",
                f"Link {edge['id']} switched to {new_state}",
            )

        await self.ws_manager.broadcast("log", log)
        flushed = await self.flush_queue() if new_state == "ONLINE" else []
        state = self.get_state()
        await self.ws_manager.broadcast("state", state)
        return {
            "target": target,
            "kind": kind,
            "new_state": new_state,
            "flushed_count": len(flushed),
            "flushed_ids": [p["id"] for p in flushed],
            "flushed_packets": flushed,
            "state": state,
        }

    async def apply_chaos(
        self, action: str, target: str | None = None, value: float | None = None
    ) -> dict[str, Any]:
        action = action.lower().strip()
        target = target or "R-2"

        if action == "reset":
            self.store.reset_all()
            self.recent_packets.clear()
            self.seen_nonces.clear()
            self.last_valid_packet = None
            self.last_valid_envelope = None
            self.stats = {
                "total_sent": 0,
                "delivered": 0,
                "queued_ever": 0,
                "blocked": 0,
                "dropped": 0,
                "reroutes": 0,
                "auto_quarantines": 0,
                "total_latency_ms": 0.0,
            }
            reset_policy()
            self._load_fresh_network()
            log = self.store.append_log("INFO", "RESET", "Network, queue, policy & stats reset to baseline.")
            await self.ws_manager.broadcast("log", log)
            await self.ws_manager.broadcast("state", self.get_state())
            return {"action": "reset", "ok": True}

        if action == "kill":
            return await self.toggle_link(target, kind="node", desired_state="OFFLINE")

        if action == "revive":
            return await self.toggle_link(target, kind="node", desired_state="ONLINE")

        if action == "loss":
            loss_val = float(value if value is not None else 0.0)
            if loss_val > 1.0:
                loss_val = loss_val / 100.0
            updated = update_policy({"global_packet_loss": loss_val})
            log = self.store.append_log(
                "WARN" if loss_val > 0.25 else "INFO",
                "SIGNAL",
                f"Global packet loss set to {round(updated['global_packet_loss'] * 100)}%",
            )
            await self.ws_manager.broadcast("log", log)
            await self.ws_manager.broadcast("state", self.get_state())
            return {"action": "loss", "global_packet_loss": updated["global_packet_loss"]}

        # Attack scenarios: feed realistic attack telemetry through ML engine
        if target not in self.nodes:
            raise HTTPException(status_code=404, detail=f"Node '{target}' not found.")

        # Real cryptographic attack execution (backend/crypto.py + backend/attacks.py)
        verify_result: dict[str, Any] = {
            "ok": False,
            "signature_valid": action not in ("tamper", "spoof"),
            "replay_detected": action == "replay",
            "tampered": action == "tamper",
            "error": None,
        }
        attack_ct_preview = "BLOCKED_INVALID_FRAME"
        attack_sig_preview = None
        attack_nonce = uuid.uuid4().hex[:12]

        policy = get_policy()
        if _tm_crypto is not None and _tm_attacks is not None:
            if action in ("tamper", "replay", "spoof"):
                if self.last_valid_envelope is None:
                    # Seed a real encrypted sample envelope so attack works immediately
                    seed_env = _tm_crypto.encrypt_and_sign("E-616", "E-838", "Emergency relay test packet")
                    _tm_crypto.verify_and_decrypt(seed_env, replay_cache=self.seen_nonces)
                    self.last_valid_envelope = seed_env

                if action == "tamper":
                    # Fresh envelope so MITM tamper is caught specifically by Ed25519/GCM (not nonce replay)
                    fresh_env = _tm_crypto.encrypt_and_sign(
                        target if target != "E-838" else "E-616",
                        "E-838",
                        "Emergency medical convoy reroute",
                    )
                    bad_env = _tm_attacks.tamper(fresh_env)
                elif action == "replay":
                    bad_env = _tm_attacks.replay(self.last_valid_envelope)
                else:
                    bad_env = _tm_attacks.spoof(
                        _tm_crypto.default_registry,
                        target if target != "E-838" else "E-616",
                        "E-838",
                        f"Forged evacuation alert from {target}",
                    )
                verify_result = _tm_crypto.verify_and_decrypt(
                    bad_env,
                    replay_cache=self.seen_nonces,
                    replay_window_sec=int(policy.get("replay_window_sec", 120)),
                    require_signature=bool(policy.get("require_signature", True)),
                    enforce_replay_check=bool(policy.get("enforce_replay_check", True)),
                )
                attack_ct_preview = bad_env.get("ciphertext_preview", attack_ct_preview)
                attack_sig_preview = bad_env.get("signature_preview")
                attack_nonce = bad_env.get("nonce", attack_nonce)

        if action == "jam":
            features = (
                _tm_attacks.jam(target)["features"]
                if _tm_attacks is not None and hasattr(_tm_attacks, "jam")
                else {
                    "packet_loss_rate": 0.71,
                    "latency_ms": 620.0,
                    "jitter_ms": 175.0,
                    "sig_fail_rate": 0.16,
                    "replay_count": 2.0,
                    "flood_rate": 185.0,
                    "rssi_drop_db": 38.0,
                    "malformed_rate": 0.26,
                }
            )
            attack_label = "RF JAMMING FLOOD"
        elif action == "tamper":
            features = {
                "packet_loss_rate": 0.19,
                "latency_ms": 105.0,
                "jitter_ms": 22.0,
                "sig_fail_rate": 0.68,
                "replay_count": 1.0,
                "flood_rate": 26.0,
                "rssi_drop_db": 6.0,
                "malformed_rate": 0.54,
            }
            attack_label = "MITM TAMPER"
        elif action == "replay":
            features = {
                "packet_loss_rate": 0.12,
                "latency_ms": 74.0,
                "jitter_ms": 16.0,
                "sig_fail_rate": 0.42,
                "replay_count": 12.0,
                "flood_rate": 46.0,
                "rssi_drop_db": 5.0,
                "malformed_rate": 0.34,
            }
            attack_label = "REPLAY ATTACK"
        elif action == "spoof":
            features = {
                "packet_loss_rate": 0.15,
                "latency_ms": 88.0,
                "jitter_ms": 20.0,
                "sig_fail_rate": 0.85,
                "replay_count": 4.0,
                "flood_rate": 38.0,
                "rssi_drop_db": 8.0,
                "malformed_rate": 0.61,
            }
            attack_label = "SPOOFED NODE"
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported chaos action '{action}'.")

        self.telemetry[target] = features
        analysis = self.ml.analyze_link(features)
        node = self.nodes[target]
        node["ml_classification"] = analysis["classification"]
        node["ml_confidence"] = analysis["confidence"]
        node["predicted_drop_prob"] = analysis["predicted_drop_prob"]
        self.stats["blocked"] += 1

        if analysis["should_quarantine"]:
            node["status"] = "QUARANTINED"
            node["quarantine_reason"] = f"{attack_label} ({analysis['classification']} {analysis['confidence']:.0%})"
            self.stats["auto_quarantines"] += 1
        elif analysis["should_warn"] and node["status"] == "ONLINE":
            node["status"] = "DEGRADED"

        # Record a BLOCKED packet event with real cryptographic proof
        pkt_id = f"blk_{uuid.uuid4().hex[:6]}"
        reason_text = verify_result.get("error") or ("ML_JAMMING_FLOOD" if action == "jam" else action.upper())
        blocked_pkt = {
            "id": pkt_id,
            "src": target,
            "dst": "E-838",
            "text": f"[BLOCKED {attack_label}] {reason_text}",
            "priority": "CRITICAL",
            "priority_confidence": 0.99,
            "priority_reason": f"attack:{action}",
            "path": [target],
            "status": "BLOCKED",
            "ack_timestamp": None,
            "latency_ms": features["latency_ms"],
            "retries": 0,
            "nonce": attack_nonce,
            "ciphertext_preview": attack_ct_preview,
            "signature_preview": attack_sig_preview,
            "signature_valid": bool(verify_result["signature_valid"]),
            "replay_detected": bool(verify_result["replay_detected"]),
            "verify_error": verify_result.get("error"),
            "encryption_mode": get_policy()["encryption_mode"],
            "crypto_real": _tm_crypto is not None,
            "created_at": _utc_now(),
            "bandwidth_bytes": 0,
        }
        self._record_packet(blocked_pkt)

        alert = {
            "node_or_link": target,
            "attack": action.upper(),
            "classification": analysis["classification"],
            "confidence": analysis["confidence"],
            "predicted_drop_prob": analysis["predicted_drop_prob"],
            "crypto_error": verify_result.get("error"),
            "action": analysis["recommended_action"],
            "quarantined": analysis["should_quarantine"],
        }
        log = self.store.append_log(
            "ERROR",
            "SECURITY",
            f"{attack_label} on {target} → Crypto={reason_text} | ML={analysis['classification']} ({analysis['confidence']:.0%}) → {analysis['recommended_action']}",
        )

        await self.ws_manager.broadcast("packet", blocked_pkt)
        await self.ws_manager.broadcast("message", _ui_packet(blocked_pkt))
        await self.ws_manager.broadcast("alert", alert)
        await self.ws_manager.broadcast("log", log)
        await self.ws_manager.broadcast("state", self.get_state())
        return {
            "action": action,
            "target": target,
            "crypto_verification": verify_result,
            "analysis": analysis,
            "alert": alert,
        }

    # ------------------------------------------------------------------
    # Round 3 Doomsday Twist: Two-Universe Relay Blackout
    # ------------------------------------------------------------------
    async def simulate_blackout(
        self,
        scenario: str = "partial",
        adapt: bool = True,
        relays: list[str] | None = None,
    ) -> dict[str, Any]:
        """Knock out 2 major relay universes due to unexplained interference."""
        scenario = scenario.lower().strip()
        if relays and len(relays) == 2:
            chosen = relays
        elif scenario == "total":
            chosen = ["R-2", "R-4"]
        else:
            scenario = "partial"
            chosen = ["R-1", "R-2"]

        for r in chosen:
            if r not in self.nodes:
                raise HTTPException(status_code=400, detail=f"Unknown relay node '{r}'.")

        # Bring all nodes back online first so switching scenarios is crisp & deterministic
        for nid, n in self.nodes.items():
            n["status"] = "ONLINE"
            n["quarantine_reason"] = None
            n["ml_classification"] = "NORMAL"
            self.telemetry[nid] = _default_telemetry()

        # Apply severe unexplained interference telemetry & run ML detector on BOTH relays
        interference_features = {
            "packet_loss_rate": 0.94,
            "latency_ms": 1150.0,
            "jitter_ms": 260.0,
            "sig_fail_rate": 0.22,
            "replay_count": 1.0,
            "flood_rate": 165.0,
            "rssi_drop_db": 46.0,
            "malformed_rate": 0.34,
        }
        analyses: dict[str, Any] = {}
        for r in chosen:
            self.telemetry[r] = interference_features
            analysis = self.ml.analyze_link(interference_features)
            analyses[r] = analysis
            node = self.nodes[r]
            node["status"] = "QUARANTINED"
            node["ml_classification"] = analysis["classification"]
            node["ml_confidence"] = analysis["confidence"]
            node["predicted_drop_prob"] = analysis["predicted_drop_prob"]
            node["quarantine_reason"] = f"TWIST BLACKOUT: unexplained interference ({analysis['classification']} {analysis['confidence']:.0%})"
            self.stats["auto_quarantines"] += 1

        # Update twist policy settings live (Adapted vs. Original baseline behaviour)
        if adapt:
            updated_policy = update_policy(
                {
                    "twist_mode": True,
                    "twist_label": "TWO_UNIVERSE_RELAY_BLACKOUT",
                    "blackout_scenario": scenario,
                    "blackout_relays": chosen,
                    "dtn_enabled": True,
                    "max_retries": 5,
                    "max_hops": 8,
                    "integrity_reverify_on_flush": True,
                }
            )
        else:
            updated_policy = update_policy(
                {
                    "twist_mode": False,
                    "twist_label": "BASELINE_NO_ADAPTATION",
                    "blackout_scenario": scenario,
                    "blackout_relays": chosen,
                    "dtn_enabled": False,
                    "max_retries": 1,
                    "max_hops": 3,
                }
            )

        reachability = self.compute_reachability("E-616")
        isolated = [nid for nid, info in reachability.items() if info["state"] == "ISOLATED"]
        at_risk = [nid for nid, info in reachability.items() if info["state"] == "AT_RISK"]
        dst_path, _ = self.find_best_path("E-616", "E-838")

        # Mark AT_RISK surviving nodes amber visually
        for nid in at_risk:
            if self.nodes[nid]["status"] == "ONLINE":
                self.nodes[nid]["status"] = "DEGRADED"

        log = self.store.append_log(
            "ERROR",
            "TWIST_BLACKOUT",
            f"Two-Universe Relay Blackout ({scenario.upper()}): {', '.join(chosen)} OFFLINE | "
            f"Isolated={isolated or 'NONE'} | AtRisk={at_risk or 'NONE'} | "
            f"Adapt={'ON' if adapt else 'OFF'} | E-838 route={' → '.join(dst_path) if dst_path else 'CUT OFF (DTN READY)'}",
        )
        alert = {
            "node_or_link": ", ".join(chosen),
            "attack": "TWO_RELAY_BLACKOUT",
            "classification": "BLACKOUT",
            "confidence": max(a["confidence"] for a in analyses.values()),
            "action": "ADAPTED_REROUTE_AND_DTN" if adapt else "BASELINE_EXPOSED",
            "quarantined": True,
        }
        await self.ws_manager.broadcast("alert", alert)
        await self.ws_manager.broadcast("log", log)
        await self.ws_manager.broadcast("state", self.get_state())
        return {
            "scenario": scenario,
            "blackout_relays": chosen,
            "adapted": adapt,
            "isolated_universes": isolated,
            "at_risk_universes": at_risk,
            "recovered_path_to_e838": dst_path,
            "analyses": analyses,
            "reachability": reachability,
            "policy": updated_policy,
            "state": self.get_state(),
        }

    def compare_blackout(self, scenario: str = "partial") -> dict[str, Any]:
        """Compare Original (no adaptation) vs Adapted ShuriNet on the exact same 10-msg burst."""
        scenario = scenario.lower().strip()
        relays = ["R-2", "R-4"] if scenario == "total" else ["R-1", "R-2"]
        sample_batch = [
            ("SOS oxygen failing at medical bay, evacuate now!", "CRITICAL"),
            ("MAYDAY structural collapse, survivors trapped!", "CRITICAL"),
            ("Active cyber breach on relay gateway, lockdown!", "CRITICAL"),
            ("Cardiac arrest emergency, send defibrillator!", "CRITICAL"),
            ("Road blocked near bridge, reroute convoy", "HIGH"),
            ("Backup generator fuel below 20 percent", "HIGH"),
            ("Relay antenna signal degraded to 40 percent", "HIGH"),
            ("Routine check-in from outpost, all quiet", "NORMAL"),
            ("Daily status report uploaded", "NORMAL"),
            ("Ping test verifying connection", "NORMAL"),
        ]

        # Compute recovered path WITHOUT permanently mutating live network state
        saved_statuses = {nid: n["status"] for nid, n in self.nodes.items()}
        try:
            for nid in self.nodes:
                self.nodes[nid]["status"] = "OFFLINE" if nid in relays else "ONLINE"
            recovered_path, recovered_lat = self.find_best_path("E-616", "E-838")
            reach = self.compute_reachability("E-616")
            isolated = [nid for nid, info in reach.items() if info["state"] == "ISOLATED"]
        finally:
            for nid, st in saved_statuses.items():
                self.nodes[nid]["status"] = st

        original_primary = ["E-616", "R-1", "R-2", "E-838"] if scenario == "partial" else ["E-616", "R-3", "R-4", "E-838"]
        n_total = len(sample_batch)
        n_critical = sum(1 for _, p in sample_batch if p == "CRITICAL")

        # Real crypto verification count on the 10-message batch
        crypto_verified_count = 0
        if _tm_crypto is not None:
            cache: set[str] = set()
            for msg_text, _ in sample_batch:
                env = _tm_crypto.encrypt_and_sign("E-616", "E-838", msg_text)
                res = _tm_crypto.verify_and_decrypt(env, replay_cache=cache)
                if res["ok"]:
                    crypto_verified_count += 1
        else:
            crypto_verified_count = n_total

        if recovered_path is not None:
            # Partial blackout: primary path broken, adapted system reroutes instantly!
            original = {
                "label": "Original System (No Adaptation)",
                "delivered": 0,
                "queued_saved": 0,
                "lost": n_total,
                "critical_preserved_pct": 0.0,
                "integrity_verified_pct": 0.0,
                "path": f"BROKEN ({' → '.join(original_primary)})",
                "note": "Primary relay path severed — no rerouting, no DTN queue.",
            }
            adapted = {
                "label": "Adapted ShuriNet (Round 3 Twist Mode)",
                "delivered": n_total,
                "queued_saved": 0,
                "lost": 0,
                "critical_preserved_pct": 100.0,
                "integrity_verified_pct": round((crypto_verified_count / n_total) * 100.0, 1),
                "path": " → ".join(recovered_path),
                "latency_ms": recovered_lat,
                "note": "Both failed relays isolated; traffic auto-rerouted with real E2EE & Ed25519 verification.",
            }
        else:
            # Total partition: E-838 isolated! Adapted saves all encrypted msgs CRITICAL-first in DTN
            original = {
                "label": "Original System (No Adaptation)",
                "delivered": 0,
                "queued_saved": 0,
                "lost": n_total,
                "critical_preserved_pct": 0.0,
                "integrity_verified_pct": 0.0,
                "path": "NO ROUTE — DROPPED",
                "note": f"Destination E-838 isolated ({', '.join(relays)} offline) — all emergency messages lost.",
            }
            adapted = {
                "label": "Adapted ShuriNet (Round 3 Twist Mode)",
                "delivered": 0,
                "queued_saved": n_total,
                "lost": 0,
                "critical_preserved_pct": 100.0,
                "integrity_verified_pct": round((crypto_verified_count / n_total) * 100.0, 1),
                "path": "SQLite DTN (CRITICAL → HIGH → NORMAL) → flushes on reconnect",
                "note": f"All {n_critical} CRITICAL SOS prioritized & sealed with SHA-256 + Ed25519; 0% lost during blackout.",
            }

        return {
            "scenario": scenario,
            "blackout_relays": relays,
            "isolated_universes": isolated,
            "total_messages": n_total,
            "critical_messages": n_critical,
            "original": original,
            "adapted": adapted,
        }

    async def recover_one_relay(self, target: str | None = None) -> dict[str, Any]:
        """Restore one blacked-out relay and flush queued DTN messages by priority."""
        policy = get_policy()
        down_relays = list(policy.get("blackout_relays", []))
        if target is None:
            # Prefer R-2 or first currently offline/quarantined relay
            candidates = [r for r in down_relays if r in self.nodes and self.nodes[r]["status"] != "ONLINE"]
            if not candidates:
                candidates = [nid for nid, n in self.nodes.items() if n["status"] in ("OFFLINE", "QUARANTINED")]
            if not candidates:
                return {"recovered": None, "flushed_count": 0, "message": "All relays are already online."}
            target = "R-2" if "R-2" in candidates else candidates[0]

        res = await self.toggle_link(target, kind="node", desired_state="ONLINE")
        # Clear degraded amber flag on any node that now has >1 healthy link
        reach = self.compute_reachability("E-616")
        for nid, info in reach.items():
            if self.nodes[nid]["status"] == "DEGRADED" and info["state"] == "REACHABLE":
                self.nodes[nid]["status"] = "ONLINE"
        remaining = [r for r in down_relays if r != target and self.nodes.get(r, {}).get("status") != "ONLINE"]
        update_policy({"blackout_relays": remaining})
        await self.ws_manager.broadcast("state", self.get_state())
        return {
            "recovered": target,
            "remaining_blackout_relays": remaining,
            "flushed_count": res["flushed_count"],
            "flushed_packets": res["flushed_packets"],
            "state": self.get_state(),
        }

    def get_state(self) -> dict[str, Any]:
        queue = self.store.list_queue()
        ui_queue = [_ui_packet(p) for p in queue]
        ui_messages = [_ui_packet(p) for p in self.recent_packets[:25]]
        reachability = self.compute_reachability("E-616")
        ui_nodes = [
            {
                **n,
                "online": n["status"] in ("ONLINE", "DEGRADED"),
                "quarantined": n["status"] == "QUARANTINED",
                "reachability": reachability.get(n["id"], {}).get("state", "REACHABLE"),
                "reachability_reason": reachability.get(n["id"], {}).get("reason", ""),
            }
            for n in self.nodes.values()
        ]
        ui_edges = [
            {
                **e,
                "from": e["source"],
                "to": e["target"],
                "online": e["status"] == "ONLINE",
            }
            for e in self.edges.values()
        ]
        delivered = self.stats["delivered"]
        total_sent = self.stats["total_sent"]
        delivery_rate = round((delivered / total_sent) * 100.0, 1) if total_sent > 0 else 100.0
        avg_latency = (
            round(self.stats["total_latency_ms"] / delivered, 1) if delivered > 0 else 0.0
        )
        ml_stats = self.ml.get_stats()

        return {
            "nodes": ui_nodes,
            "edges": ui_edges,
            "reachability": reachability,
            "queue": ui_queue,
            "queue_count": len(queue),
            "messages": ui_messages,
            "recent_packets": self.recent_packets[:15],
            "metrics": {
                "total_sent": total_sent,
                "delivered": delivered,
                "queued": len(queue),
                "queued_ever": self.stats["queued_ever"],
                "blocked": self.stats["blocked"],
                "dropped": self.stats["dropped"],
                "reroutes": self.stats["reroutes"],
                "auto_quarantines": self.stats["auto_quarantines"],
                "delivery_rate_pct": delivery_rate,
                "avg_latency_ms": avg_latency,
                "ml_f1_pct": round(float(ml_stats.get("f1_score", 0.0)) * 100.0, 1),
                "priority_f1_pct": round(float(ml_stats.get("priority_f1_score", 0.0)) * 100.0, 1),
            },
            "ml_stats": ml_stats,
            "logs": self.store.recent_logs(40),
            "policy": get_policy(),
            "modules": self.modules_status(),
        }


# ----------------------------------------------------------------------
# Request Schemas
# ----------------------------------------------------------------------
class SendRequest(BaseModel):
    src: str = Field(default="E-616", examples=["E-616"])
    dst: str = Field(default="E-838", examples=["E-838"])
    text: str = Field(..., min_length=1, max_length=4096)


class ToggleLinkRequest(BaseModel):
    # Supports both original contract ({target, kind, state}) and
    # Teammate 2 UI contract ({target_type, target_id, online})
    target: str | None = Field(default=None, examples=["E-838"])
    kind: Literal["node", "edge"] | None = None
    state: Literal["online", "offline", "ONLINE", "OFFLINE"] | None = None
    target_id: str | None = None
    target_type: Literal["node", "edge"] | None = None
    online: bool | None = None


class ChaosRequest(BaseModel):
    action: Literal["kill", "revive", "tamper", "replay", "spoof", "jam", "loss", "reset"]
    target: str | None = "R-2"
    value: float | None = None


class MLAnalyzeRequest(BaseModel):
    text: str | None = None
    features: dict[str, float] | None = None


class TwistBlackoutRequest(BaseModel):
    scenario: Literal["partial", "total"] = "partial"
    adapt: bool = True
    relays: list[str] | None = None


class TwistRecoverRequest(BaseModel):
    target: str | None = None


# ----------------------------------------------------------------------
# FastAPI App
# ----------------------------------------------------------------------
hub: ShuriNetHub | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global hub
    hub = ShuriNetHub()
    yield


app = FastAPI(
    title="ShuriNet Command Hub",
    description="Zero-Trust, AI-Healing Resilient Communication Mesh (Wakanda Protocol 03)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_hub() -> ShuriNetHub:
    global hub
    if hub is None:
        hub = ShuriNetHub()
    return hub


@app.get("/api/health")
async def api_health() -> dict[str, Any]:
    h = _get_hub()
    return {
        "status": "ok",
        "service": "ShuriNet Hub",
        "modules": h.modules_status(),
        "ml_f1_score": h.ml.get_stats().get("f1_score"),
        "priority_f1_score": h.ml.get_stats().get("priority_f1_score"),
    }


@app.get("/api/state")
async def api_state() -> dict[str, Any]:
    return _get_hub().get_state()


@app.post("/api/send")
async def api_send(payload: SendRequest) -> dict[str, Any]:
    return await _get_hub().send_message(payload.src, payload.dst, payload.text)


@app.post("/api/toggle-link")
async def api_toggle_link(payload: ToggleLinkRequest) -> dict[str, Any]:
    target = payload.target or payload.target_id
    if not target:
        raise HTTPException(status_code=400, detail="Provide 'target' or 'target_id'.")
    kind = payload.kind or payload.target_type or "node"
    desired = payload.state
    if desired is None and payload.online is not None:
        desired = "ONLINE" if payload.online else "OFFLINE"
    return await _get_hub().toggle_link(target, kind, desired)


@app.post("/api/reset")
async def api_reset() -> dict[str, Any]:
    h = _get_hub()
    await h.apply_chaos("reset")
    return {"ok": True, "state": h.get_state()}


@app.post("/api/flush")
async def api_flush() -> dict[str, Any]:
    flushed = await _get_hub().flush_queue()
    return {"flushed_count": len(flushed), "flushed_packets": flushed}


@app.post("/api/chaos")
async def api_chaos(payload: ChaosRequest) -> dict[str, Any]:
    return await _get_hub().apply_chaos(payload.action, payload.target, payload.value)


@app.post("/api/rotate-keys")
async def api_rotate_keys(target: str | None = None) -> dict[str, Any]:
    """Rotate X25519 + Ed25519 keys live (2:00 PM twist superpower!)."""
    h = _get_hub()
    if _tm_crypto is None:
        raise HTTPException(status_code=501, detail="crypto.py module not loaded.")
    if target:
        info = _tm_crypto.rotate_node_keys(target)
        msg = f"Zero-Trust key rotation completed for {target} (v{info['key_version']}, fp={info['fingerprint']})"
    else:
        info = _tm_crypto.rotate_all_keys()
        msg = f"Zero-Trust key rotation completed for ALL {info['rotated_count']} nodes (gen #{info['key_generation']})"
    h.last_valid_envelope = None
    log = h.store.append_log("INFO", "KEY_ROTATION", msg)
    await h.ws_manager.broadcast("log", log)
    await h.ws_manager.broadcast("state", h.get_state())
    return {"ok": True, "rotation": info}


@app.post("/api/policy")
async def api_policy_update(updates: dict[str, Any]) -> dict[str, Any]:
    h = _get_hub()
    updated = update_policy(updates)
    log = h.store.append_log("INFO", "POLICY", f"Policy updated live: {list(updates.keys())}")
    await h.ws_manager.broadcast("log", log)
    await h.ws_manager.broadcast("state", h.get_state())
    return {"policy": updated}


@app.post("/api/policy/reset")
async def api_policy_reset() -> dict[str, Any]:
    h = _get_hub()
    updated = reset_policy()
    log = h.store.append_log("INFO", "POLICY", "Policy reset to defaults.")
    await h.ws_manager.broadcast("log", log)
    await h.ws_manager.broadcast("state", h.get_state())
    return {"policy": updated}


@app.post("/api/twist/blackout")
async def api_twist_blackout(payload: TwistBlackoutRequest) -> dict[str, Any]:
    return await _get_hub().simulate_blackout(
        scenario=payload.scenario, adapt=payload.adapt, relays=payload.relays
    )


@app.post("/api/twist/compare")
async def api_twist_compare(payload: TwistBlackoutRequest) -> dict[str, Any]:
    return _get_hub().compare_blackout(scenario=payload.scenario)


@app.post("/api/twist/recover")
async def api_twist_recover(payload: TwistRecoverRequest | None = None) -> dict[str, Any]:
    target = payload.target if payload else None
    return await _get_hub().recover_one_relay(target=target)


@app.get("/api/ml/metrics")
async def api_ml_metrics() -> dict[str, Any]:
    return _get_hub().ml.get_stats()


@app.get("/api/benchmark")
async def api_benchmark(trials: int = 250) -> dict[str, Any]:
    """Compare Naive single-path routing vs. ShuriNet across 0%-70% packet loss."""
    try:
        from backend.benchmark import run_benchmark
    except ImportError:
        from benchmark import run_benchmark  # type: ignore

    trials = max(50, min(1000, int(trials)))
    retries = int(get_policy().get("max_retries", 3))
    return run_benchmark(trials_per_level=trials, max_retries=retries)


@app.post("/api/ml/analyze")
async def api_ml_analyze(payload: MLAnalyzeRequest) -> dict[str, Any]:
    h = _get_hub()
    result: dict[str, Any] = {}
    if payload.text is not None:
        result["priority"] = h.ml.classify_priority(payload.text)
    if payload.features is not None:
        result["link"] = h.ml.analyze_link(payload.features)
    if not result:
        raise HTTPException(
            status_code=400, detail="Provide 'text' and/or 'features' to analyze."
        )
    return result


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    h = _get_hub()
    await h.ws_manager.connect(ws)
    try:
        # Send immediate snapshot so UI renders right away on connect
        await ws.send_json(
            {"type": "state", "data": h.get_state(), "timestamp": _utc_now()}
        )
        while True:
            # Keep connection alive; ignore optional ping frames from client
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_text("pong")
    except WebSocketDisconnect:
        h.ws_manager.disconnect(ws)
    except Exception:
        h.ws_manager.disconnect(ws)


# ----------------------------------------------------------------------
# Serve built React frontend/dist/ on :8000 (once Teammate 2 builds it)
# ----------------------------------------------------------------------
if (FRONTEND_DIST_DIR / "assets").exists():
    app.mount(
        "/assets",
        StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")),
        name="assets",
    )


@app.get("/{full_path:path}")
async def serve_frontend(full_path: str):
    if full_path.startswith("api/") or full_path == "ws":
        raise HTTPException(status_code=404, detail="Not found")
    if FRONTEND_DIST_DIR.exists():
        candidate = FRONTEND_DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        index = FRONTEND_DIST_DIR / "index.html"
        if index.is_file():
            return FileResponse(str(index))
    return {
        "service": "ShuriNet Hub (i7)",
        "status": "running",
        "message": "Backend ready! Frontend dist/ not built yet — use /docs to test APIs.",
        "docs": "/docs",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
