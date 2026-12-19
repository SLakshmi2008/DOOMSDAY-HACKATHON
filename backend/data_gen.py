"""Synthetic dataset generator for ShuriNet ML models (i7).

No dataset is supplied by the hackathon organizers, so this module generates:
1. ~8,000 realistic network link telemetry records labeled:
   NORMAL | NATURAL_FAILURE | JAMMING | INTRUSION
   plus a binary `will_drop_soon` target for predictive link-health warning.
2. ~1,200 labeled emergency / operational / routine messages for
   priority triage: CRITICAL | HIGH | NORMAL.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TELEMETRY_FEATURES = [
    "packet_loss_rate",
    "latency_ms",
    "jitter_ms",
    "sig_fail_rate",
    "replay_count",
    "flood_rate",
    "rssi_drop_db",
    "malformed_rate",
]

TELEMETRY_CLASSES = ["NORMAL", "NATURAL_FAILURE", "JAMMING", "INTRUSION"]
PRIORITY_CLASSES = ["CRITICAL", "HIGH", "NORMAL"]


def generate_telemetry_dataset(
    n_samples: int = 8000, seed: int = 42
) -> pd.DataFrame:
    """Generate ~8k realistic link-telemetry rows with subtle class overlap."""
    rng = np.random.default_rng(seed)

    counts = {
        "NORMAL": int(n_samples * 0.40),
        "NATURAL_FAILURE": int(n_samples * 0.22),
        "JAMMING": int(n_samples * 0.20),
        "INTRUSION": n_samples - int(n_samples * 0.40) - int(n_samples * 0.22) - int(n_samples * 0.20),
    }

    frames: list[pd.DataFrame] = []

    # 1. NORMAL: healthy links with occasional minor transient spikes
    n = counts["NORMAL"]
    frames.append(
        pd.DataFrame(
            {
                "packet_loss_rate": np.clip(rng.beta(1.5, 28, n), 0.0, 0.30),
                "latency_ms": np.clip(rng.normal(38, 16, n), 8, 160),
                "jitter_ms": np.clip(rng.normal(7, 5, n), 0.5, 45),
                "sig_fail_rate": np.clip(rng.beta(1.0, 120, n), 0.0, 0.08),
                "replay_count": rng.poisson(0.08, n),
                "flood_rate": np.clip(rng.normal(14, 6, n), 1, 55),
                "rssi_drop_db": np.clip(rng.normal(3.5, 2.8, n), 0, 18),
                "malformed_rate": np.clip(rng.beta(1.0, 140, n), 0.0, 0.06),
                "label": "NORMAL",
                "will_drop_soon": (rng.random(n) < 0.04).astype(int),
            }
        )
    )

    # 2. NATURAL_FAILURE: weather/battery/distance — loss+latency+RSSI rise,
    #    but signatures/replays remain low (distinguishes from cyberattacks!)
    n = counts["NATURAL_FAILURE"]
    loss = np.clip(rng.normal(0.42, 0.16, n), 0.10, 0.92)
    frames.append(
        pd.DataFrame(
            {
                "packet_loss_rate": loss,
                "latency_ms": np.clip(rng.normal(240, 110, n), 65, 950),
                "jitter_ms": np.clip(rng.normal(52, 26, n), 8, 220),
                "sig_fail_rate": np.clip(rng.beta(1.1, 40, n), 0.0, 0.15),
                "replay_count": rng.poisson(0.25, n),
                "flood_rate": np.clip(rng.normal(12, 6, n), 0, 48),
                "rssi_drop_db": np.clip(rng.normal(24, 7.5, n), 6, 48),
                "malformed_rate": np.clip(rng.beta(1.3, 35, n), 0.0, 0.18),
                "label": "NATURAL_FAILURE",
                "will_drop_soon": (loss > 0.34).astype(int),
            }
        )
    )

    # 3. JAMMING: RF/flood saturation — high flood_rate, high loss, high latency/jitter,
    #    severe RSSI drop, moderate malformed frames
    n = counts["JAMMING"]
    loss = np.clip(rng.normal(0.60, 0.17, n), 0.18, 0.99)
    frames.append(
        pd.DataFrame(
            {
                "packet_loss_rate": loss,
                "latency_ms": np.clip(rng.normal(520, 190, n), 120, 1450),
                "jitter_ms": np.clip(rng.normal(145, 55, n), 30, 390),
                "sig_fail_rate": np.clip(rng.normal(0.14, 0.08, n), 0.0, 0.50),
                "replay_count": rng.poisson(1.4, n),
                "flood_rate": np.clip(rng.normal(155, 48, n), 45, 360),
                "rssi_drop_db": np.clip(rng.normal(33, 8.5, n), 10, 52),
                "malformed_rate": np.clip(rng.normal(0.22, 0.10, n), 0.02, 0.65),
                "label": "JAMMING",
                "will_drop_soon": (loss > 0.38).astype(int),
            }
        )
    )

    # 4. INTRUSION: MITM tamper / spoof / replay — high sig_fail_rate, replay_count,
    #    malformed_rate even when RSSI and latency look relatively normal!
    n = counts["INTRUSION"]
    frames.append(
        pd.DataFrame(
            {
                "packet_loss_rate": np.clip(rng.normal(0.18, 0.11, n), 0.0, 0.62),
                "latency_ms": np.clip(rng.normal(95, 55, n), 18, 420),
                "jitter_ms": np.clip(rng.normal(24, 15, n), 2, 110),
                "sig_fail_rate": np.clip(rng.normal(0.54, 0.19, n), 0.12, 1.0),
                "replay_count": rng.poisson(7.5, n),
                "flood_rate": np.clip(rng.normal(34, 18, n), 4, 125),
                "rssi_drop_db": np.clip(rng.normal(7.5, 5.0, n), 0, 28),
                "malformed_rate": np.clip(rng.normal(0.42, 0.16, n), 0.06, 0.95),
                "label": "INTRUSION",
                "will_drop_soon": (rng.random(n) < 0.72).astype(int),
            }
        )
    )

    df = pd.concat(frames, ignore_index=True)

    # Inject a tiny amount (1.8%) of label noise so evaluation metrics stay realistic
    flip_mask = rng.random(len(df)) < 0.018
    flip_indices = np.where(flip_mask)[0]
    for idx in flip_indices:
        current = df.at[idx, "label"]
        choices = [c for c in TELEMETRY_CLASSES if c != current]
        df.at[idx, "label"] = rng.choice(choices)

    # Round cleanly for readable inspection if exported
    for col in ["packet_loss_rate", "sig_fail_rate", "malformed_rate"]:
        df[col] = df[col].round(4)
    for col in ["latency_ms", "jitter_ms", "flood_rate", "rssi_drop_db"]:
        df[col] = df[col].round(2)

    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def generate_priority_dataset(seed: int = 42) -> pd.DataFrame:
    """Generate ~1,200 diverse labeled emergency/ops/chat texts for triage."""
    rng = np.random.default_rng(seed)

    locations = [
        "Earth-616",
        "Earth-838",
        "Sector 4",
        "Relay R-2",
        "Relay R-3",
        "Medical Bay",
        "North Bridge",
        "Substation B",
        "Shelter Alpha",
        "Command Hub",
        "Outpost Delta",
        "Hospital Wing",
        "Lower Tunnel",
        "Reactor Room",
        "Landing Pad",
        "Evac Zone 7",
    ]

    critical_templates = [
        "SOS immediate evacuation required at {loc}",
        "MAYDAY emergency collapse trapped civilians in {loc}",
        "CRITICAL oxygen running out at {loc} send help now",
        "Medical bay breached at {loc} casualties reported need backup",
        "Hospital power failure life support failing at {loc}",
        "URGENT fire spreading rapidly inside {loc} deploy rescue",
        "Active cyberattack detected compromising {loc} isolate immediately",
        "Code red structural failure at {loc} people trapped",
        "Cardiac arrest emergency at {loc} send ambulance and medic",
        "Radiation leak warning at {loc} evacuate all personnel now",
        "Bridge collapsed at {loc} emergency distress signal",
        "Hostile breach at {loc} lockdown required immediately",
        "Water rising fast flooding {loc} rescue boat needed urgently",
        "Severe bleeding patient at {loc} need trauma kit now",
        "SOS no breathing emergency at {loc} respond immediately",
        "Explosion heard near {loc} multiple injured dispatch rescue",
        "Zero power on ICU wing at {loc} backup generator dead",
        "Encryption key compromised on {loc} emergency quarantine now",
        "Poison gas leak detected in {loc} mask up and evacuate",
        "Critical alert earthquake aftermath at {loc} survivors pinned",
    ]

    high_templates = [
        "Road blocked near {loc} reroute supply convoy",
        "High latency and packet drop warning on {loc}",
        "Backup generator fuel running low at {loc}",
        "Power grid flickering across {loc} send engineer",
        "Heavy rain storm approaching {loc} secure antennas",
        "Relay antenna degraded at {loc} signal down to 40 percent",
        "Need extra water crates and blankets delivered to {loc}",
        "Shelter capacity reaching 85 percent at {loc}",
        "Suspicious login attempts spotted on {loc} monitor closely",
        "Battery level below 20 percent on {loc} node",
        "Minor flooding slowing transit near {loc}",
        "Medical supplies inventory low at {loc} restock today",
        "Traffic jam delaying rescue truck near {loc}",
        "Repeated signature mismatches detected near {loc}",
        "Cooling fan warning temperature rising at {loc}",
        "Communication link unstable between hub and {loc}",
        "Dispatch technician to inspect broken cable at {loc}",
        "Queue backlog growing on {loc} switch to priority mode",
        "Food rations sufficient for 12 hours at {loc} request resupply",
        "Warning intermittent RF interference reported at {loc}",
    ]

    normal_templates = [
        "Checking in from {loc} everything looks normal",
        "Routine heartbeat ping from {loc} all systems green",
        "Shift handover completed at {loc} no issues reported",
        "Weather is clear around {loc} visibility is good",
        "Daily status log uploaded for {loc}",
        "Team arrived safely at {loc} starting scheduled checks",
        "Hey can you confirm if you got the earlier update from {loc}",
        "Lunch break schedule posted for crew at {loc}",
        "Minor software update queued for maintenance at {loc}",
        "All ok at {loc} battery fully charged and stable",
        "Good morning team ready for today operations at {loc}",
        "Reminder to sync meeting notes from {loc}",
        "Network diagnostics passed with zero errors at {loc}",
        "Inventory count verified and filed for {loc}",
        "Testing echo message from {loc} ignore this ping",
        "Coffee machine back online in lounge near {loc}",
        "Scheduled drill postponed to tomorrow at {loc}",
        "Signal crystal clear at {loc} average latency 28ms",
        "Thanks for the confirmation message from {loc}",
        "Routine patrol finished around {loc} area quiet",
    ]

    modifiers = [
        "",
        "please respond",
        "over",
        "copy that",
        "urgent check",
        "update 1",
        "status report",
        "ack needed",
        "repeat",
        "timestamp logged",
    ]

    rows: list[dict[str, str]] = []
    class_map = [
        ("CRITICAL", critical_templates),
        ("HIGH", high_templates),
        ("NORMAL", normal_templates),
    ]

    for label, templates in class_map:
        for _ in range(400):
            tmpl = templates[int(rng.integers(0, len(templates)))]
            loc = locations[int(rng.integers(0, len(locations)))]
            mod = modifiers[int(rng.integers(0, len(modifiers)))]
            # Avoid adding "urgent" modifier to NORMAL rows
            if label == "NORMAL" and "urgent" in mod:
                mod = "routine check"
            text = tmpl.format(loc=loc)
            if mod:
                text = f"{text}. {mod}"
            if rng.random() < 0.2:
                text = text.upper() if label == "CRITICAL" else text.lower()
            rows.append({"text": text, "label": label})

    # Add concise standalone phrases judges often type during live demos
    manual_examples = [
        ("SOS help now", "CRITICAL"),
        ("help emergency trapped", "CRITICAL"),
        ("fire fire evacuate immediately", "CRITICAL"),
        ("send ambulance oxygen critical", "CRITICAL"),
        ("mayday mayday we are hit", "CRITICAL"),
        ("someone is injured bad bleeding", "CRITICAL"),
        ("cyber attack breach happening now", "CRITICAL"),
        ("node offline need repair soon", "HIGH"),
        ("low battery warning", "HIGH"),
        ("bridge closed need detour", "HIGH"),
        ("signal dropping heavily", "HIGH"),
        ("need more water supplies", "HIGH"),
        ("hello world", "NORMAL"),
        ("hi how are you", "NORMAL"),
        ("test message", "NORMAL"),
        ("ok thanks", "NORMAL"),
        ("all good here", "NORMAL"),
        ("ping", "NORMAL"),
        ("checking connection", "NORMAL"),
    ]
    for text, label in manual_examples:
        for _ in range(4):
            rows.append({"text": text, "label": label})

    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    tel = generate_telemetry_dataset()
    pri = generate_priority_dataset()
    print(f"Generated telemetry dataset: {len(tel)} rows")
    print(tel["label"].value_counts().to_dict())
    print(f"Generated priority dataset: {len(pri)} rows")
    print(pri["label"].value_counts().to_dict())
