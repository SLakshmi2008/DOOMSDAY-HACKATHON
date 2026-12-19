"""Enhanced synthetic dataset generator for ShuriNet ML models (i7).

No dataset is supplied by the hackathon organizers, so this module generates:
1. ~20,000 realistic network link telemetry records across:
   NORMAL | NATURAL_FAILURE | JAMMING | INTRUSION
   including early/subtle attacks, severe natural weather, and label noise
   plus `will_drop_soon` for nonlinear link-health prediction.
2. ~4,500+ diverse emergency / operational / routine messages for
   priority triage (CRITICAL | HIGH | NORMAL), including typos, short SOS
   messages, cyber incidents, medical emergencies, and hard negatives
   (messages containing scary words in harmless context).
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
    n_samples: int = 20000, seed: int = 42
) -> pd.DataFrame:
    """Generate ~20k realistic link-telemetry rows with hard boundary cases."""
    rng = np.random.default_rng(seed)

    n_normal = int(n_samples * 0.36)
    n_nat = int(n_samples * 0.22)
    n_jam = int(n_samples * 0.21)
    n_int = n_samples - n_normal - n_nat - n_jam

    frames: list[pd.DataFrame] = []

    # 1. NORMAL — healthy links (with occasional brief congestion burst)
    loss_n = np.clip(rng.beta(1.5, 25, n_normal), 0.0, 0.32)
    burst = rng.random(n_normal) < 0.08
    lat_n = np.clip(
        rng.normal(40, 18, n_normal) + burst * rng.uniform(35, 90, n_normal), 8, 220
    )
    frames.append(
        pd.DataFrame(
            {
                "packet_loss_rate": loss_n,
                "latency_ms": lat_n,
                "jitter_ms": np.clip(
                    rng.normal(8, 6, n_normal) + burst * rng.uniform(10, 25, n_normal),
                    0.5,
                    70,
                ),
                "sig_fail_rate": np.clip(rng.beta(1.0, 100, n_normal), 0.0, 0.12),
                "replay_count": rng.poisson(0.12, n_normal),
                "flood_rate": np.clip(
                    rng.normal(16, 8, n_normal) + burst * rng.uniform(12, 28, n_normal),
                    1,
                    75,
                ),
                "rssi_drop_db": np.clip(rng.normal(4.0, 3.2, n_normal), 0, 22),
                "malformed_rate": np.clip(rng.beta(1.0, 120, n_normal), 0.0, 0.10),
                "label": "NORMAL",
                "will_drop_soon": (
                    (loss_n > 0.20) | (lat_n > 150) | (rng.random(n_normal) < 0.03)
                ).astype(int),
            }
        )
    )

    # 2. NATURAL_FAILURE — weather, distance, dead battery, antenna tilt
    mild_nat = rng.random(n_nat) < 0.22
    loss_f = np.where(
        mild_nat,
        np.clip(rng.normal(0.28, 0.09, n_nat), 0.08, 0.55),
        np.clip(rng.normal(0.50, 0.17, n_nat), 0.16, 0.96),
    )
    lat_f = np.clip(rng.normal(255, 130, n_nat), 55, 1100)
    rssi_f = np.clip(rng.normal(24, 9.0, n_nat), 5, 50)
    frames.append(
        pd.DataFrame(
            {
                "packet_loss_rate": loss_f,
                "latency_ms": lat_f,
                "jitter_ms": np.clip(rng.normal(55, 32, n_nat), 8, 260),
                "sig_fail_rate": np.clip(rng.beta(1.1, 35, n_nat), 0.0, 0.20),
                "replay_count": rng.poisson(0.35, n_nat),
                "flood_rate": np.clip(rng.normal(14, 8, n_nat), 0, 58),
                "rssi_drop_db": rssi_f,
                "malformed_rate": np.clip(rng.beta(1.4, 30, n_nat), 0.0, 0.24),
                "label": "NATURAL_FAILURE",
                "will_drop_soon": ((loss_f > 0.34) | (rssi_f > 28)).astype(int),
            }
        )
    )

    # 3. JAMMING — heavy RF/DDoS flood + mild early-stage ramp-up jamming
    early_jam = rng.random(n_jam) < 0.20
    loss_j = np.where(
        early_jam,
        np.clip(rng.normal(0.35, 0.11, n_jam), 0.14, 0.65),
        np.clip(rng.normal(0.64, 0.17, n_jam), 0.22, 0.99),
    )
    flood_j = np.where(
        early_jam,
        np.clip(rng.normal(72, 20, n_jam), 38, 130),
        np.clip(rng.normal(170, 55, n_jam), 65, 420),
    )
    frames.append(
        pd.DataFrame(
            {
                "packet_loss_rate": loss_j,
                "latency_ms": np.clip(rng.normal(510, 210, n_jam), 95, 1600),
                "jitter_ms": np.clip(rng.normal(140, 60, n_jam), 20, 420),
                "sig_fail_rate": np.clip(rng.normal(0.15, 0.09, n_jam), 0.0, 0.55),
                "replay_count": rng.poisson(1.6, n_jam),
                "flood_rate": flood_j,
                "rssi_drop_db": np.clip(rng.normal(32, 9.5, n_jam), 8, 54),
                "malformed_rate": np.clip(rng.normal(0.24, 0.11, n_jam), 0.02, 0.72),
                "label": "JAMMING",
                "will_drop_soon": ((loss_j > 0.36) | (flood_j > 90)).astype(int),
            }
        )
    )

    # 4. INTRUSION — MITM tamper / spoof / replay (including stealthy low-rate attacks)
    stealth = rng.random(n_int) < 0.22
    sig_i = np.where(
        stealth,
        np.clip(rng.normal(0.28, 0.10, n_int), 0.10, 0.58),
        np.clip(rng.normal(0.62, 0.18, n_int), 0.18, 1.0),
    )
    replay_i = np.where(stealth, rng.poisson(2.8, n_int), rng.poisson(9.0, n_int))
    mal_i = np.where(
        stealth,
        np.clip(rng.normal(0.24, 0.09, n_int), 0.06, 0.52),
        np.clip(rng.normal(0.47, 0.16, n_int), 0.10, 0.96),
    )
    frames.append(
        pd.DataFrame(
            {
                "packet_loss_rate": np.clip(rng.normal(0.19, 0.12, n_int), 0.0, 0.68),
                "latency_ms": np.clip(rng.normal(98, 60, n_int), 16, 480),
                "jitter_ms": np.clip(rng.normal(25, 16, n_int), 2, 120),
                "sig_fail_rate": sig_i,
                "replay_count": replay_i,
                "flood_rate": np.clip(rng.normal(34, 19, n_int), 3, 140),
                "rssi_drop_db": np.clip(rng.normal(8.0, 5.5, n_int), 0, 32),
                "malformed_rate": mal_i,
                "label": "INTRUSION",
                "will_drop_soon": (
                    (sig_i > 0.35) | (replay_i >= 4) | (rng.random(n_int) < 0.55)
                ).astype(int),
            }
        )
    )

    df = pd.concat(frames, ignore_index=True)

    # Inject 2.5% realistic label noise (prevents fake 100% metrics)
    flip_indices = np.where(rng.random(len(df)) < 0.025)[0]
    for idx in flip_indices:
        current = df.at[idx, "label"]
        choices = [c for c in TELEMETRY_CLASSES if c != current]
        df.at[idx, "label"] = rng.choice(choices)

    for col in ["packet_loss_rate", "sig_fail_rate", "malformed_rate"]:
        df[col] = df[col].round(4)
    for col in ["latency_ms", "jitter_ms", "flood_rate", "rssi_drop_db"]:
        df[col] = df[col].round(2)

    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _typo_variant(text: str, rng: np.random.Generator) -> str:
    """Occasionally inject realistic mobile/emergency typos."""
    replacements = {
        "emergency": "emergncy",
        "oxygen": "oxygn",
        "evacuate": "evac",
        "immediately": "asap",
        "please": "pls",
        "hospital": "hosp",
        "help": "hlep",
        "injured": "hurt",
        "battery": "battry",
        "signal": "sig",
        "message": "msg",
        "attack": "atk",
        "connection": "conn",
    }
    words = text.split()
    out = []
    for w in words:
        lw = w.lower().strip(".,!?")
        if lw in replacements and rng.random() < 0.35:
            out.append(replacements[lw])
        else:
            out.append(w)
    return " ".join(out)


def generate_priority_dataset(seed: int = 42) -> pd.DataFrame:
    """Generate ~4,500 diverse triage examples incl. typos & hard negatives."""
    rng = np.random.default_rng(seed)

    locations = [
        "Earth-616", "Earth-838", "Sector 4", "Sector 9", "Relay R-1", "Relay R-2",
        "Relay R-3", "Relay R-4", "Relay R-5", "Medical Bay", "North Bridge",
        "Substation B", "Shelter Alpha", "Shelter Bravo", "Command Hub",
        "Outpost Delta", "Hospital Wing", "ICU Floor", "Lower Tunnel",
        "Reactor Room", "Landing Pad", "Evac Zone 7", "East Gate", "Ward C",
        "Basement Level", "Radio Tower", "Power Plant", "Main Corridor",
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
        "SOS patient stopped breathing at {loc} respond immediately",
        "Explosion heard near {loc} multiple injured dispatch rescue",
        "Zero power on ICU wing at {loc} backup generator dead",
        "Encryption key compromised on {loc} emergency quarantine now",
        "Poison gas leak detected in {loc} mask up and evacuate",
        "Earthquake aftermath at {loc} survivors pinned under rubble",
        "Roof fell on us at {loc} cannot get out send team",
        "Child unconscious and choking in {loc} need doctor right away",
        "Smoke filling the hallway in {loc} exit blocked",
        "Need defibrillator immediately at {loc} heart stopped",
        "Heavy gunshots and breach alert near {loc} lockdown now",
        "Fuel tank ignited at {loc} imminent explosion evacuate",
        "Severe head injury bleeding badly at {loc} send stretcher",
        "Emergency insulin shock patient collapsing at {loc}",
        "Substation short circuit sparking fire inside {loc}",
        "Ransomware encrypting control server at {loc} disconnect node",
        "Rogue insider leaking keys from {loc} revoke access immediately",
        "Landslide buried road crew at {loc} need excavators fast",
        "SOS trapped in elevator no air at {loc}",
        "Chemical spill burning eyes inside {loc} hazmat required",
        "Two workers electrocuted at {loc} start CPR send ambulance",
        "Distress beacon activated from {loc} life threatening situation",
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
        "Bridge weight limit reduced near {loc} divert heavy trucks",
        "Generator making strange noise at {loc} schedule check soon",
        "Need additional radios and spare batteries at {loc}",
        "Sensor calibration drifting on {loc} verify readings",
        "Increased jitter affecting voice relay through {loc}",
        "Streetlights out along access road near {loc}",
        "Pharmacy running low on bandages and saline at {loc}",
        "Possible replay packets observed on gateway {loc}",
        "Wind gusts knocking dish alignment off at {loc}",
        "Water pressure dropping in storage tank at {loc}",
        "Backup line switched to secondary route via {loc}",
        "Two volunteers exhausted at {loc} need shift replacement",
        "Node disk space above 90 percent on {loc} clear cache",
        "Delayed shipment of tents expected late to {loc}",
        "Moderate smoke haze reported downwind from {loc}",
        "Alert unauthorized port scan detected near {loc}",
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
        "Sending weekly spreadsheet summary for {loc}",
        "Printer jammed in admin office near {loc}",
        "Anyone want tea from the canteen near {loc}",
        "Parking lot repainted outside {loc}",
        "Firmware documentation updated for {loc}",
        "Lights look fine along corridor in {loc}",
        "Just saying hello from the night crew at {loc}",
        "Training slides uploaded to shared folder from {loc}",
        "All volunteers accounted for and resting at {loc}",
        "No changes since morning briefing at {loc}",
        "False alarm drill completed at {loc} everyone safe",
        "Watched a movie about a fire rescue last night at {loc}",
        "Remember to turn off extra lights before leaving {loc}",
        "Meeting pushed by 15 minutes in room {loc}",
        "Battery swapped and tested okay at {loc}",
        "Standby mode active at {loc} waiting for next cycle",
    ]

    modifiers = [
        "", "please respond", "over", "copy that", "ack needed",
        "timestamp logged", "status update", "let us know", "repeat",
        "from field team", "via relay", "logged",
    ]

    rows: list[dict[str, str]] = []
    for label, templates in [
        ("CRITICAL", critical_templates),
        ("HIGH", high_templates),
        ("NORMAL", normal_templates),
    ]:
        for _ in range(1450):
            tmpl = templates[int(rng.integers(0, len(templates)))]
            loc = locations[int(rng.integers(0, len(locations)))]
            mod = modifiers[int(rng.integers(0, len(modifiers)))]
            text = tmpl.format(loc=loc)
            if mod:
                text = f"{text}. {mod}" if rng.random() < 0.5 else f"{text}, {mod}"
            if rng.random() < 0.28:
                text = _typo_variant(text, rng)
            if rng.random() < 0.18:
                text = text.upper() if label == "CRITICAL" else text.lower()
            rows.append({"text": text, "label": label})

    manual_examples = [
        # CRITICAL
        ("SOS", "CRITICAL"),
        ("MAYDAY", "CRITICAL"),
        ("SOS help now", "CRITICAL"),
        ("help emergency trapped", "CRITICAL"),
        ("fire fire evacuate immediately", "CRITICAL"),
        ("send ambulance oxygen critical", "CRITICAL"),
        ("my brother cannot breathe call a doctor", "CRITICAL"),
        ("someone collapsed no pulse need medic", "CRITICAL"),
        ("active attack node compromised isolate now", "CRITICAL"),
        ("building shaking people stuck inside", "CRITICAL"),
        ("flood water inside house rescue us", "CRITICAL"),
        ("gas smell strong dizzy evacuate", "CRITICAL"),
        ("severe bleeding trauma kit asap", "CRITICAL"),
        ("power lost on ventilator icu emergency", "CRITICAL"),
        ("hlep emergncy roof fell on us", "CRITICAL"),
        ("oxygn running out pls send help", "CRITICAL"),
        ("explosion outside casualties need backup", "CRITICAL"),
        ("heart attack patient unresponsive", "CRITICAL"),
        # HIGH
        ("node offline need repair soon", "HIGH"),
        ("low battery warning", "HIGH"),
        ("bridge closed need detour", "HIGH"),
        ("signal dropping heavily", "HIGH"),
        ("need more water supplies", "HIGH"),
        ("road blocked by fallen tree", "HIGH"),
        ("packet loss spiking to 50 percent", "HIGH"),
        ("generator fuel at 15 percent", "HIGH"),
        ("strange failed logins on relay", "HIGH"),
        ("shelter almost full redirect families", "HIGH"),
        ("interference on channel 3", "HIGH"),
        ("food supplies running low", "HIGH"),
        ("relay heating up fan warning", "HIGH"),
        ("convoy delayed by storm", "HIGH"),
        # NORMAL (including hard negatives with scary words!)
        ("hello world", "NORMAL"),
        ("hi how are you", "NORMAL"),
        ("test message", "NORMAL"),
        ("ok thanks", "NORMAL"),
        ("all good here", "NORMAL"),
        ("ping", "NORMAL"),
        ("checking connection", "NORMAL"),
        ("just checking in lunch looks good", "NORMAL"),
        ("is the cafeteria open today", "NORMAL"),
        ("no emergency just testing the chat", "NORMAL"),
        ("fire drill ended everyone back at desks", "NORMAL"),
        ("false alarm everything is calm and safe", "NORMAL"),
        ("urgent reminder to fill out the attendance form", "NORMAL"),
        ("watched a documentary about earthquakes last night", "NORMAL"),
        ("did you read the emergency handbook pdf", "NORMAL"),
        ("good job team shift completed smoothly", "NORMAL"),
        ("see you tomorrow morning", "NORMAL"),
        ("got your message loud and clear", "NORMAL"),
    ]
    for text, label in manual_examples:
        for _ in range(4):
            rows.append({"text": text, "label": label})

    df = pd.DataFrame(rows)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    tel = generate_telemetry_dataset()
    pri = generate_priority_dataset()
    print(f"Telemetry dataset: {len(tel)} rows -> {tel['label'].value_counts().to_dict()}")
    print(f"Priority dataset:  {len(pri)} rows -> {pri['label'].value_counts().to_dict()}")
