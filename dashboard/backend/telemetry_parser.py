
import re


def parse_telemetry(line: str):

    line = line.strip()
    parts = line.split(",")

    try:

        # Stage 1: Keyword spotting
        if parts[0] == "KWS" and len(parts) == 6:
            return {
                "type": "kws",
                "uptime_ms": int(parts[1]),
                "probability": float(parts[2]),
                "triggered": bool(int(parts[3])),
                "feature_ms": int(parts[4]) / 1000,
                "inference_ms": int(parts[5]) / 1000,
            }

        # Stage 2: Speaker verification
        if parts[0] == "VERIFY" and len(parts) == 6:
            return {
                "type": "verification",
                "uptime_ms": int(parts[1]),
                "probability": float(parts[2]),
                "similarity": float(parts[3]),
                "verified": bool(int(parts[4])),
                "inference_ms": int(parts[5]) / 1000,
            }

        # Successful authentication
        if line.startswith("VERIFIED:"):
            return {
                "type": "authentication",
                "accepted": True,
                "message": line,
                "led_pulse_ms": 300,
            }

        # Failed authentication
        if line.startswith("REJECTED:"):
            return {
                "type": "authentication",
                "accepted": False,
                "message": line,
                "led_pulse_ms": 0,
            }

        # Enrollment started
        if line.startswith("=== LIVE MIC ENROLLMENT"):
            return {
                "type": "enrollment",
                "status": "started",
                "total_clips": 5,
                "message": line,
            }

        # Enrollment clip progress
        clip_match = re.match(
            r"Clip (\d+)/(\d+):?\s*(.*)", line
        )

        if clip_match:

            clip = int(clip_match.group(1))
            total = int(clip_match.group(2))
            detail = clip_match.group(3)

            status = "waiting"

            if "SPEAK NOW" in detail:
                status = "recording"
            elif "captured" in detail:
                status = "captured"
            elif "too quiet" in detail:
                status = "retry"
            elif "get ready" in detail:
                status = "preparing"

            rms_match = re.search(
                r"rms=([\d.]+)", detail
            )

            latency_match = re.search(
                r"emb=(\d+) ms", detail
            )

            return {
                "type": "enrollment",
                "status": status,
                "clip": clip,
                "total_clips": total,
                "rms": (
                    float(rms_match.group(1))
                    if rms_match else None
                ),
                "inference_ms": (
                    int(latency_match.group(1))
                    if latency_match else None
                ),
                "message": line,
            }

        # Live enrollment completed
        if line.startswith("=== ENROLLED"):

            threshold_match = re.search(
                r"thr=([\d.]+)", line
            )

            clips_match = re.search(
                r"ENROLLED (\d+) LIVE CLIPS", line
            )

            return {
                "type": "enrollment",
                "status": "completed",
                "saved": True,
                "total_clips": (
                    int(clips_match.group(1))
                    if clips_match else 5
                ),
                "threshold": (
                    float(threshold_match.group(1))
                    if threshold_match else None
                ),
                "message": line,
            }

        # Enrollment errors
        if (
            line.startswith("MIC ENROLL")
            or line.startswith("ENROLL aborted")
        ):

            status = "error"

            if "cancelled" in line:
                status = "cancelled"
            elif "NVS save failed" in line:
                status = "completed_ram_only"

            return {
                "type": "enrollment",
                "status": status,
                "message": line,
            }

        # Voiceprint information
        if line.startswith("voiceprint source="):

            match = re.search(
                r"source=(\S+) num_clips=(\d+) threshold=([\d.]+)",
                line
            )

            if match:
                return {
                    "type": "voiceprint",
                    "source": match.group(1),
                    "num_clips": int(match.group(2)),
                    "threshold": float(match.group(3)),
                }

        # Model information
        if line.startswith("KWS model="):

            match = re.search(
                r"model=(\S+) sha=(\S+)", line
            )

            if match:
                return {
                    "type": "model_info",
                    "model": "kws",
                    "version": match.group(1),
                    "sha": match.group(2),
                }

        if line.startswith("EMBED model="):
            return {
                "type": "model_info",
                "model": "embedder",
                "version": line.split("=", 1)[1],
            }

        # Tensor arena memory usage
        if line.startswith("kws arena="):

            match = re.search(
                r"kws arena=(\d+)/(\d+) bytes"
                r" \| emb arena=(\d+)/(\d+) bytes",
                line
            )

            if match:
                return {
                    "type": "memory",
                    "kws_used_bytes": int(match.group(1)),
                    "kws_total_bytes": int(match.group(2)),
                    "embedder_used_bytes": int(match.group(3)),
                    "embedder_total_bytes": int(match.group(4)),
                }

        # Device ready
        if line == "KWS+EMBED ready":
            return {
                "type": "device_ready",
                "ready": True,
            }

    except (ValueError, IndexError):

        return {
            "type": "parse_error",
            "message": line,
        }

    # Preserve unrecognized firmware messages
    return {
        "type": "log",
        "message": line,
    }
