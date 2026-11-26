"""COCO class ids the runtime uses. Kept apart from models.py so that processes
which never run a model (scheduler, dashboard) don't pay for importing torch."""
CLASSES = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
           24: "backpack", 26: "handbag", 34: "baseball bat", 43: "knife", 76: "scissors"}
WEAPONS = (34, 43, 76)
PERSON = 0


def crime_score(peak):
    """peak: {label: best prompt probability}. Returns (score, top crime label).
    Score = best crime prompt / (best crime prompt + best normal prompt):
    0.5 = undecided, 1.0 = certainly crime. Used by both the scheduler and
    scripts/calibrate.py, so thresholds calibrated offline mean the same live."""
    crimes = {k: v for k, v in peak.items() if k != "normal"}
    top = max(crimes, key=crimes.get) if crimes else "normal"
    p_top, p_norm = crimes.get(top, 0.0), peak.get("normal", 0.0)
    return p_top / max(p_top + p_norm, 1e-9), top
