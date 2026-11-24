"""COCO class ids the runtime uses. Kept apart from models.py so that processes
which never run a model (scheduler, dashboard) don't pay for importing torch."""
CLASSES = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
           24: "backpack", 26: "handbag", 34: "baseball bat", 43: "knife", 76: "scissors"}
WEAPONS = (34, 43, 76)
PERSON = 0
