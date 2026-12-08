"""Places the drone knows, stored in a JSON file so they survive restarts.

A place is a position plus optional notes:
    "kitchen":  {"x": 3.1, "y": 2.0, "z": 1.2}                                   (named by you)
    "spot_4":   {"x": 2.0, "y": 3.0, "z": 1.2, "room": "kitchen",
                 "description": "facing 0 deg: fridge, counter; facing 90 deg: ..."}   (from a survey)
goto_place accepts a place name OR a room type ("kitchen" finds the first spot labelled kitchen).
"""

import json
from pathlib import Path


class Places:
    def __init__(self, path):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def _save(self):
        self.path.write_text(json.dumps(self.data, indent=2))

    def remember(self, name, x, y, z, room=None, description=None, yaw=None, obj=None):
        """yaw: heading to face on arrival (rad). obj: [x, y, z] of an object this place is for."""
        key = name.strip().lower()
        entry = {"x": round(x, 2), "y": round(y, 2), "z": round(z, 2)}
        if yaw is not None:
            entry["yaw"] = round(float(yaw), 3)
        if obj is not None:
            entry["object"] = [round(float(v), 2) for v in obj]
        if room:
            entry["room"] = room.strip().lower()
        if description:
            entry["description"] = description.strip()
        self.data[key] = entry
        self._save()
        return f"saved '{key}' at x={x:.2f} y={y:.2f} z={z:.2f}" + (f" ({entry['room']})" if room else "")

    def get(self, name):
        """By place name, else the first place whose room type matches."""
        key = name.strip().lower()
        if key in self.data:
            return self.data[key]
        for v in self.data.values():
            if v.get("room") == key:
                return v
        return None

    def next_spot_name(self):
        n = 1
        while f"spot_{n}" in self.data:
            n += 1
        return f"spot_{n}"

    def _line(self, k, v, details=False):
        s = f"{k}: x={v['x']} y={v['y']} z={v['z']}"
        if v.get("room"):
            s += f" [{v['room']}]"
        if v.get("object"):
            s += f" (in front of the object at x={v['object'][0]} y={v['object'][1]})"
        if details and v.get("description"):
            s += f" - {v['description']}"
        return s

    def describe(self):
        if not self.data:
            return "no places saved yet (use survey_house or remember_place)"
        return "; ".join(self._line(k, v) for k, v in sorted(self.data.items()))

    def search(self, query):
        """Places whose name, room or description contains any word of the query."""
        words = [w for w in query.lower().split() if len(w) > 2]
        hits = [self._line(k, v, details=True) for k, v in sorted(self.data.items())
                if any(w in f"{k} {v.get('room', '')} {v.get('description', '')}".lower() for w in words)]
        return "\n".join(hits) if hits else f"nothing found for '{query}'"
