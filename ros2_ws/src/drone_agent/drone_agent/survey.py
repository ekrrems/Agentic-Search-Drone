"""survey_house: explore the house and write down what is where.

Two ways to choose where to go:
  explore()  frontier exploration (drone_explore running): fly to the best unexplored edge of the
             occupancy map (big and close first, A* path through doors), look around, repeat until
             nothing reachable is unexplored. Goals come from the map, not from a fixed list.
  survey()   fallback without the explore node: an even grid of points over the house bounds.

At every stop the drone turns to a few headings, asks the vision model what it sees, guesses the
room type, and saves the stop as "spot_N" with that description. Afterwards the agent can search the
notes ("where was the fridge?") and fly back with goto_place("spot_N") or goto_place("kitchen").
With a target ("apple") the search stops as soon as it is found.
"""

import math

ROOM_QUESTION = ("Which kind of room is this? Answer with one or two words, e.g. kitchen, bedroom, "
                 "living room, bathroom, hallway, dining room, office, garage, other.")
VIEW_QUESTION = "List the main objects and furniture you can see, in one short sentence."


def _sees(describe_fn, img, view, target):
    """Cheap check first (is the word in the description?), then ask the vision model directly."""
    if target.lower() in view.lower():
        return True
    ans = describe_fn(img, f"Is there a {target} in this image? Answer only yes or no.")
    return ans.strip().lower().startswith("yes")


def _look_here(robot, places, describe_fn, x, y, z, headings, target, find_fn, label, on_event):
    """Turn to `headings` directions at (x, y, z), describe each view, look for the target.
    Returns ("found", text) if the target was found, else ("saved", "spot_N (x, y) [room]")."""
    views, room = [], None
    for h in range(headings):
        yaw = 2 * math.pi * h / headings
        robot.goto(x, y, z, yaw=yaw)                 # turn on the spot
        img = robot.latest_image()
        if img is None:
            continue
        view = describe_fn(img, VIEW_QUESTION)
        views.append(f"facing {round(math.degrees(yaw))} deg: {view}")
        if room is None:
            room = describe_fn(img, ROOM_QUESTION).strip(" .").lower()[:30]
        if target and find_fn is not None:
            found = find_fn(target)
            if found:
                name = places.next_spot_name()
                places.remember(name, x, y, z, room=room, description="; ".join(views))
                on_event(f"  {label}: {target} found from {name}")
                return "found", found
        elif target and _sees(describe_fn, img, view, target):
            name = places.next_spot_name()
            places.remember(name, x, y, z, room=room, description="; ".join(views))
            on_event(f"  {label}: {target} found at {name}, facing {round(math.degrees(yaw))} deg")
            return "found", (f"{target}: it is visible from {name} (x={x}, y={y}, z={z}) facing "
                             f"{round(math.degrees(yaw))} deg [{room}]. The drone is there now, facing it.")
    name = places.next_spot_name()
    places.remember(name, x, y, z, room=room, description="; ".join(views))
    on_event(f"  {label}: {name} [{room}]")
    return "saved", f"{name} ({x}, {y}) [{room}]"


def _near(p, pts, r):
    return any(math.hypot(p[0] - q[0], p[1] - q[1]) < r for q in pts)


def explore(robot, places, describe_fn, z=1.2, headings=4, max_stops=25, target=None, on_event=print,
            find_fn=None):
    """Frontier exploration. robot.frontiers() -> None (no explore node) or an object with xs, ys,
    distances, summary (best first). Returns None if frontiers are not available (use survey())."""
    first = robot.frontiers()
    if first is None:
        return None
    on_event(f"  explore: {first.summary}")
    saved, failed, stops, areas = [], [], [], []
    for k in range(1, max_stops + 1):
        fr = first if k == 1 else robot.frontiers()
        if fr is None:
            break
        # Every stop already looked all around: edges within 1.5 m of a stop could not be seen into
        # from there (under furniture, through glass), so going back next to it would not help.
        goals = [(round(x, 2), round(y, 2)) for x, y in zip(fr.xs, fr.ys)
                 if not _near((x, y), failed, 0.7) and not _near((x, y), stops, 1.5)]
        if not goals:
            break
        area = getattr(fr, "free_area", None)
        if area is not None:
            areas.append(area)
            if len(areas) >= 6 and areas[-1] - areas[-6] < 1.5:
                on_event("  explore: the last 5 stops added almost nothing new: map complete")
                break
        x, y = goals[0]
        res = robot.goto(x, y, z)
        if not res.startswith("arrived"):
            on_event(f"  explore {k}: ({x}, {y}) not reached, {res}")
            failed.append((x, y))
            continue
        stops.append((x, y))
        kind, text = _look_here(robot, places, describe_fn, x, y, z, headings, target, find_fn,
                                f"explore {k} ({x}, {y})", on_event)
        if kind == "found":
            return f"found {text} Search stopped early; saved {len(saved) + 1} spots."
        saved.append(text)
    end = robot.frontiers()
    status = end.summary if end is not None else ""
    head = f"{target} not found. " if target else "exploration done. "
    return (f"{head}Visited {len(stops)} places, saved {len(saved)} spots: {', '.join(saved) or 'none'}. "
            f"Could not reach {len(failed)} goals. Map: {status}. Use search_places or list_places for details.")


def survey_points(x_min, x_max, y_min, y_max, spacing):
    """Points spread evenly over the bounds (cell centres, at most `spacing` apart),
    in snake order: row by row, alternating direction, so the drone never flies back across."""
    nx = max(1, math.ceil((x_max - x_min) / spacing))
    ny = max(1, math.ceil((y_max - y_min) / spacing))
    xs = [x_min + (i + 0.5) * (x_max - x_min) / nx for i in range(nx)]
    ys = [y_min + (j + 0.5) * (y_max - y_min) / ny for j in range(ny)]
    pts = []
    for j, y in enumerate(ys):
        row = xs if j % 2 == 0 else list(reversed(xs))
        pts += [(round(x, 2), round(y, 2)) for x in row]
    return pts


def survey(robot, places, describe_fn, bounds=(-9.0, 9.0, -5.2, 5.2), spacing=3.5, z=1.2,
           headings=4, max_points=30, target=None, on_event=print, find_fn=None):
    """robot: goto(x, y, z, yaw) -> str, latest_image() -> image or None.
    describe_fn(image, question) -> str (the vision model).
    target: e.g. "fridge". The survey stops as soon as the target is seen and leaves the drone
    there, facing it. Without a target it visits every point.
    find_fn(target) -> str or None: locates the target in the current view (bbox + depth) and saves
    it as a place; None if not seen. Without it, a yes/no question to the vision model is used."""
    pts = survey_points(*bounds, spacing)[:max_points]
    on_event(f"  survey: {len(pts)} points, {headings} headings each")
    saved, skipped = [], []
    for i, (x, y) in enumerate(pts, 1):
        res = robot.goto(x, y, z)
        if not res.startswith("arrived"):
            on_event(f"  survey {i}/{len(pts)} ({x}, {y}): skipped, {res}")
            skipped.append(f"({x}, {y})")
            continue
        kind, text = _look_here(robot, places, describe_fn, x, y, z, headings, target, find_fn,
                                f"survey {i}/{len(pts)}", on_event)
        if kind == "found":
            return f"found {text} Survey stopped early; saved {len(saved) + 1} spots."
        saved.append(text)
    if target:
        return (f"{target} not seen anywhere. Saved {len(saved)} spots: {', '.join(saved) or 'none'}. "
                f"Unreachable: {', '.join(skipped) or 'none'}.")
    return (f"survey done: saved {len(saved)} spots: {', '.join(saved) or 'none'}. "
            f"Unreachable: {', '.join(skipped) or 'none'}. Use search_places or list_places for details.")
