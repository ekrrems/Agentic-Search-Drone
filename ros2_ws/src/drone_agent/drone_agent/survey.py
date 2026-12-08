"""survey_house: visit a grid of points over the whole house and write down what is where.

No room names are needed beforehand. At every reachable point the drone turns to a few headings,
asks the vision model what it sees, guesses the room type, and saves the point as "spot_N" with
that description. Afterwards the agent can search the notes ("where was the fridge?") and fly
back with goto_place("spot_N") or goto_place("kitchen").

Flights are straight lines (no path planner yet), so points behind walls may end "stuck":
they are skipped and reported.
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
                    on_event(f"  survey {i}/{len(pts)}: {target} found from {name}")
                    return f"found {found} Survey stopped early; saved {len(saved) + 1} spots."
                continue
            if target and _sees(describe_fn, img, view, target):
                name = places.next_spot_name()
                places.remember(name, x, y, z, room=room, description="; ".join(views))
                on_event(f"  survey {i}/{len(pts)}: {target} found at {name}, facing {round(math.degrees(yaw))} deg")
                return (f"found {target}: it is visible from {name} (x={x}, y={y}, z={z}) facing "
                        f"{round(math.degrees(yaw))} deg [{room}]. The drone is there now, facing it. "
                        f"Survey stopped early; saved {len(saved) + 1} spots.")
        name = places.next_spot_name()
        places.remember(name, x, y, z, room=room, description="; ".join(views))
        saved.append(f"{name} ({x}, {y}) [{room}]")
        on_event(f"  survey {i}/{len(pts)}: {name} [{room}]")
    if target:
        return (f"{target} not seen anywhere. Saved {len(saved)} spots: {', '.join(saved) or 'none'}. "
                f"Unreachable: {', '.join(skipped) or 'none'}.")
    return (f"survey done: saved {len(saved)} spots: {', '.join(saved) or 'none'}. "
            f"Unreachable: {', '.join(skipped) or 'none'}. Use search_places or list_places for details.")
