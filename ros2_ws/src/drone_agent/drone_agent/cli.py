"""Chat with the drone in the terminal.

    ros2 run drone_agent agent_cli --model qwen2.5:7b --vlm qwen2.5vl:7b

Type a request ("fly to the kitchen and tell me what you see"). Commands: /state, /stop, /estop,
/release, /places, /quit. Ctrl+C during a flight cancels it.
"""

import argparse
import math
from pathlib import Path

from .agent import Agent, ollama_chat_fn
from .places import Places
from . import vlm
from .survey import explore, survey
from . import localize


def build_tools(robot, places, vlm_model, host, on_event=print):
    def remember_place(name):
        s = robot.state()
        if s is None:
            return "error: no state available"
        return places.remember(name, s.x, s.y, s.z)

    def goto_place(name):
        p = places.get(name)
        if p is None:
            return f"unknown place '{name}'. Known: {places.describe()}"
        return robot.goto(p["x"], p["y"], p["z"], yaw=p.get("yaw"))

    def move_relative(forward=0.0, left=0.0, up=0.0, turn_deg=0.0):
        s = robot.state()
        if s is None:
            return "error: no state available"
        c, sn = math.cos(s.yaw), math.sin(s.yaw)
        x = s.x + c * float(forward) - sn * float(left)          # drone heading frame -> house frame
        y = s.y + sn * float(forward) + c * float(left)
        yaw = s.yaw + math.radians(float(turn_deg))
        return robot.goto(x, y, s.z + float(up), yaw=yaw)

    def describe_view(question):
        img = robot.latest_image()
        if img is None:
            return "error: no camera image received yet"
        return vlm.describe(img, question, model=vlm_model, host=host)

    ask = lambda img, q: vlm.ask(img, q, model=vlm_model, host=host)

    def find_here(target):
        """Locate `target` in the current view; save it as a place. Text result or None."""
        s = robot.state()
        img, depth, K = robot.snapshot()
        if s is None or img is None or K is None:
            return None
        found, why = localize.find_in_view(target, img, depth, K, (s.x, s.y, s.z, s.yaw), ask)
        on_event(f"    look for {target}: {why}")
        if not found:
            return None
        ax, ay, ayaw = found["approach"]
        places.remember(target, ax, ay, s.z, yaw=ayaw, obj=found["object"],
                        description=f"{target} seen from x={s.x:.2f} y={s.y:.2f}")
        return localize.describe_found(target, found)

    def find_object(name, headings=4):
        """Turn on the spot and look for `name` in every direction."""
        s = robot.state()
        if s is None:
            return "error: no state available"
        for h in range(int(headings)):
            yaw = s.yaw + 2 * math.pi * h / int(headings)
            if h:
                robot.goto(s.x, s.y, s.z, yaw=yaw)
            res = find_here(name)
            if res:
                return "found " + res
        return (f"{name} not visible from here (x={s.x:.2f} y={s.y:.2f}). "
                f"Try survey_house with target='{name}'.")

    def survey_house(target=None, spacing=3.5, z=1.2):
        describe_fn = lambda img, q: vlm.describe(img, q, model=vlm_model, host=host)
        # frontier exploration on the occupancy map; fixed grid of points if the explore node is off
        res = explore(robot, places, describe_fn, z=float(z), target=target or None,
                      on_event=on_event, find_fn=find_here)
        if res is not None:
            return res
        on_event("  (explore node not running: using a fixed grid of points)")
        return survey(robot, places, describe_fn, spacing=float(spacing), z=float(z),
                      target=target or None, on_event=on_event, find_fn=find_here)

    return {
        "get_state": robot.get_state,
        "survey_house": survey_house,
        "search_places": places.search,
        "goto": robot.goto,
        "goto_place": goto_place,
        "move_relative": move_relative,
        "find_object": find_object,
        "explored_status": robot.explored_status,
        "remember_place": remember_place,
        "list_places": places.describe,
        "look_around": robot.look_around,
        "describe_view": describe_view,
        "stop": robot.stop,
    }


def missing_models(names, host=None):
    """Models from `names` that Ollama does not have locally ([] if Ollama can't be asked)."""
    import ollama
    try:
        have = {m.model for m in (ollama.Client(host=host) if host else ollama.Client()).list().models}
    except Exception as e:                    # Ollama not running: chat() will say so later
        print(f"warning: could not list Ollama models: {e}")
        return []
    full = lambda n: n if ":" in n else n + ":latest"
    return [n for n in names if full(n) not in have]


def main():
    ap = argparse.ArgumentParser(description="LLM agent for the drone")
    ap.add_argument("--model", default="qwen2.5:7b", help="Ollama model with tool calling")
    ap.add_argument("--vlm", default="qwen2.5vl:7b", help="Ollama vision model for describe_view")
    ap.add_argument("--host", default=None, help="Ollama host, e.g. http://localhost:11434")
    ap.add_argument("--places", default="~/.drone_agent/places.json")
    args, _ = ap.parse_known_args()        # ignore --ros-args
    missing = missing_models([args.model, args.vlm], args.host)
    if missing:
        print("Ollama models not installed: " + ", ".join(missing))
        print("Install them first:  " + " && ".join(f"ollama pull {m}" for m in missing))
        return

    from .robot_tools import RobotTools     # imports rclpy: only here, so agent.py stays ROS-free
    robot = RobotTools()
    places = Places(args.places)
    agent = Agent(ollama_chat_fn(args.model, args.host), build_tools(robot, places, args.vlm, args.host),
                  log_dir=Path("~/.drone_agent/logs").expanduser())
    print(f"drone agent ({args.model}, vision {args.vlm}). /quit to exit.")
    try:
        while True:
            try:
                text = input("\nyou> ").strip()
            except EOFError:
                break
            if not text:
                continue
            if text == "/quit":
                break
            if text == "/state":
                print(robot.get_state())
                continue
            if text == "/stop":
                print(robot.stop())
                continue
            if text == "/estop":
                print(robot.estop(True))
                continue
            if text == "/release":
                print(robot.estop(False))
                continue
            if text == "/places":
                print(places.describe())
                continue
            try:
                print("drone>", agent.ask(text))
            except KeyboardInterrupt:
                try:
                    print("\ninterrupted:", robot.stop())
                except Exception as e:          # ROS already shut down: nothing left to stop
                    print(f"\ninterrupted ({e})")
    finally:
        robot.shutdown()


if __name__ == "__main__":
    main()
