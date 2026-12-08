"""The agent loop with a scripted fake LLM and fake tools: no ROS, no Ollama needed.
Run:  python -m pytest test/   (from the drone_agent package folder)"""

from drone_agent.agent import Agent, TOOLS
from drone_agent.places import Places


def scripted(replies):
    it = iter(replies)
    seen = []

    def chat(messages, tools):
        seen.append([m["role"] for m in messages])
        return next(it)
    return chat, seen


def test_tool_then_answer():
    calls = []
    tools = {"goto": lambda x, y, z=None: calls.append((x, y, z)) or "arrived (final distance 0.10 m)"}
    chat, seen = scripted([
        {"content": "", "tool_calls": [{"name": "goto", "arguments": {"x": 1.0, "y": 2.0}}]},
        {"content": "I flew to (1, 2).", "tool_calls": []},
    ])
    a = Agent(chat, tools, on_event=lambda *_: None)
    assert a.ask("fly to 1,2") == "I flew to (1, 2)."
    assert calls == [(1.0, 2.0, None)]
    assert seen[1][-1] == "tool"                     # the observation went back to the LLM
    assert a.messages[-2]["content"].startswith("arrived")


def test_bad_tool_and_bad_args_do_not_crash():
    chat, _ = scripted([
        {"content": "", "tool_calls": [{"name": "teleport", "arguments": {}},
                                        {"name": "goto", "arguments": {"x": 1}}]},
        {"content": "sorry", "tool_calls": []},
    ])
    a = Agent(chat, {"goto": lambda x, y, z=None: "arrived"}, on_event=lambda *_: None)
    assert a.ask("go") == "sorry"
    obs = [m["content"] for m in a.messages if m["role"] == "tool"]
    assert obs[0].startswith("error: unknown tool")
    assert obs[1].startswith("error: bad arguments")


def test_step_limit():
    chat = lambda m, t: {"content": "", "tool_calls": [{"name": "noop", "arguments": {}}]}
    a = Agent(chat, {"noop": lambda: "ok"}, max_steps=3, on_event=lambda *_: None)
    assert "too many steps" in a.ask("loop forever")


def test_places(tmp_path):
    p = Places(tmp_path / "places.json")
    p.remember("Kitchen ", 1.234, -2.0, 1.2)
    assert p.get("kitchen") == {"x": 1.23, "y": -2.0, "z": 1.2}
    assert "kitchen" in Places(tmp_path / "places.json").describe()   # persisted


def test_tool_schemas_have_names_and_params():
    names = [t["function"]["name"] for t in TOOLS]
    assert len(names) == len(set(names))
    for t in TOOLS:
        assert t["function"]["parameters"]["type"] == "object"


def test_places_room_lookup_and_search(tmp_path):
    p = Places(tmp_path / "places.json")
    p.remember("spot_1", 2, 3, 1.2, room="Kitchen", description="facing 0 deg: fridge, counter")
    assert p.get("kitchen")["x"] == 2                      # room type works like a name
    assert "spot_1" in p.search("where is the fridge")
    assert p.next_spot_name() == "spot_2"


def test_survey_skips_unreachable_and_saves_spots(tmp_path):
    from drone_agent.survey import survey, survey_points
    pts = survey_points(-9, 9, -5.2, 5.2, 3.5)
    assert len(pts) == 18 and all(-9 < x < 9 and -5.2 < y < 5.2 for x, y in pts)

    class FakeRobot:
        def __init__(self):
            self.visits = []

        def goto(self, x, y, z=None, yaw=None):
            self.visits.append((x, y, yaw))
            return "stuck: no progress" if (x, y) == pts[1] else "arrived (final distance 0.1 m)"

        def latest_image(self):
            return "img"

    describe = lambda img, q: "kitchen" if "room" in q else "a fridge and a table"
    places = Places(tmp_path / "p.json")
    out = survey(FakeRobot(), places, describe, max_points=3, on_event=lambda *_: None)
    assert "saved 2 spots" in out and str(pts[1][0]) in out
    assert places.get("spot_2")["room"] == "kitchen"
    assert "fridge" in places.search("fridge")


def test_survey_stops_at_target(tmp_path):
    from drone_agent.survey import survey

    class Robot:
        def __init__(self):
            self.n = 0

        def goto(self, x, y, z=None, yaw=None):
            if yaw is None:
                self.n += 1
            return "arrived (final distance 0.1 m)"

        def latest_image(self):
            return self.n                                   # the "image" is the point number

    def describe(img, q):
        if "room" in q:
            return "kitchen"
        if q.startswith("Is there"):
            return "no"
        return "a fridge and a counter" if img == 2 else "a sofa"

    r = Robot()
    out = survey(r, Places(tmp_path / "p.json"), describe, target="fridge", on_event=lambda *_: None)
    assert out.startswith("found fridge") and r.n == 2      # stopped at the second point


def test_text_tool_calls_are_parsed():
    from drone_agent.agent import parse_text_tool_calls
    names = {"goto", "get_state", "goto_place"}
    assert parse_text_tool_calls('/goto {"x": 1, "y": 0, "z": 1.2}', names) == \
        [{"name": "goto", "arguments": {"x": 1, "y": 0, "z": 1.2}}]
    assert parse_text_tool_calls("/get_state {}", names) == [{"name": "get_state", "arguments": {}}]
    assert parse_text_tool_calls('<tool_call>{"name": "goto_place", "arguments": {"name": "kitchen"}}'
                                 '</tool_call>', names) == [{"name": "goto_place", "arguments": {"name": "kitchen"}}]
    assert parse_text_tool_calls("The fridge is in the kitchen.", names) == []
    assert parse_text_tool_calls('/fly {"x": 1}', names) == []          # unknown tool name


def test_agent_runs_a_text_tool_call():
    from drone_agent.agent import Agent
    replies = iter([{"content": '/get_state {}', "tool_calls": []},
                    {"content": "I am at the origin.", "tool_calls": []}])
    ran = []
    agent = Agent(lambda m, t: next(replies), {"get_state": lambda: ran.append(1) or "x=0 y=0"},
                  on_event=lambda s: None)
    assert agent.ask("where are you") == "I am at the origin."
    assert ran == [1]
    assert agent.messages[2]["tool_calls"][0]["function"]["name"] == "get_state"   # stored as a real call


# ---------------------------------------------------------------- object localization
def test_localize_object_in_house_frame():
    import math
    import numpy as np
    from drone_agent import localize
    K = (320.0, 320.0, 320.0, 240.0)
    pose = (1.0, 2.0, 1.2, math.pi / 2)            # drone facing +y
    # object 3 m straight ahead of the camera, 0.2 m below its axis
    depth = np.zeros((480, 640), np.float32)
    v = 240 + 0.2 * 320 / 3.0
    depth[int(v) - 20:int(v) + 20, 300:340] = 3.0
    p = localize.object_in_camera(depth, (300, v - 20, 340, v + 20), *K)
    obj = localize.camera_to_house(p, *pose)
    # camera is 0.11 m ahead (+y here), 0.08 m left (-x here), 0.04 m up
    assert abs(obj[0] - (1.0 - 0.08)) < 0.03 and abs(obj[1] - (2.0 + 0.11 + 3.0)) < 0.03
    assert abs(obj[2] - (1.2 + 0.04 - 0.2)) < 0.03
    ax, ay, ayaw = localize.approach_point(obj, pose[0], pose[1], 1.0)
    assert abs(math.hypot(obj[0] - ax, obj[1] - ay) - 1.0) < 1e-6
    assert abs(ayaw - math.atan2(obj[1] - ay, obj[0] - ax)) < 1e-9


def test_parse_bbox_variants():
    from drone_agent.localize import parse_bbox
    assert parse_bbox('```json\n[{"bbox_2d": [10, 20, 110, 220], "label": "fridge"}]\n```', 640, 480) == (10, 20, 110, 220)
    assert parse_bbox('{"found": true, "bbox_2d": [700, 20, 600, 500]}', 640, 480) == (600, 20, 639, 479)
    assert parse_bbox('{"found": false}', 640, 480) is None
    assert parse_bbox("There is no fridge.", 640, 480) is None


def test_find_in_view_needs_verify_and_depth():
    import numpy as np
    from drone_agent import localize
    img = np.zeros((480, 640, 3), np.uint8)
    depth = np.full((480, 640), 2.0, np.float32)
    K, pose = (320.0, 320.0, 320.0, 240.0), (0.0, 0.0, 1.2, 0.0)
    box = '{"found": true, "bbox_2d": [280, 200, 360, 280]}'
    found, _ = localize.find_in_view("fridge", img, depth, K, pose, lambda i, q: box if "Locate" in q else "yes")
    assert found and abs(found["object"][0] - 2.11) < 0.05 and abs(found["approach"][0] - 1.11) < 0.05
    found, why = localize.find_in_view("fridge", img, depth, K, pose, lambda i, q: box if "Locate" in q else "no")
    assert found is None and "verify" in why
    found, why = localize.find_in_view("fridge", img, np.zeros_like(depth), K, pose,
                                       lambda i, q: box if "Locate" in q else "yes")
    assert found is None and "depth" in why


def test_agent_nudges_announced_action():
    from drone_agent.agent import Agent, promises_action
    assert promises_action("I'll survey the house now.")
    assert not promises_action("Let me know if you need anything.")
    assert not promises_action("Should I survey the house?")
    replies = iter([{"content": "I'll survey the house now.", "tool_calls": []},
                    {"content": "", "tool_calls": [{"name": "survey_house", "arguments": {}}]},
                    {"content": "Done.", "tool_calls": []}])
    ran = []
    agent = Agent(lambda m, t: next(replies), {"survey_house": lambda: ran.append(1) or "ok"},
                  on_event=lambda s: None)
    assert agent.ask("survey") == "Done." and ran == [1]


def test_explore_follows_frontiers_until_none(tmp_path):
    from types import SimpleNamespace
    from drone_agent.places import Places
    from drone_agent.survey import explore

    class R:
        def __init__(self):
            self.left = [[(1.0, 0.0), (5.0, 5.0)], [(5.0, 5.0)], []]   # frontier lists, map grows
            self.calls = []

        def frontiers(self):
            pts = self.left[0] if self.left else []
            fr = SimpleNamespace(xs=[p[0] for p in pts], ys=[p[1] for p in pts],
                                 distances=[1.0] * len(pts), summary=f"{len(pts)} frontiers")
            return fr

        def goto(self, x, y, z=None, yaw=None):
            self.calls.append((x, y, yaw))
            if yaw is None and self.left:
                self.left.pop(0)
            return "arrived (final distance 0.05 m)"

        def latest_image(self):
            return "img"

    r = R()
    describe = lambda img, q: "bedroom" if "room" in q else "a bed"
    out = explore(r, Places(tmp_path / "p.json"), describe, headings=2, on_event=lambda *_: None)
    assert "Visited 2 places" in out
    assert [c[:2] for c in r.calls if c[2] is None] == [(1.0, 0.0), (5.0, 5.0)]


def test_explore_without_node_returns_none(tmp_path):
    from drone_agent.places import Places
    from drone_agent.survey import explore

    class R:
        def frontiers(self):
            return None
    assert explore(R(), Places(tmp_path / "p.json"), lambda i, q: "", on_event=lambda *_: None) is None
