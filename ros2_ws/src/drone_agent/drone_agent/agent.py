"""The agent loop: an LLM that answers by calling robot tools (ReAct style).

    user text -> LLM -> tool call? -> run the tool -> observation -> LLM -> ... -> final answer

No ROS in here. `chat_fn` talks to the LLM, `tools` maps tool names to Python functions, so the
loop can be tested with a fake LLM and fake tools (test/test_agent.py).
"""

import json
import re
import time
from pathlib import Path

SYSTEM_PROMPT = """You are the pilot of an indoor drone in a house. You act ONLY through the tools.
Coordinates are metres in the house frame: x forward/back, y left/right, z height above the floor.
The house spans roughly x -9.5..9.5 and y -5.7..5.7. Fly at z 1.2 unless asked otherwise (allowed 0.4..2.2).
Rules:
- If you do not know where you are, call get_state first.
- Use goto_place for saved places; it also accepts a room type ("kitchen"). list_places shows them all.
- If the house is unknown (no places yet, or the asked place is missing), run survey_house first:
  it visits the whole house and saves numbered spots with room guesses and what is visible there.
- To go to an object ("go near the fridge"): if list_places has a place with that name, goto_place it.
  Otherwise find_object(name) from where you are; if not visible, survey_house(target=name).
  Both save the object as a place; then call goto_place(name) to fly 1 m in front of it.
  A place saved by an older survey ("spot_N") is where the drone WAS, not where the object is.
- goto takes ABSOLUTE house coordinates. For moves relative to the drone ("1 m forward",
  "turn left", "go up a bit") use move_relative.
- explored_status tells how much of the house is mapped and where the unexplored areas are.
- Use remember_place to save the current spot under a name.
- After arriving somewhere new, use look_around and/or describe_view to see what is there.
- If a tool reports a failure (stuck, rejected, e-stop), say so and try a reasonable alternative or ask.
- Never claim you did or saw something that no tool result confirms.
- Do not announce actions ("I'll survey the house now"): call the tool in the same reply.
- Call tools only through the tool-calling interface. Never write a tool call as text
  (like "/goto {...}" or "goto(...)"): text does not move the drone.
- Keep answers short: what you did, what you saw, where you are now."""

TOOLS = [
    {"type": "function", "function": {
        "name": "get_state",
        "description": "Current position, heading, activity and whether the e-stop is on.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "goto",
        "description": "Fly to a position (metres, house frame). Blocks until arrived or failed.",
        "parameters": {"type": "object", "properties": {
            "x": {"type": "number"}, "y": {"type": "number"},
            "z": {"type": "number", "description": "height, default: keep current"}},
            "required": ["x", "y"]}}},
    {"type": "function", "function": {
        "name": "find_object",
        "description": "Turn on the spot and look for an object (e.g. 'fridge'). If seen, its position "
                       "is measured (vision box + depth) and saved as a place with that name, 1 m in "
                       "front of it: then goto_place(name) flies there, facing the object.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}},
                       "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "explored_status",
        "description": "How much of the house is mapped, and where the nearest unexplored areas are.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "move_relative",
        "description": "Move relative to the drone itself: metres forward/left/up and degrees to turn "
                       "(left = positive). Use this for requests like 'move 1 m forward' or 'turn around'.",
        "parameters": {"type": "object", "properties": {
            "forward": {"type": "number"}, "left": {"type": "number"}, "up": {"type": "number"},
            "turn_deg": {"type": "number"}}}}},
    {"type": "function", "function": {
        "name": "goto_place",
        "description": "Fly to a saved place by name ('spot_3', 'kitchen') or by room type.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}},
                       "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "remember_place",
        "description": "Save the drone's current position under a name (e.g. 'kitchen').",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}},
                       "required": ["name"]}}},
    {"type": "function", "function": {
        "name": "survey_house",
        "description": ("Explore the house: fly to the unexplored areas of the map one after another "
                        "(paths go through doors), look in several directions at each stop, describe "
                        "what is visible, guess the room type and save it as a numbered spot. Slow "
                        "(several minutes). Use when the house or a place is unknown."),
        "parameters": {"type": "object", "properties": {
            "target": {"type": "string", "description": ("object to look for, e.g. 'fridge': the "
                       "survey stops as soon as it is seen and the drone stays there facing it")},
            "spacing": {"type": "number", "description": "metres between points, default 3.5"},
            "z": {"type": "number", "description": "flight height, default 1.2"}}}}},
    {"type": "function", "function": {
        "name": "search_places",
        "description": "Search saved places by object, room or word (e.g. 'fridge', 'bedroom').",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "list_places",
        "description": "List all saved places with their coordinates.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "look_around",
        "description": "Turn 360 degrees on the spot so the cameras see everything around.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "describe_view",
        "description": "Ask a vision model a question about what the front camera sees right now.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}},
                       "required": ["question"]}}},
    {"type": "function", "function": {
        "name": "stop",
        "description": "Abort the current motion and hover in place.",
        "parameters": {"type": "object", "properties": {}}}},
]


def ollama_chat_fn(model, host=None):
    """Return chat_fn(messages, tools) -> {"content": str, "tool_calls": [{"name", "arguments"}]}."""
    import ollama
    client = ollama.Client(host=host) if host else ollama.Client()

    def chat(messages, tools):
        r = client.chat(model=model, messages=messages, tools=tools, options={"temperature": 0.2})
        calls = [{"name": c.function.name, "arguments": dict(c.function.arguments or {})}
                 for c in (r.message.tool_calls or [])]
        return {"content": r.message.content or "", "tool_calls": calls}
    return chat


def parse_text_tool_calls(text, names):
    """Tool calls that the LLM wrote as plain text instead of using the tool-calling interface.

    Small models (qwen2.5:7b) often fall into this after a tool error, and then keep doing it
    because their own earlier replies are in the history. Recognised forms:
        /goto {"x": 1, "y": 0}      goto({"x": 1})      goto {"x": 1}
        {"name": "goto", "arguments": {"x": 1}}         (also inside <tool_call> ... </tool_call>)
    Only names in `names` count, and the arguments must be a JSON object.
    """
    if not text or not names:
        return []
    dec = json.JSONDecoder()
    calls = []
    i = 0
    while (j := text.find("{", i)) != -1:                     # 1. {"name": ..., "arguments": ...}
        try:
            obj, end = dec.raw_decode(text, j)
        except ValueError:
            i = j + 1
            continue
        if isinstance(obj, dict) and obj.get("name") in names and isinstance(obj.get("arguments", {}), dict):
            calls.append({"name": obj["name"], "arguments": obj.get("arguments", {})})
        i = end
    if calls:
        return calls
    pattern = r"/?\b(%s)\b\s*\(?\s*(?=\{)" % "|".join(re.escape(n) for n in names)
    for m in re.finditer(pattern, text):                      # 2. name {...} / name({...})
        try:
            obj, _ = dec.raw_decode(text, m.end())
        except ValueError:
            continue
        if isinstance(obj, dict):
            calls.append({"name": m.group(1), "arguments": obj})
    return calls


_PROMISE = re.compile(r"\b(i'll|i will|let's|i am going to|i'm going to)\b|\blet me (?!know)", re.I)


def promises_action(text):
    """The reply announces an action instead of doing it (and is not a question to the user)."""
    return bool(text) and bool(_PROMISE.search(text)) and not text.rstrip().endswith("?")


class Agent:
    def __init__(self, chat_fn, tools, max_steps=12, log_dir=None, on_event=print):
        self.chat_fn = chat_fn
        self.tools = tools                     # name -> function(**arguments) -> str
        self.max_steps = max_steps
        self.on_event = on_event               # where the trace goes (print, a GUI, a logger)
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.log = None
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            self.log = Path(log_dir) / time.strftime("agent_%Y%m%d_%H%M%S.jsonl")

    def _write_log(self, entry):
        if self.log:
            with open(self.log, "a") as f:
                f.write(json.dumps(entry) + "\n")

    def run_tool(self, name, args):
        fn = self.tools.get(name)
        if fn is None:
            return f"error: unknown tool '{name}'"
        try:
            return str(fn(**args))
        except TypeError as e:                 # wrong / missing arguments from the LLM
            return f"error: bad arguments for {name}: {e}"
        except Exception as e:                 # a tool must never crash the loop
            return f"error: {name} failed: {type(e).__name__}: {e}"

    def ask(self, user_text):
        """One user request: loop until the LLM answers without calling a tool."""
        self.messages.append({"role": "user", "content": user_text})
        self._write_log({"t": time.time(), "user": user_text})
        nudges = 0
        for _ in range(self.max_steps):
            reply = self.chat_fn(self.messages, TOOLS)
            if not reply["tool_calls"]:
                parsed = parse_text_tool_calls(reply["content"], set(self.tools))
                if parsed:
                    self.on_event("  (tool call was written as text: running it)")
                    # stored as a real tool call, so the history shows the model the right format
                    reply = {"content": "", "tool_calls": parsed}
                elif promises_action(reply["content"]) and nudges < 1:
                    # "I'll survey the house now." without a tool call: nothing would happen.
                    nudges += 1
                    self.on_event("  (said it would act but called no tool: asking it to act)")
                    self.messages.append({"role": "assistant", "content": reply["content"]})
                    self.messages.append({"role": "user", "content":
                                          "You said you would do something but called no tool. "
                                          "Call the tool now, or say clearly that you will not."})
                    continue
            self.messages.append({
                "role": "assistant", "content": reply["content"],
                "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                               for c in reply["tool_calls"]]})
            if not reply["tool_calls"]:
                self._write_log({"t": time.time(), "answer": reply["content"]})
                return reply["content"]
            for call in reply["tool_calls"]:
                self.on_event(f"  → {call['name']}({json.dumps(call['arguments'])})")
                obs = self.run_tool(call["name"], call["arguments"])
                self.on_event(f"  ← {obs}")
                self._write_log({"t": time.time(), "tool": call["name"], "args": call["arguments"],
                                 "observation": obs})
                self.messages.append({"role": "tool", "content": obs, "tool_name": call["name"]})
        return "(stopped: too many steps without a final answer)"
