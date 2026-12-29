"""Offline player checks. No real model clients or credentials."""

import base64
import inspect
import json
import math
import os
import socket
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

import pytest

from botw.players import cli, llm
from botw.players.actions import PLAYER_SKILLS, player_skills
from botw.players.base import STOP, Decision, HostClient, run_session, validate_args
from botw.players.instructions import ARMS, DEBRIEF
from botw.players.llm import LLMPlayer
from botw.players.observation import PlayerObserver, _progress, describe, pouch_counts
from botw.record import load_run
from botw.skills import SKILLS
from botw.skills.scripted import RUNES
from botw.state import LANDMARKS, Event, LinkState, Progress, Snapshot, StepValue, Thing


OPUS, SONNET, HAIKU = "claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5"
SKILL_LIST = player_skills()
OBS = dict(game_seconds=0, decision=0, text="Here", screenshot="current", dialogue_shots=["a", "b"], shot="1.png")


def tool(action="wait", *, reason="watch", note="", **args):
    return NS(type="tool_use", name=action, input=dict(args, reason=reason, note=note))


def reply(*calls, stop="tool_use", text="reply", model=OPUS, usage=None, request_id="req-id"):
    return NS(content=[NS(type="thinking", thinking="thought"), NS(type="text", text=text), *calls],
              stop_reason=stop, model=model, usage=usage, _request_id=request_id)


def debrief():
    return reply(stop="end_turn", text="I watched the surroundings.")


class FakeClient:
    def __init__(self, *replies):
        self.responses = iter(replies)
        self.calls = []
        self.messages = NS(create=lambda **kw: self.create(False, kw))
        self.beta = NS(messages=NS(create=lambda **kw: self.create(True, kw)))

    def create(self, beta, params):
        self.calls.append((beta, params))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


# Some offline sandboxes forbid even creating an AF_INET socket. In that case
# substitute only the connection establishment, retaining the two processes,
# real socket I/O, fake game, JSON protocol and both CLIs.
class PairSocket(socket.socket):
    def __init__(self, fileno):
        super().__init__(socket.AF_UNIX, socket.SOCK_STREAM, 0, fileno=fileno)

    def sendall(self, data):
        # These sandboxes also filter sendto on local sockets. Use normal
        # file I/O on the inherited Unix descriptors.
        with open(self.fileno(), "wb", closefd=False) as stream:
            stream.write(data)


PAIR_HOST = """
import signal
import sys
from unittest.mock import MagicMock
from botw.players import host
from tests.test_player_llm import PairSocket
descriptors = iter(map(int, sys.argv[1].split(",")))
def accept():
    fd = next(descriptors, None)
    if fd is None:
        signal.pause()
    return PairSocket(fileno=fd), None
listener = MagicMock()
listener.getsockname.return_value = ('127.0.0.1', 0)
listener.accept.side_effect = accept
host.socket.create_server = MagicMock()
host.socket.create_server.return_value.__enter__.return_value = listener
raise SystemExit(host.main(sys.argv[2:]))
"""


@contextmanager
def fake_host(root, scene="skills", *, connections=1, terminate=False, **env):
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
    except PermissionError:
        pairs = [socket.socketpair() for _ in range(connections)]
        clients = [PairSocket(fileno=client.detach()) for client, _ in pairs]
        descriptors = tuple(server.fileno() for _, server in pairs)
        args = ["-c", PAIR_HOST, ",".join(map(str, descriptors))]
        connect = patch("socket.create_connection", side_effect=clients)
    else:
        args = ["-m", "botw.players.host"]
        descriptors = ()
        connect = nullcontext()
    command = [sys.executable, *args, "--start", scene, "--root", str(root),
               "--label", "fake player", "--fake", "--port", "0"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               env={**os.environ, **env}, pass_fds=descriptors)
    if descriptors:
        for _, server in pairs:
            server.close()
    try:
        first = process.stdout.readline().strip()
        assert first.startswith("Run folder "), first + process.stdout.read()
        folder = Path(first.removeprefix("Run folder "))
        ready = process.stdout.readline().strip()
        assert ready.startswith("HOST READY "), ready + process.stdout.read()
        with connect:
            yield f"127.0.0.1:{ready.split()[-1]}", folder
        if terminate:
            process.terminate()
        output, _ = process.communicate(timeout=10)
        assert process.returncode == 0, output
    finally:
        if descriptors:
            for client in clients:
                client.close()
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
        process.stdout.close()


def read(folder, name):
    return json.loads((folder / name).read_text())


def records(folder):
    return [json.loads(line) for line in (folder / "decisions.jsonl").read_text().splitlines()]


def check_image(data, media_type, path):
    png = path.read_bytes()
    assert png.startswith(b"\x89PNG")
    raw = base64.b64decode(data)
    try:
        from PIL import Image
    except ImportError:
        assert media_type == "image/png" and raw == png
    else:
        from io import BytesIO
        expected = BytesIO()
        with Image.open(path) as original, Image.open(BytesIO(raw)) as received:
            assert media_type == "image/jpeg" and received.format == "JPEG"
            assert received.size == original.size
            original.convert("RGB").save(expected, "JPEG", quality=85)
        assert raw == expected.getvalue()


@pytest.mark.parametrize("cls", SKILLS.values(), ids=list(SKILLS))
def test_strict_schema(cls):
    schema = json.loads(json.dumps(cls.schema, allow_nan=False))
    assert schema["type"] == "object" and schema["additionalProperties"] is False
    assert list(schema["properties"]) == schema["required"] == list(cls.arguments)
    for name, prop in schema["properties"].items():
        kinds = prop["type"] if isinstance(prop["type"], list) else [prop["type"]]
        assert kinds and len(kinds) == len(set(kinds))
        assert set(kinds) <= {"null", "number", "integer", "string", "boolean"}
        optional = inspect.signature(cls).parameters[name].default is not inspect.Parameter.empty
        assert ("null" in kinds) == optional
        if "enum" in prop:
            assert kinds == ["string"] and prop["enum"] == cls.arguments[name]
    assert not any(place in json.dumps(schema) for place in LANDMARKS)
    with pytest.raises(ValueError):
        validate_args(schema, {"invented": 10})


def test_session_and_research_log(tmp_path):
    usage = NS(input_tokens=200, output_tokens=60, cache_read_input_tokens=100, cache_creation_input_tokens=20)
    client = FakeClient(
        reply(tool(frames=25, note="Look again"), model=SONNET, usage=usage),
        reply(tool("look_around"), tool("stop_playing"), request_id="req-2"),
        reply(tool("eat", name=None, reason="hungry")),
        reply(tool("stop_playing", reason="finished", note="bye")), debrief())
    player = LLMPlayer(client, OPUS, "C", "high")
    with fake_host(tmp_path, "fight-start", BOTW_FAKE_DIALOGUE_AFTER_FRAMES="1",
                   BOTW_FAKE_RUNES="IsGet_Obj_Magnetglove") as (address, folder):
        summary = run_session(HostClient(address), player, game_seconds_cap=100)
    assert summary == read(folder, "session.json")
    assert summary["reason"] == "stop_playing" and summary["decisions"] == 4
    assert summary["game_seconds"] > 0 and summary["deaths"] == 0
    assert summary["calls"] == 5 and summary["cost"] == player.total_cost
    assert summary["input_tokens"] == 200 and summary["output_tokens"] == 60
    assert summary["cache_read_input_tokens"] == 100
    assert summary["game_seconds_per_decision"] == summary["game_seconds"] / 4
    assert summary["actions"] == dict(wait=1, look_around=1, eat=1, stop_playing=1)
    assert summary["failures"] == {"no food": 1}
    run = load_run(folder)
    meta = run["meta"]
    assert (meta["start"], meta["label"], meta["build"], meta["step"]) == ("fight-start", "fake player", "fake", 20)
    assert run["summary"]["decisions"] == 4
    assert run["summary"]["seconds"] == summary["game_seconds"]
    assert run["summary"]["variety"] == pytest.approx(1)
    assert (folder / "report.html").is_file()
    rows = records(folder)
    assert rows[-1] == {"debrief": "I watched the surroundings."}
    decisions = rows[:-1]
    assert [r["action"] for r in decisions] == ["wait", "look_around", "eat", "stop_playing"]
    assert [r["decision"] for r in decisions] == [1, 2, 3, 4]
    for i, row in enumerate(decisions):
        assert {"decision", "wall_time", "game_seconds", "state", "shot", "request_id", "model",
                "fallback", "stop_reason", "thinking", "reply_text", "action", "arguments", "reason",
                "note", "malformed", "malformed_reason", "retries", "usage", "cost", "total_cost",
                "model_seconds", "result", "attempts"} <= row.keys()
        assert row["thinking"] == "thought" and row["reply_text"] == "reply"
        assert row["via"] == "api" and row["effort"] == "high"
        assert row["retries"] == 0 and not row["malformed"]
        assert row["stop_reason"] == "tool_use" and row["model_seconds"] >= 0
        blocks = client.calls[i][1]["messages"][0]["content"]
        assert row["state"] in blocks[0]["text"]
        source = blocks[-1]["source"]
        check_image(source["data"], source["media_type"], folder / row["shot"])
        assert row["shot"] in (folder / "report.html").read_text()
    first, second, third, stop = decisions
    assert first["request_id"] == "req-id" and first["model"] == SONNET and first["fallback"]
    assert first["usage"] == vars(usage)
    assert first["cost"] == pytest.approx((400 + 600 + 10 + 50) / 1e6)
    assert stop["total_cost"] == first["cost"]
    assert first["arguments"] == {"frames": 25} and first["reason"] == "watch"
    assert first["note"] == "Look again" and first["result"]["success"]
    assert "In hand: Weapon_Lsword_032" in first["state"] and "1 × Weapon_Lsword_032" in first["state"]
    assert "Magnesis" in first["state"] and "Stamina 100%" in first["state"]
    assert second["request_id"] == "req-2" and not second["fallback"]
    assert len(second["attempts"][0]["tool_calls"]) == 2
    assert "Demo318_0" not in second["state"] and len(second["dialogue_shots"]) == 1
    content = client.calls[1][1]["messages"][0]["content"]
    assert "1. Look again" in content[0]["text"] and json.dumps(first["result"]) in content[0]["text"]
    assert "Dialogue" in content[1]["text"]
    source = content[2]["source"]
    check_image(source["data"], source["media_type"], folder / second["dialogue_shots"][0])
    assert third["arguments"] == {"name": None} and third["result"]["reason"] == "no food"
    assert stop["reason"] == "finished" and not stop["acted"]
    for _, params in client.calls:
        serialized = json.dumps(params)
        assert all(name not in serialized for name in LANDMARKS)
        assert all(s not in serialized.lower() for s in ("zelda", "breath of the wild", "botw", "fight-start"))
    assert len(client.calls) == 5
    last = client.calls[-1][1]
    assert "tools" not in last
    prompt = last["messages"][0]["content"][0]["text"]
    assert prompt.endswith(DEBRIEF) and "1. Look again" in prompt and "4. bye" in prompt
    assert "look_around" in prompt and "stop_playing" in prompt


@pytest.mark.parametrize("model,arm,enabled,beta", [
    (OPUS, "A", True, True), (SONNET, "B", True, True),
    (HAIKU, "C", True, False), (OPUS, "B", False, False), (SONNET, "A", False, False),
])
def test_fresh_request_shape(model, arm, enabled, beta):
    client = FakeClient(reply(tool(frames=1)), reply(tool(frames=2)))
    player = LLMPlayer(client, model, arm, "high", skills=SKILL_LIST, fallbacks=enabled)
    for i in (1, 2):
        assert player.decide(OBS, None).args == {"frames": i}
    assert client.calls[0] == client.calls[1]
    for used_beta, params in client.calls:
        assert used_beta == beta
        if beta:
            assert params["betas"] == ["server-side-fallback-2026-07-01"]
            assert params["fallbacks"] == "default"
        else:
            assert not {"betas", "fallbacks"} & params.keys()
        assert params["model"] == model and params["max_tokens"] == 16000
        assert params["thinking"] == dict(type="adaptive", display="summarized")
        assert params["output_config"] == {"effort": "high"}
        assert not {"temperature", "top_p", "top_k", "tool_choice"} & params.keys()
        system, = params["system"]
        assert system["type"] == "text" and system["cache_control"] == {"type": "ephemeral"}
        assert system["text"].endswith(ARMS[arm])
        assert all((instruction in system["text"]) == (key == arm)
                   for key, instruction in ARMS.items() if key != "A")
        tools = params["tools"]
        assert [t["name"] for t in tools] == [*PLAYER_SKILLS, "stop_playing"]
        for t in tools:
            assert t["strict"] is True
            schema = t["input_schema"]
            assert list(schema["properties"]) == schema["required"]
            assert schema["additionalProperties"] is False
            for key in ("reason", "note"):
                assert schema["properties"][key]["type"] == "string"
            if t["name"] != "stop_playing":
                skill = next(s for s in SKILL_LIST if s["name"] == t["name"])
                assert t["description"] == skill["description"]
                assert set(skill["schema"]["properties"]) == set(schema["properties"]) - {"reason", "note"}
        message, = params["messages"]
        assert message["role"] == "user"
        blocks = message["content"]
        assert [b["type"] for b in blocks] == ["text", "text", "image", "text", "image", "text", "image"]
        assert "Notebook" in blocks[0]["text"] and "History" in blocks[0]["text"]
        assert [b["source"]["data"] for b in blocks if b["type"] == "image"] == ["a", "b", "current"]
        assert blocks[-1] == dict(type="image", source=dict(type="base64", media_type="image/png", data="current"))


@pytest.mark.parametrize("bad,why", [
    (reply(), "No action"),
    (reply(stop="end_turn"), "end_turn"),
    (reply(tool("invented")), "Unknown action"),
    (reply(tool(frames="60")), "integer"),
    (reply(tool(frames=True)), "integer"),
    (reply(tool(frames=float("nan"))), "valid JSON"),
    (reply(tool(frames=20, unexpected="")), "Unexpected"),
    (reply(tool(frames=20, reason=None)), "string"),
    (reply(tool("use_rune", rune=123, target=None)), "string"),
    (reply(tool("fight")), "Missing"),
    (reply(NS(type="tool_use", name="wait", input=[])), "object"),
    (reply(tool("stop_playing"), stop="max_tokens"), "max_tokens"),
    (reply(tool("stop_playing"), stop="refusal"), "refusal"),
    (reply(tool("stop_playing"), stop="schema_enforcement_failed"), "schema_enforcement_failed"),
])
def test_malformed_is_reasked_once_then_logged_wait(tmp_path, bad, why):
    bad.usage = NS(input_tokens=1, output_tokens=2, cache_read_input_tokens=None)
    client = FakeClient(bad, bad, debrief())
    with fake_host(tmp_path) as (address, folder):
        player = LLMPlayer(client, OPUS, "A")
        summary = run_session(HostClient(address), player, game_seconds_cap=60, max_decisions=1)
    assert summary == dict(reason="max decisions", game_seconds=3, decisions=1, deaths=0,
                           calls=3, input_tokens=2, output_tokens=4, cache_read_input_tokens=0,
                           cost=88e-6, game_seconds_per_decision=3, actions={"wait": 1}, failures={})
    row, end = records(folder)
    assert row["action"] == "wait" and row["arguments"] == {"frames": 60}
    assert row["result"]["success"] and row["malformed"] and why in row["malformed_reason"]
    assert len(row["attempts"]) == 2 and row["retries"] == 1
    assert row["usage"] == dict(input_tokens=2, output_tokens=4, cache_creation_input_tokens=0, cache_read_input_tokens=0)
    assert row["cost"] == row["total_cost"] == pytest.approx(88e-6)
    assert end["debrief"] and len(client.calls) == 3
    before, after, _ = (params["messages"][0]["content"] for _, params in client.calls)
    assert after[0]["text"].splitlines()[:-1] == before[0]["text"].splitlines()
    assert why in after[0]["text"].splitlines()[-1] and before[1:] == after[1:]


def test_correction_keeps_the_first_attempt(tmp_path):
    client = FakeClient(reply(tool(frames="bad"), request_id="bad", text="try one"),
                        reply(tool(frames=6), request_id="ok", text="try two"), debrief())
    with fake_host(tmp_path) as (address, folder):
        summary = run_session(HostClient(address), LLMPlayer(client, OPUS, "B"),
                              game_seconds_cap=60, max_decisions=1)
    assert summary["game_seconds"] == 0.3
    row, _ = records(folder)
    assert not row["malformed"] and row["retries"] == 1
    first, second = row["attempts"]
    assert first["request_id"] == "bad" and first["reply_text"] == "try one"
    assert first["tool_calls"][0]["input"]["frames"] == "bad"
    assert second["request_id"] == "ok" and second["reply_text"] == "try two"


def api_errors():
    import anthropic
    response = NS(status_code=429, headers={"request-id": "rejected"}, request=object())
    return [anthropic.APIConnectionError(request=response.request),
            anthropic.RateLimitError("rate", response=response, body=None),
            anthropic.APIStatusError("status", response=response, body=None)]


def test_api_error_closes_without_debrief(tmp_path):
    client = FakeClient(*api_errors(), *api_errors())
    sleep = Mock()
    with fake_host(tmp_path) as (address, folder):
        summary = run_session(HostClient(address), LLMPlayer(client, OPUS, "A", sleep=sleep), game_seconds_cap=10)
    assert summary["reason"] == "api error" and summary["game_seconds"] == 0
    assert summary == read(folder, "session.json")
    assert summary["calls"] == 6 and summary["actions"] == {} and summary["failures"] == {"api error": 1}
    assert sleep.call_args_list == [call(30)] * 5
    assert len(client.calls) == 6 and all("tools" in params for _, params in client.calls)
    row, = records(folder)
    assert row["retries"] == 5 and row["result"]["reason"] == "api error"
    assert row["action"] is None and not row["acted"]
    assert [a["error"] for a in row["attempts"]] == ["APIConnectionError", "RateLimitError", "APIStatusError"] * 2
    assert row["attempts"][1]["request_id"] == "rejected"


def test_api_recovers(tmp_path):
    sleep = Mock()
    client = FakeClient(*api_errors(), reply(tool(frames=5)), debrief())
    with fake_host(tmp_path) as (address, folder):
        summary = run_session(HostClient(address), LLMPlayer(client, OPUS, "A", sleep=sleep),
                              game_seconds_cap=10, max_decisions=1)
    row, _ = records(folder)
    assert row["retries"] == 3 and not row["malformed"] and summary["game_seconds"] == 0.25
    assert sleep.call_args_list == [call(30)] * 3


def test_budget_charged_on_every_reply_including_rejection_and_debrief(tmp_path):
    usage = {"input_tokens": 1000000}
    client = FakeClient(reply(tool(frames=10), usage=usage), reply(stop="refusal", usage=usage),
                        reply(stop="end_turn", text="enough", usage=usage))
    with fake_host(tmp_path) as (address, folder):
        player = LLMPlayer(client, OPUS, "B", max_dollars=4)
        summary = run_session(HostClient(address), player, game_seconds_cap=100)
    assert summary == dict(reason="budget", decisions=2, game_seconds=0.5, deaths=0,
                           calls=3, input_tokens=3000000, output_tokens=0, cache_read_input_tokens=0,
                           cost=12, game_seconds_per_decision=0.25, actions={"wait": 1}, failures={"budget": 1})
    first, rejected, last = records(folder)
    assert first["total_cost"] == 4 and first["acted"]
    assert rejected["total_cost"] == 8 and not rejected["acted"] and rejected["stop_reason"] == "refusal"
    assert last["debrief"] == "enough" and player.total_cost == 12
    assert len(client.calls) == 3 and "tools" not in client.calls[-1][1]


def test_prices_unknown_and_haiku():
    with pytest.raises(ValueError, match="--price-in"):
        LLMPlayer(FakeClient(), "other", "A")
    with pytest.raises(ValueError, match="--price-out"):
        LLMPlayer(FakeClient(), "other", "A", price_in=1)
    usage = {k: 1000000 for k in llm.TOKENS}
    for model, options, cost in [(HAIKU, {}, 0.735), ("other", dict(price_in=1, price_out=2), 4.35)]:
        client = FakeClient(reply(tool("stop_playing"), usage=usage, model=model))
        player = LLMPlayer(client, model, "A", skills=SKILL_LIST, **options)
        player.decide(OBS, None)
        assert player.total_cost == pytest.approx(cost)
        assert not client.calls[0][0]


def test_game_time_cap_trims_the_last_action(tmp_path):
    client = FakeClient(reply(tool(frames=1000)), reply(tool(frames=1000)), debrief())
    with fake_host(tmp_path) as (address, folder):
        summary = run_session(HostClient(address), LLMPlayer(client, OPUS, "B"), game_seconds_cap=10.36)
    assert summary == dict(game_seconds=10.35, decisions=2, deaths=0, reason="game time cap",
                           calls=3, input_tokens=0, output_tokens=0, cache_read_input_tokens=0,
                           cost=0, game_seconds_per_decision=5.175, actions={"wait": 2}, failures={"budget": 2})
    first, last, end = records(folder)
    assert first["result"] == dict(success=False, info={}, reason="budget", game_seconds=10)
    assert last["result"]["game_seconds"] == 0.35
    assert end["debrief"] and sum(s["frames"] for s in load_run(folder)["steps"]) == 207


def test_protocol_invalid_requests_bad_skills_and_nulls(tmp_path):
    with fake_host(tmp_path) as (address, folder):
        host = HostClient(address)
        host.socket.sendall(b'invalid\n[]\n{"op":"nonsense"}\n')
        for _ in range(3):
            failure = json.loads(host.reader.readline())
            assert not failure["ok"] and failure["error"]
        hello = host.hello()
        assert hello["step"] == 20 and hello["run"] == folder.name and hello["skills"] == SKILL_LIST
        assert hello["notes"] == hello["history"] == [] and hello["last_result"] is None
        before = host.observe()
        assert before["decision"] == before["game_seconds"] == before["deaths"] == 0
        for name, args, why in [
            ("invented", {}, "bad skill"), ("wait", {"frames": -1}, "bad arguments"),
            ("go_to", {"x": 1}, "bad arguments"), ("dialogue", {"what": 1}, "bad arguments"),
            ("interact", {"target": None}, "bad arguments"), ("wait", {"frames": False}, "bad arguments")
        ]:
            response = host.act(name, args, seconds=3)
            assert not response["result"]["success"] and response["result"]["reason"] == why
            assert response["result"]["game_seconds"] == response["observation"]["game_seconds"] == 0
        args = dict(x=0, y=None, z=0, target=None, arrival=None, avoid_enemies=None)
        assert host.act("go_to", args)["result"]["success"]
        assert host.act("fight", {"target": None})["result"]["reason"] == "no weapon"
        assert host.act("eat", {})["result"]["reason"] == "no food"
        assert host.act("wait", {"frames": 3})["result"]["game_seconds"] == 0.15
        host.log({"custom": "任天堂"})
        summary = host.close("test")
    assert summary["decisions"] == 10 and read(folder, "session.json") == summary
    assert read(folder, "summary.json")["decisions"] == 10
    assert records(folder) == [{"custom": "任天堂"}]


@pytest.mark.parametrize("event_only", ["0", "1"])
def test_continues_after_death_and_records_frames(tmp_path, event_only):
    env = dict(BOTW_FAKE_DIE_AFTER_FRAMES="20", BOTW_FAKE_DEATH_EVENT_ONLY=event_only)
    with fake_host(tmp_path, **env) as (address, folder):
        host = HostClient(address)
        host.observe()
        response = host.act("wait", {"frames": 100})
        assert response["result"]["reason"] == "died"
        obs = response["observation"]
        assert "You died and the game continued from its last save." in obs["text"]
        assert "Demo006_0" not in obs["text"] and "Demo025_0" not in obs["text"]
        assert not obs["dead"] and obs["deaths"] == 1
        assert obs["game_seconds"] > response["result"]["game_seconds"]
        later = host.act("wait", {"frames": 2})["observation"]
        assert later["deaths"] == 1 and "You died" not in later["text"]
        summary = host.close("test")
    run = load_run(folder)
    assert run["summary"]["deaths"] == summary["deaths"] == 1
    assert any(s["skill"] == "continue" for s in run["steps"])
    assert sum(s["frames"] for s in run["steps"]) / 20 == summary["game_seconds"]


def test_exact_dialogue_cadence_survives_an_action_boundary(tmp_path):
    with fake_host(tmp_path, BOTW_FAKE_DIALOGUE_AFTER_FRAMES="1", BOTW_FAKE_BREAK_STAGE="dialogue") as (address, folder):
        host = HostClient(address)
        before = host.observe()
        wait = host.act("wait", {"frames": 500})
        assert wait["result"] == dict(success=False, reason="budget", game_seconds=10,
                                     info={"scene_still_running": True})
        first = wait["observation"]
        dialogue = host.act("dialogue", {}, 25)
        assert dialogue["result"]["reason"] == "still running"
        assert dialogue["result"]["info"]["events"] == ["Demo318_0"]
        last = dialogue["observation"]
        host.close("test")
    start = read(folder, "meta.json")["start_frame"]
    assert before["dialogue_shots"] == []
    for obs, expected in [(first, [16, 106, 196]), (last, [286, 376, 466, 556, 646])]:
        paths = [folder / path for path in obs["dialogue_files"]]
        assert [int(p.stem.rsplit("-", 1)[1]) - start for p in paths] == expected
        for data, path in zip(obs["dialogue_shots"], paths, strict=True):
            check_image(data, obs["media_type"], path)
    assert len(list((folder / "shots").glob("dialogue-*.png"))) == 8


def test_mock_file_cli_and_both_endpoints(tmp_path, capsys):
    path = tmp_path / "replies.jsonl"
    path.write_text("\n".join([
        '{"name":"wait","input":{"frames":10,"reason":"try","note":"test"}}',
        '{"content":[{"type":"tool_use","name":"stop_playing","input":{"reason":"done","note":""}}],'
        '"stop_reason":"tool_use","usage":{"input_tokens":10}}',
        '{"text":"Done."}',
    ]))
    with fake_host(tmp_path) as (address, folder):
        status = llm.main(["--host", address, "--model", HAIKU, "--arm", "C", "--hours", "0.1",
                           "--max-dollars", "2", "--no-fallbacks", "--mock", str(path)])
    assert status == 0
    output = json.loads(capsys.readouterr().out)
    assert output == read(folder, "session.json")
    assert output["cost"] == 1e-6 and output["reason"] == "stop_playing"
    wait, stop, after = records(folder)
    assert wait["action"] == "wait" and wait["note"] == "test"
    assert stop["action"] == "stop_playing" and after == {"debrief": "Done."}


def test_summary_counts_retries_debrief_and_failure_reasons_once(tmp_path, capsys):
    usage = dict(input_tokens=100, output_tokens=25, cache_read_input_tokens=50)
    client = FakeClient(*(reply(call, model=HAIKU, usage=usage) for call in (
        tool(frames="wrong"), tool(frames=500), tool("eat", name=None), tool("eat", name=None))),
        reply(stop="end_turn", text="Done.", model=HAIKU, usage=usage))
    with fake_host(tmp_path) as (address, folder), patch.object(llm, "MockClient", return_value=client):
        status = llm.main(["--host", address, "--model", HAIKU, "--arm", "C", "--mock", "mock",
                           "--max-decisions", "3"])
    assert status == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary == read(folder, "session.json")
    assert summary == dict(reason="max decisions", decisions=3, calls=5, deaths=0, game_seconds=10,
                           input_tokens=500, output_tokens=125, cache_read_input_tokens=250, cost=0.000115,
                           game_seconds_per_decision=10 / 3, actions={"wait": 1, "eat": 2},
                           failures={"budget": 1, "no food": 2})


def test_empty_session_summary(tmp_path, capsys):
    with fake_host(tmp_path) as (address, folder), patch.object(llm, "MockClient", return_value=FakeClient()):
        status = llm.main(["--host", address, "--model", HAIKU, "--arm", "C", "--mock", "mock", "--max-calls", "0"])
    assert status == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary == read(folder, "session.json")
    assert summary == dict(reason="max calls", decisions=0, calls=0, deaths=0, game_seconds=0,
                           input_tokens=0, output_tokens=0, cache_read_input_tokens=0, cost=0,
                           game_seconds_per_decision=0, actions={}, failures={})


def test_memory_windows_and_last_result():
    # Skip notes for alternating decisions. Some retained notes should
    # outlive their history lines.
    client = FakeClient(*(reply(tool(frames=i, note=f"idea {i}" if i % 2 else "  ")) for i in range(1, 101)))
    player = LLMPlayer(client, OPUS, "A", skills=SKILL_LIST)
    result = dict(success=False, reason="ended", info={"full": [1, 7]}, game_seconds=0.25)
    for n in range(1, 101):
        decision = player.decide(OBS, result)
        player.record(dict(decision=n, action=decision.skill, arguments=decision.args, note=decision.note,
                           game_seconds=n / 4, result=result))
    message, = client.calls[-1][1]["messages"]
    prompt = message["content"][0]["text"]
    notes, actions = prompt.split("\n\nHistory\n")
    assert notes.splitlines() == ["Notebook", *(f"{i}. idea {i}" for i in range(21, 100, 2))]
    lines = actions.split("\n\nLast action result")[0].splitlines()
    assert len(lines) == 60 and lines[0].startswith("40. 10s") and lines[-1].startswith("99. 24.75s")
    assert all("wait" in line and "frames" in line and "ended" in line for line in lines)
    assert json.dumps(result) in prompt and "thought" not in prompt


def test_player_without_model_can_stop(tmp_path):
    player = NS(decide=Mock(side_effect=[Decision("wait", {"frames": 2}, "rest", "quiet"), STOP]))
    with fake_host(tmp_path) as (address, folder):
        summary = run_session(HostClient(address), player, game_seconds_cap=5)
    first, last = records(folder)
    assert first["note"] == "quiet" and last["action"] == "stop_playing"
    assert summary == dict(reason="stop_playing", decisions=2, game_seconds=0.1, deaths=0,
                           calls=0, input_tokens=0, output_tokens=0, cache_read_input_tokens=0,
                           game_seconds_per_decision=0.05, actions={"wait": 1, "stop_playing": 1}, failures={})
    assert player.decide.call_args_list[0].args[1] is None
    assert player.decide.call_args_list[1].args[1] == first["result"]


def test_unexpected_error_still_closes_and_reports(tmp_path):
    with fake_host(tmp_path) as (address, folder):
        player = NS(decide=Mock(side_effect=RuntimeError("broken player")))
        summary = run_session(HostClient(address), player, game_seconds_cap=10)
    assert summary["reason"] == "error" and summary["error"] == "broken player"
    assert read(folder, "session.json")["reason"] == "error"
    assert (folder / "report.html").exists()


def test_describe_limits_visibility_and_orders_things():
    things = [Thing("enemy", f"Enemy_{i}", i, (-i, -0.5, -i), i, i + 1) for i in range(26, 0, -1)]
    things += [Thing("object", "Chest", 80, (0, 0, 0.4), 0.4)]
    snapshot = Snapshot(LinkState((1.24, 2.36, 4.56), 0, hour=11.5, life=7, max_life=12,
                                  stamina=500, mode="climb"), (1, 0, 0), things)
    pouch = {"items": [dict(category="materials", name="Apple", value=3, equipped=False),
                       dict(category="weapons", name="Stick", value=1500, equipped=True),
                       dict(category="weapons", name="Stick", value=1200, equipped=False)]}
    progress = Progress({"Paraglider": StepValue(True, True), "Cleared Ja Baij": StepValue(True, True),
                         "Stasis": StepValue(True, True, "IsGet_Obj_StopTimer")}, dict(shrines_cleared=1))
    events = [Event("cell", 1, 1), Event("damage", 2, 1, {"amount": 1}),
              Event("enemy_killed", 3, 1, dict(id=27, name="Foe", amount=2)),
              Event("progress", 4, 1, dict(step="Cleared Ja Baij"))]
    text = describe(snapshot, pouch, progress, 1000, events, False)
    assert text.count("(id ") == 26  # 25 things plus a kill
    assert text.index("Chest") < text.index("Enemy_1 ") < text.index("Enemy_24 ")
    assert "Enemy_25 " not in text and not any(place in text for place in LANDMARKS)
    for value in ("x 1.2, y 2.4, z 4.6", "1.75 of 3 hearts", "Stamina 50%", "climb", "11:30",
                  "3 × Apple", "In hand: Stick", "2 × Stick", "Stasis", "Shrines finished: 1", "Key items: Paraglider",
                  "0.4 S", "1.0 NW, height -0.5, life 2", "Lost 0.25 hearts", "Killed Foe", "new area"):
        assert value in text


def test_death_at_first_observe(tmp_path):
    from botw.fake_game import fake_config
    from botw.game import Game
    from botw.players.host import Session

    config = fake_config(tmp_path, extra_env=dict(BOTW_FAKE_SCENE="skills", BOTW_FAKE_DIE_AFTER_FRAMES="1"))
    with Game(config) as game:
        game.step(1)
        session = Session(game, tmp_path, {"label": "initial death", "step": config.step})
        session.start()
        assert game.data("autosave")["enabled"]
        obs = session.observe()
        assert obs["deaths"] == 1 and not obs["dead"] and "You died" in obs["text"]
        assert game.data("autosave")["enabled"]
        session.close("test")


def test_action_error_preserves_the_model_reply(tmp_path):
    client = FakeClient(reply(tool(frames=40), text="my reply"), debrief())
    with fake_host(tmp_path) as (address, folder):
        host = HostClient(address)
        with patch.object(host, "act", side_effect=RuntimeError("lost hold")):
            summary = run_session(host, LLMPlayer(client, OPUS, "A"), game_seconds_cap=10)
    row, end = records(folder)
    assert row["reply_text"] == "my reply" and row["result"]["info"]["error"] == "lost hold"
    assert summary["reason"] == "error" and summary["error"] == "lost hold"
    assert end["debrief"]


def test_earlier_api_success_then_failed_debrief(tmp_path):
    client = FakeClient(reply(tool("stop_playing")), *api_errors(), *api_errors())
    sleep = Mock()
    with fake_host(tmp_path) as (address, folder):
        summary = run_session(HostClient(address), LLMPlayer(client, OPUS, "A", sleep=sleep),
                              game_seconds_cap=10)
    row, = records(folder)
    assert row["action"] == "stop_playing" and summary["reason"] == "api error"
    assert summary["calls"] == 7 and summary["decisions"] == 1 and summary["failures"] == {}
    assert sleep.call_args_list == [call(30)] * 5


def test_listener_is_only_loopback(capsys):
    from botw.players.host import serve_players

    with patch("socket.create_server") as listen:
        listener = listen.return_value.__enter__.return_value
        listener.getsockname.return_value = ("127.0.0.1", 7911)
        serve_players(NS(closed=True), 7911)
        listen.assert_called_once_with(("127.0.0.1", 7911), backlog=1)
    assert capsys.readouterr().out == "HOST READY 7911\n"


@pytest.mark.parametrize("via", ["api", "claude-code", "codex"])
def test_new_player_has_no_spoilers(via):
    player = LLMPlayer(None, OPUS, "C", via=via, skills=SKILL_LIST)
    state = Snapshot(LinkState((0, 0, 0), 0), (0, 0, -1), (
        Thing("npc", "Npc_Zelda", 1, (0, 0, 1), 1),
        Thing("object", "Obj_Shrine", 2, (0, 0, 2), 2),
        Thing("other", "Link", 3, (0, 0, 3), 3),
    ))
    empty = Progress({"Paraglider": StepValue(True, False)}, {"shrines_cleared": 0})
    events = [Event("event_start", 0, 0, dict(name="Hyrule"))]
    sample = describe(state, {"items": []}, empty, 1000, events, False)
    assert sample.startswith("You are at x ")
    assert player.system[0]["text"].startswith("You control the character in a video game through the actions below.")
    content = json.dumps([player.system, player.tools, sample, getattr(player, "schema", {})]).casefold()
    for secret in ("Link", "Zelda", "Hyrule", "Breath of the Wild", "botw", *LANDMARKS,
                   *(name for name, flag in RUNES), "Remote Bomb", "Paraglider", "shrine"):
        assert secret.casefold() not in content


def test_progress_describes_only_obtained_items_and_clears():
    assert _progress(None) == ""
    assert _progress(Progress({}, {})) == ""
    steps = {"Paraglider": StepValue(False, True), "Stasis": StepValue(True, False, "IsGet_Obj_StopTimer")}
    assert _progress(Progress(steps, dict(shrines_cleared=0))) == ""
    steps["Magnesis"] = StepValue(True, True, "IsGet_Obj_Magnetglove")
    assert _progress(Progress(steps, {})) == "Runes: Magnesis"
    steps.update(Paraglider=StepValue(True, True), Stasis=StepValue(True, True, "IsGet_Obj_StopTimer"))
    expected = "Runes: Magnesis, Stasis\nKey items: Paraglider\nShrines finished: 2"
    assert _progress(Progress(steps, dict(shrines_cleared=2))) == expected
    steps.update({"Cleared Ja Baij": StepValue(True, True), "Cleared Oman Au": StepValue(True, True)})
    assert _progress(Progress(steps, {})) == expected
    text = describe(Snapshot(LinkState((1, 2, 3), 4), (1, 0, 0)), {"items": []}, Progress({}, {}), 1000,
                    [Event("progress", 4, 0, {"step": "Entered Oman Au"})], False)
    assert "Entered a shrine." in text and "Oman Au" not in text and "Shrines finished" not in text


def test_host_checks_nearby_ids_and_owned_runes_without_changing_scripted_schemas(tmp_path):
    with fake_host(tmp_path, BOTW_FAKE_RUNES="IsGet_Obj_Magnetglove") as (address, folder):
        host = HostClient(address)
        schemas = {s["name"]: s["schema"]["properties"] for s in host.hello()["skills"]}
        assert "Magnesis" in host.observe()["text"]
        for name in ("go_to", "interact", "use_rune"):
            assert "string" not in schemas[name]["target"]["type"]
            assert "string" in SKILLS[name].schema["properties"]["target"]["type"]
            args = {"rune": "Magnesis"} if name == "use_rune" else {}
            for target in ("Oman Au", "1", 100000):
                result = host.act(name, dict(args, target=target))["result"]
                assert result["reason"] == "bad arguments" and result["game_seconds"] == 0
        rune = schemas["use_rune"]["rune"]
        assert rune["type"] == "string" and "enum" not in rune
        assert "rune you own" in rune["description"] and "as listed in your state" in rune["description"]
        for name in ("Stasis", "made up"):
            result = host.act("use_rune", {"rune": name})["result"]
            assert result["reason"] == "bad arguments" and name not in json.dumps(result)
        assert host.act("use_rune", {"rune": "Magnesis"}, 20)["result"]["success"]
        assert host.act("go_to", {"target": 1, "arrival": 30})["result"]["success"]
        args = dict(target=1, x=300, y=100, z=200, arrival=30)
        assert host.act("go_to", args)["result"]["success"]
        host.close("test")


def test_player_action_reference_explains_failures_and_limits():
    descriptions = {s["name"]: s["description"] for s in SKILL_LIST}
    text = json.dumps(SKILL_LIST).lower()
    for term in ("actor", "ground rays", "yaw", "landmark"):
        assert term not in text
    for name, description in descriptions.items():
        if name == "dialogue":
            assert "60 game seconds" in description and "10 game seconds" not in description
            assert all(s in description for s in ("skip=true", "still running", "nothing to advance"))
            continue
        assert "10 game seconds" in description and "call it again" in description and "timeout" in description
    for name in ("go_to", "interact"):
        for reason in ("no target", "no route", "stuck", "hazard"):
            assert reason in descriptions[name]
    for name, reasons in {
        "look_around": ["turn failed", "view changed"],
        "fight": ["no weapon", "equip failed", "enemy missing", "low life", "each hit"],
        "equip": ["no weapon", "equip failed"],
        "interact": ["out of reach", "no interaction", "held by someone else"],
        "eat": ["no food", "menu unavailable", "item unchanged"],
        "use_rune": ["no such rune", "no target", "rune did not activate", "aim failed"],
    }.items():
        assert all(reason in descriptions[name] for reason in reasons)


@pytest.mark.parametrize("facing,camera,expected", [
    (40, 5, "Facing NE (40°). Camera looks N (5°)."),
    (180, 270, "Facing S (180°). Camera looks W (270°)."),
    (359.9, 90, "Facing N (0°). Camera looks E (90°)."),
])
def test_facing_and_camera_use_clockwise_compass_degrees(facing, camera, expected):
    x, z = math.sin(math.radians(facing)), -math.cos(math.radians(facing))
    view = math.sin(math.radians(camera)), 0.4, -math.cos(math.radians(camera))
    snapshot = Snapshot(LinkState((0, 1, 0), 1, facing=(x, z)), view)
    assert expected in describe(snapshot, {"items": []}, None, 1000, [], False)
    system = LLMPlayer(None, OPUS, "B", skills=SKILL_LIST).system[0]["text"]
    assert "screenshot is the camera's view" in system and "clockwise from north" in system


def test_quarter_turn_photos_are_labelled_ordered_saved_and_sent_once(tmp_path):
    client = FakeClient(reply(tool("look_around")), reply(tool(frames=1)), reply(tool("stop_playing")), debrief())
    with fake_host(tmp_path) as (address, folder):
        summary = run_session(HostClient(address), LLMPlayer(client, OPUS, "A"), game_seconds_cap=30)
    assert summary["reason"] == "stop_playing"
    look, wait, stop, _ = records(folder)
    assert not look["view_shots"] and not stop["view_shots"]
    views = wait["view_shots"]
    assert views == look["captured_views"]
    assert [(v["direction"], v["degrees"]) for v in views] == [("E", 90), ("N", 0), ("W", 270), ("S", 180)]
    assert len(list((folder / "shots").glob("view-*.png"))) == 4
    blocks = client.calls[1][1]["messages"][0]["content"]
    assert "yaw" not in blocks[0]["text"] and "by_kind" not in blocks[0]["text"]
    for i, view in enumerate(views):
        assert "data" not in view and view["file"].startswith("shots/")
        assert blocks[2*i+1]["text"].startswith(f"View looking {view['direction']}")
        source = blocks[2*i+2]["source"]
        check_image(source["data"], source["media_type"], folder / view["file"])
    assert blocks[-2]["text"] == "Current screenshot" and len(blocks) == 11
    assert len(client.calls[2][1]["messages"][0]["content"]) == 3


def test_partial_look_around_keeps_only_finished_turns(tmp_path):
    with fake_host(tmp_path) as (address, folder):
        host = HostClient(address)
        reply = host.act("look_around", {}, seconds=0.4)
        assert reply["result"]["reason"] == "budget"
        views = reply["observation"]["view_shots"]
        assert [v["direction"] for v in views] == ["E", "N"]
        assert host.observe()["view_shots"] == views
        host.close("test")


CONTROLLER = dict(buttons=[], hold_frames=1, frames=1, stick=None, camera=None)


@pytest.mark.parametrize("seconds, durations", [(45, [45]), (90, [60, 30])])
def test_long_dialogue_and_six_scene_views(tmp_path, seconds, durations):
    with fake_host(tmp_path, BOTW_FAKE_DIALOGUE_AFTER_FRAMES="1",
                   BOTW_FAKE_SCENE_FRAMES=str(20 * seconds)) as (address, folder):
        host = HostClient(address)
        first = host.act("controls", CONTROLLER)["observation"]
        kept = set(first["dialogue_files"])
        start = read(folder, "meta.json")["start_frame"] + 1
        for i, duration in enumerate(durations):
            reply = host.act("dialogue", {})
            running = i + 1 < len(durations)
            assert reply["result"] == dict(success=not running, reason="still running" if running else "success",
                                           game_seconds=duration, info=dict(events=["Demo004_0"],
                                           scene_seconds=duration, scene_still_running=running, movie_skipped=False))
            obs = reply["observation"]
            assert ("Dialogue or a scene is playing." in obs["text"]) == running
            files = obs["dialogue_files"]
            kept.update(files)
            frames = [int(Path(f).stem.rsplit("-", 1)[1]) - start for f in files]
            samples = list(range(90, seconds * 20, 90))
            samples = [f for f in samples if i * 1200 < f <= (i + 1) * 1200]
            assert frames == [samples[round(j * (len(samples) - 1) / 5)] for j in range(6)]
            for data, path in zip(obs["dialogue_shots"], files, strict=True):
                check_image(data, obs["media_type"], folder / path)
        assert host.act("dialogue", {"skip": True})["result"] == dict(
            success=False, reason="nothing to advance", game_seconds=0,
            info=dict(events=[], scene_seconds=0, scene_still_running=False, movie_skipped=False))
        summary = host.close("test")
    assert summary["game_seconds"] == seconds + 0.05
    assert {str(p.relative_to(folder)) for p in (folder / "shots").glob("dialogue-*.png")} == kept
    rows = load_run(folder)["steps"]
    assert not any("press plus 3" in r["action"] for r in rows)


@pytest.mark.parametrize("skip", [False, True])
def test_skip_does_not_change_in_engine_a_presses(tmp_path, skip):
    with fake_host(tmp_path, BOTW_FAKE_DIALOGUE_AFTER_FRAMES="1", BOTW_FAKE_SCENE_FRAMES="240") as (address, folder):
        host = HostClient(address)
        host.act("controls", CONTROLLER)
        assert host.act("dialogue", {"skip": 1})["result"]["reason"] == "bad arguments"
        result = host.act("dialogue", {"skip": skip})["result"]
        assert result["success"] and not result["info"]["movie_skipped"]
        assert not result["info"]["scene_still_running"]
        assert result["info"]["scene_seconds"] == result["game_seconds"] == 12
        host.close("test")
    rows = [r for r in load_run(folder)["steps"] if r["skill"] == "dialogue"]
    assert all(r["action"] in ([], ["release all", "press a 3"]) for r in rows)
    taps = [r["game_frame"] - r["frames"] for r in rows if "press a 3" in r["action"]]
    assert [t - taps[0] for t in taps] == list(range(0, 240, 12))


@pytest.mark.parametrize("cap, expected", [(100, 45), (15.55, 15.5)])
def test_player_dialogue_budget_respects_remaining_session_time(tmp_path, cap, expected):
    client = FakeClient(reply(tool("controls", **CONTROLLER)), reply(tool("dialogue", skip=None)), debrief())
    with fake_host(tmp_path, BOTW_FAKE_DIALOGUE_AFTER_FRAMES="1", BOTW_FAKE_SCENE_FRAMES="900") as (address, folder):
        summary = run_session(HostClient(address), LLMPlayer(client, HAIKU, "A"), game_seconds_cap=cap,
                              decision_seconds=5, max_decisions=2)
    assert summary["game_seconds"] == expected + 0.05
    _, scene, _ = records(folder)
    assert scene["result"]["game_seconds"] == expected
    assert scene["result"]["reason"] == ("success" if expected == 45 else "still running")


def test_controls_schema_bounds_button_names_and_malformed_reask(tmp_path):
    from botw.fake_game import BUTTONS

    schema = next(s["schema"] for s in SKILL_LIST if s["name"] == "controls")
    assert schema["required"] == list(schema["properties"]) and schema["additionalProperties"] is False
    assert schema["properties"]["buttons"]["items"] == {"type": "string", "enum": sorted(BUTTONS)}
    assert not {"minimum", "maximum", "anyOf", "oneOf"} & set(json.dumps(schema).split('"'))
    validate_args(schema, CONTROLLER)
    with fake_host(tmp_path) as (address, folder):
        host = HostClient(address)
        for invalid in [dict(buttons="x"), dict(buttons=[False]), dict(buttons=["home"]),
                        dict(hold_frames=0), dict(hold_frames=61), dict(frames=True),
                        dict(frames=0), dict(frames=201), dict(stick="north"), dict(camera=False)]:
            result = host.act("controls", CONTROLLER | invalid)["result"]
            assert result["reason"] == "bad arguments" and not result["game_seconds"]
        assert host.act("controls", CONTROLLER)["result"]["success"]
        host.close("test")
    bad = reply(tool("controls", **dict(CONTROLLER, frames=201)))
    client = FakeClient(bad, reply(tool("controls", **CONTROLLER)))
    player = LLMPlayer(client, HAIKU, "A", skills=SKILL_LIST)
    assert player.decide(OBS, None).args == CONTROLLER and len(client.calls) == 2


def test_controls_compass_motion_button_hold_and_changes(tmp_path):
    with fake_host(tmp_path) as (address, folder):
        host = HostClient(address)
        args = dict(buttons=["x", "b"], hold_frames=3, stick=90, camera=0, frames=8)
        reply = host.act("controls", args)
        result = reply["result"]
        assert result["success"] and result["game_seconds"] == 0.4
        assert "Camera looks N (0°)" in reply["observation"]["text"]
        before, after = result["info"]["before"], result["info"]["after"]
        assert before["position"] == [0, 0, 0] and after["position"][0] > 0
        assert after["position"][2] == pytest.approx(0, abs=1e-6)
        assert before["life"] == after["life"] == 3
        assert (before["mode"], after["mode"]) == ("ground", "air")
        reverse = dict(CONTROLLER, stick=270, frames=200, hold_frames=60)
        result = host.act("controls", reverse, seconds=0.4)["result"]
        assert result["reason"] == "budget"
        assert result["info"]["after"]["position"][0] == pytest.approx(0, abs=1e-6)
        assert host.act("controls", dict(CONTROLLER, frames=200))["result"]["game_seconds"] == 10
        host.close("test")
    commands = [c for row in load_run(folder)["steps"] for c in row["action"]]
    assert commands.count("press x 3") == commands.count("press b 3") == 1
    assert any(c.startswith("look 180") for c in commands)


def test_controls_during_dialogue_do_not_auto_press_a(tmp_path):
    with fake_host(tmp_path, BOTW_FAKE_DIALOGUE_AFTER_FRAMES="1") as (address, folder):
        host = HostClient(address)
        result = host.act("controls", dict(CONTROLLER, frames=100))
        assert result["result"]["success"] and result["result"]["game_seconds"] == 5
        assert "Dialogue or a scene is playing." in result["observation"]["text"]
        assert host.act("controls", dict(CONTROLLER, buttons=["b"], frames=5))["result"]["success"]
        host.close("test")
    actions = [c for row in load_run(folder)["steps"] for c in row["action"]]
    assert actions == ["press b 1"]


def test_reconnect_retains_held_game_and_resumes_memory_from_log(tmp_path, capsys):
    class LostReply(HostClient):
        def _request(self, op, **fields):
            if op == "act":
                self._send(op, **fields)
                raise ConnectionResetError("Lost the reply")
            return super()._request(op, **fields)

    with fake_host(tmp_path, connections=2) as (address, folder):
        first = FakeClient(reply(tool(frames="wrong"), model=HAIKU),
                           reply(tool(frames=8, note="Stay here"), model=HAIKU, usage={"input_tokens": 1200000}))
        lost = run_session(LostReply(address), LLMPlayer(first, HAIKU, "B"), game_seconds_cap=100)
        assert lost["reason"] == "disconnected" and not (folder / "session.json").exists()
        client = FakeClient(reply(tool(frames=2, note="back")), debrief())
        with patch.object(llm, "MockClient", return_value=client):
            status = llm.main(["--host", address, "--arm", "B", "--model", HAIKU, "--resume",
                               "--mock", "mock", "--max-calls", "3"])
    result = json.loads(capsys.readouterr().out)
    assert status == 0 and result["decisions"] == 2 and result["reason"] == "max calls"
    assert result["cost"] == 0.12
    assert result == read(folder, "session.json")
    assert result["calls"] == 3 and result["input_tokens"] == 1200000 and result["actions"] == {"wait": 2}
    assert result["game_seconds"] == 0.5 and len(client.calls) == 1
    one, two = records(folder)
    assert one["decision"] == 1 and two["decision"] == 2 and two["game_seconds"] == 0.4
    assert one["retries"] == 1 and one["via"] == "api"
    text = client.calls[0][1]["messages"][0]["content"][0]["text"]
    assert "1. Stay here" in text and '1. 0s wait {"frames":8} success' in text
    assert json.dumps(one["result"]) in text and "State at 0.4 game seconds" in text
    assert read(folder, "session.json")["decisions"] == 2


def test_hello_restores_independent_windows_and_skips_nondecisions(tmp_path):
    with fake_host(tmp_path, connections=2) as (address, folder):
        host = HostClient(address)
        for i in range(1, 102):
            host.log(dict(decision=i, acted=False, action="wait", arguments={"frames": i},
                          game_seconds=i, note=f"idea {i}" if i % 2 else " ",
                          result=dict(success=True, reason=f"done {i}")))
        host.log({"custom": "ignored"})
        hello = host.hello()
        host.disconnect()
        second = HostClient(address)
        assert second.hello() == hello
        assert second.observe()["decision"] == 101
        second.close("test")
    assert len(hello["history"]) == 60 and hello["history"][0].startswith("42. ")
    assert hello["history"][-1].startswith("101. ")
    assert hello["notes"] == [f"{i}. idea {i}" for i in range(23, 102, 2)]
    assert hello["last_result"] == {"success": True, "reason": "done 101"}


def test_sigterm_finalizes_a_disconnected_session(tmp_path):
    with fake_host(tmp_path, terminate=True) as (address, folder):
        host = HostClient(address)
        host.act("wait", {"frames": 5})
        host.disconnect()
    assert read(folder, "session.json") == dict(reason="SIGTERM", decisions=1, game_seconds=0.25, deaths=0,
                                               calls=0, input_tokens=0, output_tokens=0, cache_read_input_tokens=0,
                                               game_seconds_per_decision=0.25, actions={"wait": 1}, failures={})
    assert (folder / "report.html").is_file()


@pytest.mark.parametrize("pillow", [True, False])
def test_optional_jpeg_on_wire_for_every_kind_of_screenshot(tmp_path, pillow):
    from botw.fake_game import _png
    from botw.players import host

    original = _png()
    image = Mock()
    image.open.return_value.__enter__ = Mock(return_value=image)
    image.open.return_value.__exit__ = Mock(return_value=False)
    jpeg = b"\xff\xd8fake\xff\xd9"
    image.convert.return_value.save.side_effect = lambda f, *args, **kwargs: f.write(jpeg)
    for filename in ("dialogue.png", "view.png", "current.png"):
        (tmp_path / filename).write_bytes(original)
    with patch.object(host, "Image", image if pillow else None):
        data = [host._image(tmp_path / name) for name in ("dialogue.png", "view.png", "current.png")]
    media = "image/jpeg" if pillow else "image/png"
    obs = dict(OBS, media_type=media, dialogue_shots=data[:1], screenshot=data[-1],
               view_shots=[dict(direction="NE", degrees=48, data=data[1])])
    client = FakeClient(reply(tool("stop_playing")))
    LLMPlayer(client, HAIKU, "A", skills=SKILL_LIST).decide(obs, None)
    blocks = client.calls[0][1]["messages"][0]["content"]
    sources = [b["source"] for b in blocks if b["type"] == "image"]
    assert [s["media_type"] for s in sources] == [media] * 3
    assert [base64.b64decode(s["data"]) for s in sources] == [jpeg if pillow else original] * 3
    assert all(p.read_bytes() == original for p in tmp_path.glob("*.png"))
    if pillow:
        image.convert.assert_called_with("RGB")
        assert image.convert.return_value.save.call_args.args[1] == "JPEG"
        assert image.convert.return_value.save.call_args.kwargs == {"quality": 85}


def test_longer_decision_interval_appears_in_tools_prompt_and_actual_game_time(tmp_path):
    client = FakeClient(reply(tool(frames=800)), debrief())
    with fake_host(tmp_path) as (address, folder), patch.object(llm, "MockClient", return_value=client):
        status = llm.main(["--host", address, "--arm", "B", "--model", SONNET, "--mock", "mock",
                           "--decision-seconds", "30", "--max-decisions", "1"])
    assert status == 0
    row, _ = records(folder)
    assert row["result"]["game_seconds"] == 30 and row["result"]["reason"] == "budget"
    assert row["via"] == "api" and row["effort"] == "low"
    params = client.calls[0][1]
    assert params["output_config"]["effort"] == "low"
    assert "30 game seconds" in params["system"][0]["text"]
    for t in params["tools"][:-1]:
        assert ("60 game seconds" if t["name"] == "dialogue" else "30 game seconds") in t["description"]
    assert "10 game seconds" not in json.dumps(params)


@pytest.mark.parametrize("arg,value", [("--decision-seconds", "nan"), ("--decision-seconds", "0"),
                                        ("--max-calls", "-1")])
def test_invalid_limits_rejected_before_connecting(arg, value):
    with pytest.raises(SystemExit):
        llm.main(["--via", "codex", "--host", "localhost:7911", "--arm", "A", arg, value])


def structured(action="wait", **args):
    choices = dict.fromkeys([*PLAYER_SKILLS, STOP.skill])
    choices[action] = args
    return dict(action=action, arguments=choices, reason="try this", note="remember")


def claude_proc(output=None, *, error=False, code=0, text="chosen", cost=1.25):
    result = dict(type="result", is_error=error, result=text, structured_output=output,
                  usage=dict(input_tokens=21, output_tokens=7, cache_read_input_tokens=4),
                  total_cost_usd=cost, duration_ms=1234)
    return NS(returncode=code, stdout='{"type":"system"}\n' + json.dumps(result) + "\n", stderr="")


def option(command, key):
    return command[command.index(key)+1]


def check_decision_schema(schema):
    assert "anyOf" not in json.dumps(schema) and "oneOf" not in json.dumps(schema)
    assert schema["type"] == "object"
    assert schema["required"] == ["action", "arguments", "reason", "note"]
    fields = schema["properties"]
    tools = [*PLAYER_SKILLS, STOP.skill]
    assert fields["action"] == dict(type="string", enum=tools)
    assert fields["note"]["type"] == fields["reason"]["type"] == "string"
    choices = fields["arguments"]
    assert choices["type"] == "object" and choices["required"] == tools
    for name, spec in choices["properties"].items():
        assert spec["type"] == ["object", "null"]
        expected = PLAYER_SKILLS[name].schema["required"] if name != STOP.skill else []
        assert spec["required"] == list(spec["properties"]) == expected
        assert spec["additionalProperties"] is False
    assert not schema["additionalProperties"] and not choices["additionalProperties"]
    assert "enum" not in choices["properties"]["use_rune"]["properties"]["rune"]


def test_claude_code_stream_and_instructions_match_api(monkeypatch):
    for key in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"):
        monkeypatch.setenv(key, "nested")
    client = FakeClient(reply(tool(frames=15)))
    obs = dict(OBS, media_type="image/jpeg", view_shots=[dict(direction="SW", degrees=225, data="turn")])
    LLMPlayer(client, OPUS, "A", skills=SKILL_LIST).decide(obs, None)
    api = client.calls[0][1]
    player = LLMPlayer(None, "custom-model", "A", via="claude-code", skills=SKILL_LIST)
    with patch.object(cli, "_run", return_value=claude_proc(structured(frames=15))) as run:
        decision = player.decide(obs, None)
    assert decision == Decision("wait", {"frames": 15}, "try this", "remember")
    run.assert_called_once()
    command, stdin = run.call_args.args
    assert command[:6] == ["claude", "-p", "--model", "custom-model", "--tools", ""]
    assert "--verbose" in command and option(command, "--effort") == "low"
    assert option(command, "--input-format") == option(command, "--output-format") == "stream-json"
    system = option(command, "--system-prompt")
    assert system == player.system[0]["text"] and system.startswith(api["system"][0]["text"])
    assert all(tool["description"] in system for tool in api["tools"])
    check_decision_schema(json.loads(option(command, "--json-schema")))
    assert len(stdin.splitlines()) == 1 and stdin.endswith("\n")
    assert json.loads(stdin) == {"type": "user", "message": api["messages"][0]}
    for key in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"):
        assert key not in run.call_args.kwargs["env"] and os.environ[key] == "nested"


def test_claude_code_cost_is_notional_and_max_calls_counts_corrections(tmp_path, capsys):
    bad = structured(frames=20)
    bad["arguments"]["wait"] = None
    with fake_host(tmp_path) as (address, folder), patch.object(
            cli, "_run", side_effect=[claude_proc(bad), claude_proc(structured(frames=20))]) as run:
        status = llm.main(["--via", "claude-code", "--model", "sonnet", "--arm", "C", "--host", address,
                           "--max-dollars", "0", "--max-calls", "2", "--effort", "high"])
    summary = json.loads(capsys.readouterr().out)
    assert status == 0 and summary["reason"] == "max calls" and run.call_count == 2
    assert summary == read(folder, "session.json")
    assert summary["calls"] == 2 and summary["input_tokens"] == 42 and summary["cache_read_input_tokens"] == 8
    assert "Previous reply was invalid" in run.call_args.args[1]
    row, = records(folder)
    assert row["via"] == "claude-code" and row["effort"] == "high" and row["model"] == "sonnet"
    assert row["action"] == "wait" and row["result"]["game_seconds"] == 1 and row["retries"] == 1
    assert row["cost"] == row["total_cost"] == summary["cost"] == 2.50
    assert row["cost_type"] == summary["cost_type"] == "notional"
    assert row["attempts"][0]["duration_ms"] == 1234 and row["attempts"][0]["malformed_reason"]
    assert row["model_seconds"] == pytest.approx(2.468)
    assert row["usage"]["input_tokens"] == 42 and row["usage"]["cache_read_input_tokens"] == 8


@pytest.mark.parametrize("message,reason,code", [
    ("Please retry. Not logged in", "not signed in", 1),
    ("Credit balance is too low to continue", "no credit", 0),
])
def test_claude_account_errors_stop_immediately_without_debrief(tmp_path, message, reason, code):
    sleep = Mock()
    proc = claude_proc(error=True, code=code, text=message, cost=0)
    with fake_host(tmp_path) as (address, folder), patch.object(cli, "_run", return_value=proc) as run:
        player = LLMPlayer(None, SONNET, "B", via="claude-code", sleep=sleep)
        summary = run_session(HostClient(address), player, game_seconds_cap=60)
    assert summary["reason"] == reason and summary["game_seconds"] == 0
    row, = records(folder)
    assert row["action"] is None and row["result"]["reason"] == reason and row["via"] == "claude-code"
    sleep.assert_not_called()
    run.assert_called_once()


CODEX_USAGE = dict(input_tokens=400, cached_input_tokens=200, output_tokens=60, reasoning_output_tokens=12)


def codex_proc(command, output, code=0):
    if output is not None:
        text = output if isinstance(output, str) else json.dumps(output)
        Path(option(command, "-o")).write_text(text)
    lines = [{"type": "thread.started", "thread_id": "thread-123"},
             {"type": "item.completed", "item": {"type": "agent_message", "text": "irrelevant"}},
             {"type": "turn.completed", "usage": CODEX_USAGE}]
    return NS(returncode=code, stdout="\n".join(map(json.dumps, lines))+"\n", stderr="")


@pytest.mark.parametrize("model", [None, "custom-gpt"])
def test_codex_exec_files_order_usage_and_cleanup(tmp_path, capsys, model):
    folders = []
    images = []

    def run(command, stdin, *, cwd):
        assert command[:7] == ["codex", "exec", "--ephemeral", "--skip-git-repo-check",
                               "--ignore-user-config", "-s", "read-only"]
        assert command[-2:] == ["--json", "-"]
        assert cwd.is_dir() and not list(cwd.iterdir()) and cwd not in folders
        folders.append(cwd)
        assert ("-m" in command) == bool(model)
        if model:
            assert option(command, "-m") == model
        config = [command[i+1] for i, key in enumerate(command) if key == "-c"]
        assert 'model_reasoning_effort="low"' in config
        assert config[0].startswith("model_instructions_file=")
        system = Path(json.loads(config[0].split("=", 1)[1])).read_text()
        assert system.startswith("You control the character") and "no route" in system
        assert "20 game seconds" in system and ARMS["B"] in system
        schema = json.loads(Path(option(command, "--output-schema")).read_text())
        check_decision_schema(schema)
        assert not Path(option(command, "-o")).exists()
        files = [Path(command[i+1]) for i, value in enumerate(command) if value == "-i"]
        assert len(files) == (1 if len(folders) == 1 else 5)
        assert all(p.suffix in (".jpg", ".png") and p.is_file() for p in files)
        assert "base64" not in stdin and "Notebook" in stdin
        if len(folders) == 2:
            labels = ["View looking E", "View looking N", "View looking W", "View looking S", "Current screenshot"]
            assert [stdin.index(label) for label in labels] == sorted(stdin.index(label) for label in labels)
            assert all(f"(image {i})" in stdin for i in range(1, 6))
        images.extend(files)
        action = structured("look_around") if len(folders) == 1 else structured("controls", **CONTROLLER)
        return codex_proc(command, action)

    with fake_host(tmp_path) as (address, folder), patch.object(cli, "_run", side_effect=run):
        args = ["--host", address, "--arm", "B", "--via", "codex", "--max-calls", "2", "--decision-seconds", "20"]
        status = llm.main(args + (["--model", model] if model else []))
    output = json.loads(capsys.readouterr().out)
    assert status == 0 and output["reason"] == "max calls" and "cost" not in output
    assert output == read(folder, "session.json")
    assert output["calls"] == 2 and output["input_tokens"] == 800 and output["output_tokens"] == 120
    assert output["cache_read_input_tokens"] == 400
    assert len(folders) == 2 and not any(p.exists() for p in folders + images)
    one, two = records(folder)
    assert one["action"] == "look_around" and two["arguments"] == CONTROLLER
    for row in (one, two):
        assert row["via"] == "codex" and row["effort"] == "low" and row["usage"] == CODEX_USAGE
        assert row["request_id"] == "thread-123" and row["model"] == (model or "codex default")
        assert not {"cost", "total_cost", "cost_type"} & row.keys()
        assert "cost" not in row["attempts"][0]


def test_codex_distinct_images_follow_prompt_order_with_dialogue_and_views():
    def encoded(text):
        return base64.b64encode(text.encode()).decode()

    obs = dict(OBS, screenshot=encoded("now"), dialogue_shots=[encoded("first"), encoded("second")],
               view_shots=[dict(direction="W", degrees=271, data=encoded("west"))], media_type="image/jpeg")

    def run(command, stdin, *, cwd):
        files = [Path(command[i+1]) for i, key in enumerate(command) if key == "-i"]
        assert all(p.suffix == ".jpg" for p in files)
        assert [p.read_text() for p in files] == ["first", "second", "west", "now"]
        assert stdin.index("Dialogue screenshot 2") < stdin.index("View looking W") < stdin.index("Current screenshot")
        return codex_proc(command, structured("stop_playing"))

    player = LLMPlayer(None, None, "A", via="codex", skills=SKILL_LIST)
    with patch.object(cli, "_run", side_effect=run):
        assert player.decide(obs, None).skill == "stop_playing"


@pytest.mark.parametrize("via", ["claude-code", "codex"])
def test_cli_malformed_selected_arguments_reasked_once_then_wait(tmp_path, via):
    invalid = structured("interact", target="Oman Au")

    def run(command, stdin, **kwargs):
        if via == "codex":
            return codex_proc(command, invalid)
        return claude_proc(invalid)

    with fake_host(tmp_path) as (address, folder), patch.object(cli, "_run", side_effect=run) as send:
        player = LLMPlayer(None, "other", "A", via=via, max_calls=2)
        summary = run_session(HostClient(address), player, game_seconds_cap=90)
    assert summary["reason"] == "max calls" and summary["game_seconds"] == 3
    assert send.call_count == 2 and "Previous reply was invalid" in send.call_args.args[1]
    row, = records(folder)
    assert row["malformed"] and "integer" in row["malformed_reason"] and row["retries"] == 1
    assert row["action"] == "wait" and row["arguments"] == {"frames": 60}


@pytest.mark.parametrize("via", ["claude-code", "codex"])
def test_cli_errors_use_same_retry_and_debrief_rules(tmp_path, via):
    sleep = Mock()
    calls = 0

    def run(command, stdin, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return codex_proc(command, None) if via == "codex" else claude_proc(error=True)
        if calls == 2:
            return codex_proc(command, structured(frames=1), 1) if via == "codex" else claude_proc(code=1)
        if calls == 3:
            output = structured("stop_playing")
        else:
            output = {"answer": "All done."}
            assert DEBRIEF in stdin
            if via == "codex":
                assert "-i" not in command
                assert json.loads(Path(option(command, "--output-schema")).read_text()) == cli.DEBRIEF_SCHEMA
            else:
                assert json.loads(option(command, "--json-schema")) == cli.DEBRIEF_SCHEMA
        return codex_proc(command, output) if via == "codex" else claude_proc(output)

    with fake_host(tmp_path) as (address, folder), patch.object(cli, "_run", side_effect=run):
        player = LLMPlayer(None, OPUS, "A", via=via, sleep=sleep)
        summary = run_session(HostClient(address), player, game_seconds_cap=10)
    row, end = records(folder)
    assert row["retries"] == 2 and row["action"] == "stop_playing" and end == {"debrief": "All done."}
    assert summary["reason"] == "stop_playing" and calls == 4 and sleep.call_args_list == [call(30)] * 2
    if via == "codex":
        assert row["usage"] == {k: v*3 for k, v in CODEX_USAGE.items()}


@pytest.mark.parametrize("via", ["claude-code", "codex"])
@pytest.mark.parametrize("limit,expected_calls,reason", [(None, 6, "api error"), (2, 2, "max calls"), (0, 0, "max calls")])
def test_cli_api_error_exhaustion_and_hard_call_limit(tmp_path, via, limit, expected_calls, reason):
    sleep = Mock()
    with fake_host(tmp_path) as (address, folder), patch.object(cli, "_run", side_effect=OSError("absent")) as run:
        player = LLMPlayer(None, "model", "A", via=via, sleep=sleep, max_calls=limit)
        summary = run_session(HostClient(address), player, game_seconds_cap=10)
    assert summary["reason"] == reason and summary["game_seconds"] == 0
    assert run.call_count == expected_calls and sleep.call_count == max(0, expected_calls-1)
    if expected_calls:
        row, = records(folder)
        assert row["action"] is None and not row["acted"] and row["via"] == via
        assert row["retries"] == expected_calls - 1 and row["result"]["reason"] == reason
    else:
        assert not records(folder)


def test_codex_invalid_json_is_corrected_without_api_retry():
    results = iter(["{broken", structured(frames=3)])

    def run(command, stdin, **kwargs):
        return codex_proc(command, next(results))

    player = LLMPlayer(None, None, "A", via="codex", sleep=Mock(), skills=SKILL_LIST)
    obs = dict(OBS, dialogue_shots=[], screenshot="YWJj")
    with patch.object(cli, "_run", side_effect=run) as send:
        assert player.decide(obs, None).args == {"frames": 3}
        assert send.call_count == 2 and "Previous reply was invalid" in send.call_args.args[1]
    player.sleep.assert_not_called()


def test_controls_cannot_leave_a_pause_menu_open(tmp_path):
    with fake_host(tmp_path) as (address, folder):
        host = HostClient(address)
        plus = host.act("controls", dict(CONTROLLER, buttons=["plus"], hold_frames=4, frames=200))
        assert "A menu is open" not in plus["observation"]["text"]
        assert "Camera looks" in plus["observation"]["text"]
        assert plus["result"]["game_seconds"] == 0
        host.close("test")
    rows = load_run(folder)["steps"]
    assert any(r["menu"] for r in rows) and not rows[-1]["menu"]
    assert any("press b 4" in r["action"] for r in rows)


def test_controls_keep_dialogue_capture_cadence(tmp_path):
    with fake_host(tmp_path, BOTW_FAKE_DIALOGUE_AFTER_FRAMES="1", BOTW_FAKE_BREAK_STAGE="dialogue") as (address, folder):
        host = HostClient(address)
        reply = host.act("controls", dict(CONTROLLER, frames=200))
        host.close("test")
    paths = [Path(p) for p in reply["observation"]["dialogue_files"]]
    start = read(folder, "meta.json")["start_frame"]
    assert [int(path.stem.rsplit("-", 1)[1]) - start for path in paths] == [16, 106, 196]


def test_observation_failure_cannot_duplicate_decision(tmp_path):
    from botw.fake_game import fake_config
    from botw.game import Game
    from botw.players.host import Session

    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_SCENE": "skills"})) as game:
        session = Session(game, tmp_path, {"label": "lost screenshot", "step": game.config.step})
        session.start()
        choice = dict(decision=1, action="wait", arguments={"frames": 2}, acted=True)
        with patch.object(session, "observe", side_effect=RuntimeError("screenshot failed")):
            with pytest.raises(RuntimeError, match="screenshot failed"):
                session.request(dict(op="act", skill="wait", args=choice["arguments"], record=choice))
        assert not records(session.folder)
        session.request(dict(op="log", record=dict(choice, result={"success": False, "reason": "error"})))
        assert len(records(session.folder)) == session.decisions == 1
        session.close("test")


def test_standalone_player_also_filters_scripted_tool_definitions():
    original = [dict(name=s.name, description=s.description, schema=s.schema) for s in SKILLS.values()]
    player = LLMPlayer(None, HAIKU, "A", skills=original)
    actual = {tool["name"]: tool for tool in player.tools}
    for tool in llm._tools(SKILL_LIST):
        if tool["name"] != "controls":
            assert actual[tool["name"]] == tool
    assert "enum" in SKILLS["use_rune"].schema["properties"]["rune"]


@pytest.fixture
def local_session(tmp_path):
    from botw.fake_game import fake_config
    from botw.game import Game
    from botw.players.host import Session

    with Game(fake_config(tmp_path, extra_env={"BOTW_FAKE_SCENE": "skills"})) as game:
        session = Session(game, tmp_path, {"step": game.config.step})
        session.start()
        try:
            yield session
        finally:
            session.close("test")


def test_id_must_be_on_the_visible_page_of_nearby_things(local_session):
    session = local_session
    things = [Thing("item", f"Item_{i}", i, (0, 0, i), i) for i in range(26, 0, -1)]
    things.append(Thing("armor", "Armor_Default_Extra_00", 47, (0, 0, 0), 0))
    session.snapshot.things = things
    text = session.observe()["text"]
    assert "(id 25)" in text and "(id 26)" not in text
    for skill in ("interact", "go_to", "use_rune"):
        args = dict(target=26)
        if skill == "use_rune":
            args.update(rune="Magnesis")
        result = session.act(skill, args, 10)
        assert result["reason"] == "bad arguments"
        assert "nearby" in result["info"]["error"]


def test_nearby_hides_body_and_markers_but_keeps_world_objects(local_session):
    markers = ("GameRomCamera", "GameROMPlayer", "EnvSeEmitPointBirdSubarctic", "Dm_Point",
               "AirWallHorse", "LinkTagAnd", "EventTagTalk", "AreaCave", "SoundTrigMusic",
               "FirstHighlandFog", "CaveLocator", "Link")
    hidden = [Thing("other", name, i, (0, 0, 6), 6) for i, name in enumerate(markers, 100)]
    hidden += [Thing("armor", "Armor_Default_Extra_00", 47, (0, 0, 0), 0),
               Thing("armor", "Armor_Test", 48, (0, 1.5, 0), 1.5),
               Thing("item", "Item_Conductor", 45, (0, 0, 3), 3)]
    snapshot = local_session.snapshot
    snapshot.things = hidden
    assert "Nothing nearby is visible." in describe(snapshot, {"items": []}, None, 1000, [], False)
    visible = [Thing("object", "Obj_DRStoneStand", 1, (0, 0, 1), 1),
               Thing("armor", "Armor_Test", 2, (0, 0, 1.51), 1.51),
               Thing("other", "TreasureBox", 3, (0, 0, 2), 2),
               Thing("object", "Obj_StartPointShutter", 4, (0, 0, 5), 5),
               Thing("object", "FldObj_Terminal_A_01", 5, (0, 0, 9), 9)]
    snapshot.things = hidden + visible
    obs = local_session.observe()
    assert "hidden" not in obs and obs["text"].count("(id ") == len(visible)
    assert all(f"(id {t.id})" not in obs["text"] for t in hidden)
    assert all(f"{t.name} (id {t.id})" in obs["text"] for t in visible)
    for skill, target in (("interact", 45), ("go_to", 47), ("fight", 100), ("use_rune", 48)):
        args = dict(target=target)
        if skill == "use_rune":
            args["rune"] = "Magnesis"
        choice = dict(decision=local_session.decisions + 1, acted=True, action=skill, arguments=args)
        result = local_session.request(dict(op="act", skill=skill, args=args, record=choice))["result"]
        info = dict(life_before=12, life_after=12, life_lost=0, hits=[]) if skill == "fight" else {}
        assert result == dict(success=False, reason="no target", game_seconds=0, info=info)
    assert records(local_session.folder)[0]["hidden"] == [dict(name=t.name, id=t.id) for t in hidden]
    snapshot.things = []
    assert local_session.act("interact", dict(target=45), 10)["reason"] == "no target"


def test_carried_requires_continuous_proximity_and_five_units_of_motion():
    observer = PlayerObserver()

    def observe(position, distances):
        things = [Thing("item", "Item_Test", i, (0, 0, d), d) for i, d in enumerate(distances) if d is not None]
        snapshot = Snapshot(LinkState(position, 0), (0, 0, 1), things)
        observer.track(snapshot)
        return describe(snapshot, {"items": []}, None, 1000, [], False, hidden_ids=observer.hidden_ids)

    assert observe((0, 0, 0), [1.5, 1, 1]).count("(id ") == 3
    assert observe((3, 0, 3.99), [1, 1.51, None]).count("(id ") == 2
    text = observe((3, 0, 4), [1.5, 1, 1])
    assert "(id 0)" not in text and "(id 1)" in text and "(id 2)" in text
    observe((3, 0, 4), [])
    assert "Nothing nearby is visible." in observe((3, 0, 4), [20])
    assert observer.hidden_ids == {0}


def test_a_gap_within_one_action_restarts_carry_tracking(local_session):
    from botw.state import StateObserver

    read = StateObserver.read

    def moving_item(observer, game, **kwargs):
        snapshot = read(observer, game, **kwargs)
        x = snapshot.link.position[0]
        distance = 2 if 2 <= x <= 4 else 1
        snapshot.things += (Thing("item", "Item_Test", 77, (0, 0, distance), distance),)
        return snapshot

    with patch.object(StateObserver, "read", moving_item):
        local_session._ready()
        assert "(id 77)" in local_session.observe()["text"]
        for visible in (True, False):
            local_session.act("controls", dict(CONTROLLER, stick=90, frames=24), 10)
            assert ("(id 77)" in local_session.observe()["text"]) is visible


def test_late_pickup_hides_sheath_immediately_and_weapon_after_travel(local_session):
    from botw.fake_skills import AXE

    session = local_session
    assert f"{AXE} (id 3)" in session.observe()["text"]
    assert session.act("interact", {"target": 3}, 10)["success"]
    session.snapshot.things += (
        Thing("weapon", "Weapon_Lsheath_056", 833, (0, 1.4, 0), 1.4),
        Thing("weapon", "Weapon_Sheath_001", 834, (0, 0, 2), 2),
        Thing("weapon", "Weapon_Lsheath_056", 835, (0, 0, 2.01), 2.01),
    )
    text = session.observe()["text"]
    assert "(id 833)" not in text and "(id 834)" not in text and "(id 835)" in text
    assert f"{AXE} (id 3)" in text
    assert session.act("interact", {"target": 833}, 10)["reason"] == "no target"

    # Double back. Only the return leg spans five units. Neither end is
    # five units from the point where the axe first came within reach.
    session.act("controls", dict(CONTROLLER, stick=90, frames=12), 10)
    assert f"{AXE} (id 3)" in session.observe()["text"]
    session.act("controls", dict(CONTROLLER, stick=270, frames=24), 10)
    text = session.observe()["text"]
    assert f"{AXE} (id 3)" not in text and f"In hand: {AXE}" in text
    assert any(t.id == 3 and t.name == AXE for t in session.snapshot.things)


def observe_next_frame(session, *things):
    session.act("wait", dict(frames=1), 10)
    session.snapshot.things += things
    return session.observe()["text"]


def test_held_gear_is_visible_and_interact_is_blocked_until_dropped(local_session):
    session = local_session
    # The practice axe (id 3) is at (0, 0, 4). Give its holder a second weapon.
    npc = Thing("npc", "Npc_Secret", 926, (0, 1.5, 4), math.hypot(1.5, 4))
    sword = Thing("weapon", "Weapon_Sword_500", 927, (0, 1, 4), math.hypot(1, 4))
    assert "held by" not in observe_next_frame(session, npc, sword)
    assert "held by" not in session.observe()["text"]
    text = observe_next_frame(session, npc, sword)
    assert "(id 3) 4.0 S, height +0.0, held by Person (id 926)" in text
    assert "Weapon_Sword_500 (id 927) 4.1 S, height +1.0, held by Person (id 926)" in text
    assert "Npc_Secret" not in text
    frame = session.game.state()["game_frame"]
    for target in (3, 927):
        assert session.act("interact", dict(target=target), 10) == dict(
            success=False, reason="held by someone else", info={}, game_seconds=0)
    assert session.game.state()["game_frame"] == frame
    assert session.act("go_to", dict(target=3, arrival=5), 10)["success"]

    # Losing sight of the holder or approaching the player doesn't release the axe.
    assert "held by Person (id 926)" in observe_next_frame(session)
    text = observe_next_frame(session, Thing("npc", "Npc_Secret", 926, (0, 0, 1), 1))
    assert "(id 3) 4.0 S, height +0.0, held by Person (id 926)" in text
    text = observe_next_frame(session, Thing("npc", "Npc_Secret", 926, (0, 0, 0.99), 0.99))
    assert "held by" not in text
    assert session.act("interact", dict(target=3), 10)["success"]


def test_held_requires_same_distant_character_on_consecutive_observations(local_session):
    session = local_session
    things = (
        Thing("weapon", "Weapon_Shield_001", 30, (0, 0, 8), 8),
        Thing("weapon", "Weapon_Bow_001", 31, (0, 1.5, 8), math.hypot(1.5, 8)),
        Thing("weapon", "Weapon_Sword_043", 32, (0, 1.51, 8), math.hypot(1.51, 8)),
        Thing("item", "Item_Fruit_A", 33, (0, 0, 8), 8),
        Thing("npc", "Npc_Test", 34, (0, 0, 3), 3),  # One unit from the axe, too close to us.
    )
    first = Thing("enemy", "Enemy_Test", 35, (0, 0, 8), 8)
    second = Thing("enemy", "Enemy_Test", 36, (0, 0, 8), 8)
    assert "held by" not in observe_next_frame(session, *things, first)
    assert "held by" not in observe_next_frame(session, *things, second)
    assert "held by" not in observe_next_frame(session, *things)
    assert "held by" not in observe_next_frame(session, *things, second)
    text = observe_next_frame(session, *things, second)
    assert text.count(", held by Enemy_Test (id 36)") == 2
    for target in (30, 31):
        assert session.act("interact", dict(target=target), 10)["reason"] == "held by someone else"


def test_hidden_log_matches_the_view_that_led_to_the_decision(tmp_path):
    from botw.fake_skills import AXE, ENEMY, NPC

    client = FakeClient(reply(tool("controls", **dict(CONTROLLER, stick=90, frames=40))),
                        reply(tool("interact", target=3)), reply(tool("look_around")),
                        reply(tool("stop_playing")), debrief())
    with fake_host(tmp_path, "fight-start") as (address, folder):
        run_session(HostClient(address), LLMPlayer(client, HAIKU, "C"), game_seconds_cap=60)
    move, interact, look, stop, _ = records(folder)
    behind_hills = [dict(name=name, id=i, reason="no line of sight") for i, name in enumerate((ENEMY, NPC), 1)]
    assert f"{AXE} (id 3)" in move["state"] and move["hidden"] == behind_hills
    assert interact["result"]["reason"] == "no target"
    assert "weapon" not in look["result"]["info"]["seen"]
    for row in (interact, look, stop):
        assert row["hidden"] == [dict(name=AXE, id=3), *behind_hills]
        assert f"{AXE} (id 3)" not in row["state"] and f"In hand: {AXE}" in row["state"]
    assert all('"hidden"' not in json.dumps(params) for _, params in client.calls)


def test_interact_reports_pickup_while_message_is_still_open(tmp_path):
    from botw.fake_skills import AXE

    client = FakeClient(reply(tool("interact", target=3)), reply(tool("stop_playing")), debrief())
    with fake_host(tmp_path, BOTW_FAKE_BREAK_STAGE="dialogue") as (address, folder):
        run_session(HostClient(address), LLMPlayer(client, HAIKU, "C"), game_seconds_cap=60)
    pickup, stop, _ = records(folder)
    result = pickup["result"]
    assert result["success"] and result["reason"] == "success" and result["game_seconds"] == 10
    assert result["info"]["picked_up"] == AXE and result["info"]["distance"] <= 1
    assert "Dialogue or a scene is playing." in stop["state"] and f"In hand: {AXE}" in stop["state"]
    assert json.dumps(pickup["result"]) in client.calls[1][1]["messages"][0]["content"][0]["text"]


def test_timed_out_talk_without_a_pickup_stays_budget(tmp_path):
    with fake_host(tmp_path, BOTW_FAKE_BREAK_STAGE="dialogue") as (address, folder):
        host = HostClient(address)
        response = host.act("interact", dict(target=2))
        host.close("test")
    assert "Dialogue or a scene is playing." in response["observation"]["text"]
    result = response["result"]
    assert not result["success"] and result["reason"] == "budget" and result["game_seconds"] == 10
    assert result["info"]["scene_still_running"]
    assert "picked_up" not in result["info"]


def test_interact_needs_a_readable_gain_to_override_budget(local_session):
    from botw.game import GameError

    game = local_session.game
    pouch = game.pouch

    def during_play():
        if game.state()["event"]:
            raise GameError("No pouch manager")
        return pouch()

    with patch.object(game, "pouch", during_play):
        result = local_session.act("interact", {"target": 3}, 0.05)
        assert result["reason"] == "budget" and not local_session.snapshot.link.event
        result = local_session.act("interact", {"target": 3}, 1.5)
        assert local_session.snapshot.link.event and result["reason"] == "budget"
        assert not result["success"] and "picked_up" not in result["info"]


def test_pickup_counts_stacks_and_duplicate_gear_without_counting_durability():
    apple = dict(category="materials", name="Item_Fruit_A", value=2)
    sword = dict(category="weapons", name="Weapon_Sword_002", value=300)
    before = pouch_counts(dict(items=[apple, sword]))
    after = pouch_counts(dict(items=[dict(apple, value=3), dict(sword, value=400)]))
    assert after - before == {"Item_Fruit_A": 1}
    assert pouch_counts(dict(items=[apple, sword, sword])) - before == {"Weapon_Sword_002": 1}
