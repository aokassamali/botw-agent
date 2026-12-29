"""The player side of a held game session. No game or model dependencies."""

import json
import math
import socket
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass(frozen=True)
class Decision:
    skill: str
    args: dict = field(default_factory=dict)
    reason: str = ""
    note: str = ""


STOP = Decision("stop_playing")
HISTORY_SIZE = 60
NOTEBOOK_SIZE = 40
MODEL_ERRORS = {"api error", "not signed in", "no credit"}
DIALOGUE_SECONDS = 60


def action_seconds(skill, default=10):
    return DIALOGUE_SECONDS if skill == "dialogue" else default


def remember(record, history, notebook):
    """Use the same summaries during play and when rebuilding from the host log."""
    n = record["decision"]
    if record.get("note", "").strip():
        notebook.append(f"{n}. {record['note']}")
    args = json.dumps(record["arguments"], separators=(",", ":"), ensure_ascii=False)
    result = record["result"]
    outcome = "success" if result["success"] else "failed"
    action = record["action"] or "no action"
    history.append(f"{n}. {record['game_seconds']:g}s {action} {args} {outcome} ({result['reason']})")


def validate_args(schema, args, *, strict=True):
    """Check scalar arguments and arrays of enumerated strings.

    Players calling the host directly may omit nullable constructor defaults.
    Model tools must supply every field, including nulls.
    """
    if not isinstance(args, dict):
        raise ValueError("Expected an object of arguments")
    properties = schema["properties"]
    for key in args:
        if key not in properties:
            raise ValueError(f"Unexpected argument {key!r}")
    for key, spec in properties.items():
        kinds = spec["type"]
        if isinstance(kinds, str):
            kinds = [kinds]
        if key not in args:
            if key in schema["required"] and (strict or "null" not in kinds):
                raise ValueError(f"Missing argument {key!r}")
            continue
        value = args[key]
        # Python considers bool an int. A JSON boolean is never a number.
        valid = (("null" in kinds and value is None)
                 or ("boolean" in kinds and type(value) is bool)
                 or ("string" in kinds and isinstance(value, str))
                 or ("array" in kinds and isinstance(value, list))
                 or ("integer" in kinds and type(value) is int)
                 or ("number" in kinds and type(value) in (float, int) and math.isfinite(value)))
        if not valid:
            raise ValueError(f"Expected {key!r} to be {' or '.join(kinds)}")
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError(f"Expected {key!r} to be one of {spec['enum']}")
        if isinstance(value, list):
            choices = spec["items"]["enum"]
            if any(not isinstance(v, str) or v not in choices for v in value):
                raise ValueError(f"Each entry in {key!r} must be one of {choices}")


def validate_action(name, schema, args, *, strict=True):
    validate_args(schema, args, strict=strict)
    # Numeric bounds aren't part of the strict tool schema subset.
    if name == "controls":
        for key, limit in (("hold_frames", 60), ("frames", 200)):
            if not 1 <= args[key] <= limit:
                raise ValueError(f"{key} must be between 1 and {limit}")


class HostClient:
    """One connection through the SSH forward. Only the host sees these records."""

    def __init__(self, address):
        if isinstance(address, str):
            name, port = address.rsplit(":", 1)
            address = name, int(port)
        self.socket = socket.create_connection(address, timeout=60)
        self.reader = self.socket.makefile("rb")
        self._pending_logs = 0

    def _send(self, op, **fields):
        line = json.dumps(dict(op=op, **fields), separators=(",", ":"), allow_nan=False)
        self.socket.sendall((line + "\n").encode())

    def _request(self, op, **fields):
        self.socket.settimeout(60 + 5 * fields.get("seconds", 0))
        self._send(op, **fields)
        # Logs are sent immediately. Read their acknowledgements with the next
        # response, consuming all replies even when a write failed.
        error = None
        for _ in range(self._pending_logs + 1):
            line = self.reader.readline()
            if not line:
                raise ConnectionError("Game host disconnected")
            reply = json.loads(line)
            if not reply.pop("ok"):
                error = reply["error"]
        self._pending_logs = 0
        if error is not None:
            raise RuntimeError(error)
        return reply

    def hello(self, decision_seconds=10):
        return self._request("hello", decision_seconds=decision_seconds)

    def observe(self):
        return self._request("observe")["observation"]

    def act(self, skill, args, seconds=None, *, record=None):
        if seconds is None:
            seconds = action_seconds(skill)
        return self._request("act", skill=skill, args=args, seconds=seconds, record=record)

    def log(self, record):
        self._send("log", record=record)
        self._pending_logs += 1

    def close(self, reason, *, debrief_usage=None):
        try:
            return self._request("close", reason=reason, debrief_usage=debrief_usage)["summary"]
        finally:
            self.disconnect()

    def disconnect(self):
        self.reader.close()
        self.socket.close()


def run_session(host, player, *, game_seconds_cap, decision_seconds=10, max_decisions=None, resume=False):
    """A player only needs decide(observation, last_result).

    Optional hooks configure from hello, add research data to each completed
    record and debrief before close. A player can set end_reason to interrupt
    play even if its most recent request proposed an action.
    """
    reason = "error"
    error = None
    try:
        hello = host.hello(decision_seconds)
        if hasattr(player, "configure"):
            player.configure(dict(hello, resume=resume))
        rate = hello["step"]
        cap = math.floor(game_seconds_cap * rate + 1e-9)
        if decision_seconds * rate < 1:
            raise ValueError("A decision must allow at least one frame")
        obs = host.observe()
        last_result = hello.get("last_result") if resume else None
        while True:
            remaining = cap - round(obs["game_seconds"] * rate)
            if remaining <= 0:
                reason = "game time cap"
                break
            if max_decisions is not None and obs["decision"] >= max_decisions:
                reason = "max decisions"
                break
            if getattr(player, "calls_exhausted", False):
                reason = "max calls"
                break
            wall_time = datetime.now(timezone.utc).isoformat()
            decision = player.decide(obs, last_result)
            end = getattr(player, "end_reason", None)
            acted = not end and decision.skill != STOP.skill
            record = dict(decision=obs["decision"] + 1, wall_time=wall_time, game_seconds=obs["game_seconds"],
                          deaths=obs["deaths"], state=obs["text"], shot=obs["shot"],
                          dialogue_shots=obs.get("dialogue_files", []),
                          view_shots=[{k: v for k, v in shot.items() if k != "data"}
                                      for shot in obs.get("view_shots", [])],
                          action=decision.skill, arguments=decision.args, reason=decision.reason,
                          note=decision.note, acted=acted)
            prepared = hasattr(player, "prepare_record")
            if prepared:
                player.prepare_record(record)
            logged = False
            if acted:
                seconds = min(action_seconds(decision.skill, decision_seconds), remaining / rate)
                try:
                    # Send the choice with the action. A lost reply must not lose a decision.
                    if prepared:
                        reply = host.act(decision.skill, decision.args, seconds, record=record)
                    else:
                        reply = host.act(decision.skill, decision.args, seconds)
                    result = reply["result"]
                    logged = prepared
                except OSError:
                    raise
                except Exception as exc:
                    # Preserve the model response even if execution failed.
                    end, error = "error", str(exc)
                    result = dict(success=False, reason=end, info={"error": error}, game_seconds=None)
            else:
                result = dict(success=not end, reason=end or STOP.skill, info={}, game_seconds=0)
            record["result"] = result
            if hasattr(player, "record"):
                player.record(record)
            if not logged:
                host.log(record)
            if end or not acted:
                reason = end or STOP.skill
                break
            obs, last_result = reply["observation"], result
        if (reason not in MODEL_ERRORS and not getattr(player, "calls_exhausted", False)
                and hasattr(player, "debrief")):
            answer = player.debrief()
            if getattr(player, "end_reason", None) in MODEL_ERRORS | {"max calls"}:
                reason = player.end_reason
            else:
                host.log({"debrief": answer})
    except OSError as exc:
        host.disconnect()
        return {"reason": "disconnected", "error": str(exc)}
    except Exception as exc:
        reason, error = "error", str(exc)
    try:
        summary = host.close(reason, debrief_usage=getattr(player, "debrief_usage", None))
    except (OSError, RuntimeError) as exc:
        summary = {"reason": "error", "error": str(exc)}
    if error is not None:
        summary["error"] = error
    return summary
