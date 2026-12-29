"""Play through an SSH forward from the PC. Only this process needs model credentials."""

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path

from . import cli
from .base import (HISTORY_SIZE, MODEL_ERRORS, NOTEBOOK_SIZE, STOP, Decision, HostClient,
                   remember, run_session, validate_action)
from .instructions import ARMS, CONTROLS, DEBRIEF, DESCRIPTIONS, NOTE, REASON, player_skill


# Dollars per million input, output and cache-read tokens.
PRICES = {
    "claude-opus-5-6": (4, 20, 0.20),
    "claude-sonnet-5-6": (2, 10, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
FALLBACK_MODELS = {"claude-opus-5-6", "claude-sonnet-5-6"}
TOKENS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
CODEX_TOKENS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")


def _prices(model, price_in, price_out):
    if price_in is None and price_out is None and model in PRICES:
        return PRICES[model]
    if any(p is None or not math.isfinite(p) or p < 0 for p in (price_in, price_out)):
        raise ValueError(f"Specify both --price-in and --price-out for {model} in dollars per million tokens")
    return price_in, price_out, price_in * 0.10


def _cost(usage, prices):
    rate_in, rate_out, read = prices
    return (usage["input_tokens"] * rate_in + usage["output_tokens"] * rate_out
            + usage["cache_creation_input_tokens"] * 1.25 * rate_in
            + usage["cache_read_input_tokens"] * read) / 1_000_000


def _tools(skills):
    common = dict(reason=dict(type="string", description=REASON), note=dict(type="string", description=NOTE))
    stop = dict(name=STOP.skill, description=DESCRIPTIONS[STOP.skill],
                schema=dict(type="object", properties={}, required=[], additionalProperties=False))
    tools = []
    for skill in [*skills, stop]:
        schema = skill["schema"]
        inputs = dict(schema, properties={**schema["properties"], **common},
                      required=[*schema["required"], *common])
        tools.append(dict(name=skill["name"], description=skill["description"], strict=True, input_schema=inputs))
    return tools


def _text(text):
    return dict(type="text", text=text)


def _image(data, media_type):
    return dict(type="image", source=dict(type="base64", media_type=media_type, data=data))


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _tool_call(block):
    call = {key: _get(block, key) for key in ("id", "name", "input")}
    try:
        json.dumps(call, allow_nan=False)
    except (ValueError, TypeError):
        # A broken input (e.g. non-finite coordinates) must not break the log.
        return dict(name=None, input=None, invalid=repr(call))
    return call


def _api_errors():
    # Only needed if a request raises. Dry runs need no installed SDK.
    from anthropic import APIConnectionError, APIStatusError, RateLimitError
    return APIConnectionError, RateLimitError, APIStatusError


def _structured_call(output, schemas):
    if not isinstance(output, dict) or set(output) != {"action", "arguments", "reason", "note"}:
        raise ValueError("Expected action, arguments, reason and note")
    name, choices = output["action"], output["arguments"]
    if not isinstance(name, str) or not isinstance(choices, dict) or not isinstance(choices.get(name), dict):
        raise ValueError("Supply an argument object for the chosen action")
    if choices.keys() - schemas.keys():
        raise ValueError("Unknown action in arguments")
    if any(key != name and value is not None for key, value in choices.items()):
        raise ValueError("Only the chosen action can have arguments")
    if {"reason", "note"} & choices[name].keys():
        raise ValueError("Put reason and note outside the action arguments")
    return dict(name=name, input=dict(choices[name], reason=output["reason"], note=output["note"]))


def _api_call(reply):
    if reply["stop_reason"] != "tool_use":
        raise ValueError(f"Expected tool_use, got stop reason {reply['stop_reason']!r}")
    if not reply["tool_calls"]:
        raise ValueError("No action was called")
    call = reply["tool_calls"][0]
    if "invalid" in call:
        raise ValueError("Action arguments were not valid JSON")
    return call


def _parse(reply, schemas):
    call = _structured_call(reply["structured_output"], schemas) if "structured_output" in reply else _api_call(reply)
    name = call["name"]
    if not isinstance(name, str) or name not in schemas:
        raise ValueError(f"Unknown action {name!r}")
    args = call["input"]
    validate_action(name, schemas[name], args)
    return Decision(name, {k: v for k, v in args.items() if k not in ("reason", "note")},
                    args["reason"], args["note"])


class LLMPlayer:
    """run_session supplies the host's tools. Pass skills directly for standalone decisions."""

    def __init__(self, client, model, arm, effort="low", *, via="api", skills=None, fallbacks=True,
                 max_dollars=60, max_calls=None, price_in=None, price_out=None, sleep=time.sleep):
        self.client = client
        self.via = via
        self.model_arg = model
        self.model = model or "codex default"
        self.arm = arm
        self.effort = effort
        self.fallbacks = via == "api" and fallbacks and model in FALLBACK_MODELS
        self.prices = _prices(model, price_in, price_out) if via == "api" else None
        self.max_dollars = max_dollars
        self.max_calls = max_calls
        self.calls = 0
        self.sleep = sleep
        self.total_cost = 0.0
        self.debrief_usage = dict(via=via, calls=0)
        self.end_reason = None
        self.notebook = deque(maxlen=NOTEBOOK_SIZE)
        self.history = deque(maxlen=HISTORY_SIZE)
        if skills is not None:
            # Standalone callers may pass the scripted registry instead of hello.
            self.configure(dict(skills=[player_skill(s["name"], s["schema"]) for s in skills], step=20))

    @property
    def calls_exhausted(self):
        return self.max_calls is not None and self.calls >= self.max_calls

    def configure(self, hello):
        if hello.get("resume"):
            self.notebook = deque(hello["notes"], maxlen=NOTEBOOK_SIZE)
            self.history = deque(hello["history"], maxlen=HISTORY_SIZE)
            self.calls = hello.get("calls", 0)
            self.total_cost = hello.get("costs", {}).get(self.via, 0)
        self.tools = _tools(hello["skills"])
        self.schemas = {tool["name"]: tool["input_schema"] for tool in self.tools}
        instructions = CONTROLS.format(step=hello["step"], seconds=hello.get("decision_seconds", 10))
        if ARMS[self.arm]:
            instructions += "\n\n" + ARMS[self.arm]
        if self.via != "api":
            self.schema = cli.decision_schema(self.tools)
            instructions = cli.instructions(instructions, self.schema)
        self.system = [dict(_text(instructions), cache_control={"type": "ephemeral"})]

    def _memory(self):
        return "\n".join(["Notebook", *self.notebook, "", "History", *self.history])

    def _content(self, obs, last_result, correction):
        last = json.dumps(last_result, ensure_ascii=False) if last_result is not None else "None"
        prompt = (f"{self._memory()}\n\nLast action result\n{last}\n\n"
                  f"State at {obs['game_seconds']:g} game seconds\n{obs['text']}")
        if correction:
            prompt += f"\nPrevious reply was invalid. {correction}. Call exactly one action."
        blocks = [_text(prompt)]
        media = obs.get("media_type", "image/png")
        for i, data in enumerate(obs["dialogue_shots"], 1):
            blocks.extend([_text(f"Dialogue screenshot {i}"), _image(data, media)])
        for view in obs.get("view_shots", []):
            label = f"View looking {view['direction']} ({view['degrees']}°)"
            blocks.extend([_text(label), _image(view["data"], media)])
        blocks.extend([_text("Current screenshot"), _image(obs["screenshot"], media)])
        return blocks

    def _reply(self, response, elapsed):
        model = _get(response, "model") or self.model
        counts = _get(response, "usage")
        usage = {key: _get(counts, key) or 0 for key in TOKENS}
        prices = self.prices if model == self.model else PRICES.get(model, self.prices)
        cost = _cost(usage, prices)
        blocks = _get(response, "content") or []
        if not isinstance(blocks, (list, tuple)):
            blocks = []

        def collect(kind):
            return "\n".join(str(_get(b, kind) or "") for b in blocks if _get(b, "type") == kind)

        calls = [_tool_call(b) for b in blocks if _get(b, "type") == "tool_use"]
        # Preserve SDK usage breakdowns (e.g. thinking tokens) in each attempt.
        if hasattr(counts, "model_dump"):
            usage = {**counts.model_dump(mode="json"), **usage}
        elif isinstance(counts, dict):
            usage = {**counts, **usage}
        return dict(request_id=_get(response, "_request_id"), model=model,
                    fallback=self.fallbacks and model != self.model, stop_reason=_get(response, "stop_reason"),
                    thinking=collect("thinking"), reply_text=collect("text"), tool_calls=calls,
                    usage=usage, cost=cost, model_seconds=elapsed)

    def _api_request(self, content, play):
        params = dict(model=self.model, messages=[dict(role="user", content=content)], max_tokens=16000,
                      thinking=dict(type="adaptive", display="summarized"), output_config=dict(effort=self.effort))
        if play:
            params.update(system=self.system, tools=self.tools)
        if self.fallbacks:
            create = self.client.beta.messages.create
            params.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        else:
            create = self.client.messages.create
        start = time.monotonic()
        try:
            response = create(**params)
        except _api_errors() as exc:
            # Never log exception bodies, request headers or credentials.
            return dict(error=type(exc).__name__, status_code=getattr(exc, "status_code", None),
                        request_id=getattr(exc, "request_id", None), model_seconds=time.monotonic() - start)
        return self._reply(response, time.monotonic() - start)

    def _cli_request(self, content, play):
        send = cli.codex if self.via == "codex" else cli.claude_code
        system = self.system[0]["text"] if play else DEBRIEF
        schema = self.schema if play else cli.DEBRIEF_SCHEMA
        start = time.monotonic()
        try:
            reply = send(self.model_arg, self.effort, system, content, schema)
        except OSError as exc:
            reply = dict(error=type(exc).__name__)
        duration = reply.get("duration_ms")
        elapsed = duration / 1000 if isinstance(duration, (int, float)) else time.monotonic() - start
        reply.update(model=self.model, model_seconds=elapsed)
        return reply

    def _request(self, content, *, play):
        send = self._api_request if self.via == "api" else self._cli_request
        for retry in range(6):
            if self.calls_exhausted:
                self.end_reason = "max calls"
                return None
            self.calls += 1
            reply = send(content, play)
            if "cost" in reply:
                self.total_cost = round(self.total_cost + reply["cost"], 12)
                reply["total_cost"] = self.total_cost
            self.attempts.append(reply)
            if "error" not in reply:
                return reply
            if reply["error"] in MODEL_ERRORS:
                self.end_reason = reply["error"]
                return None
            if retry == 5:
                self.end_reason = "api error"
                return None
            if not self.calls_exhausted:
                self.sleep(30)

    def decide(self, observation, last_result):
        self.attempts = []
        self.end_reason = None
        self.malformed = False
        correction = ""
        for _ in range(2):
            reply = self._request(self._content(observation, last_result, correction), play=True)
            if reply is None:
                return Decision(STOP.skill, reason=self.end_reason)
            if self.via == "api" and self.total_cost > self.max_dollars:
                self.end_reason = "budget"
            try:
                return _parse(reply, self.schemas)
            except (ValueError, OverflowError) as exc:
                correction = reply["malformed_reason"] = str(exc)
                if self.end_reason:
                    break
        self.malformed = True
        return Decision("wait", {"frames": 60}, "Malformed reply")

    def _usage(self):
        keys = CODEX_TOKENS if self.via == "codex" else TOKENS
        usage = {key: sum(a.get("usage", {}).get(key) or 0 for a in self.attempts) for key in keys}
        fields = dict(via=self.via, usage=usage)
        if self.via != "codex":
            fields.update(cost=sum(a.get("cost", 0) for a in self.attempts), total_cost=self.total_cost)
            if self.via == "claude-code":
                fields["cost_type"] = "notional"
        return fields

    def prepare_record(self, record):
        """Attach research data before the host executes the decision."""
        last = self.attempts[-1]
        if self.end_reason and ("error" in last or "malformed_reason" in last):
            # No action was chosen. In particular, an outage isn't a voluntary stop.
            record.update(action=None, arguments={}, reason=self.end_reason)
        for key in ("request_id", "stop_reason", "thinking", "reply_text"):
            record[key] = last.get(key)
        record.update(model=last.get("model", self.model),
                      requested_model=self.model, arm=self.arm, effort=self.effort,
                      fallback=any(a.get("fallback") for a in self.attempts), malformed=self.malformed,
                      malformed_reason=last.get("malformed_reason"), retries=len(self.attempts) - 1,
                      model_seconds=sum(a["model_seconds"] for a in self.attempts),
                      attempts=self.attempts, **self._usage())

    def record(self, record):
        # Standalone callers can still supply the whole decision after acting.
        if "attempts" not in record:
            self.prepare_record(record)
        remember(record, self.history, self.notebook)

    def debrief(self):
        self.attempts = []
        reply = self._request([_text(f"{self._memory()}\n\n{DEBRIEF}")], play=False)
        self.debrief_usage = dict(calls=len(self.attempts), **self._usage())
        if reply is None:
            return None
        output = reply.get("structured_output")
        if isinstance(output, dict) and isinstance(output.get("answer"), str):
            return output["answer"]
        return reply["reply_text"]


class MockClient:
    """One JSON response per request, including corrections and the debrief.

    Full SDK-shaped objects work, as do {"name": "wait", "input": {...}}
    for a single tool call and {"text": "..."} for the debrief.
    """

    def __init__(self, path):
        self.lines = iter(path.read_text(encoding="utf-8").splitlines())
        self.beta = self.messages = self

    def create(self, **params):
        line = next(self.lines, None)
        if line is None:
            raise ValueError("Ran out of --mock replies")
        reply = json.loads(line)
        if not isinstance(reply, dict):
            return reply
        if "content" not in reply:
            if "name" in reply:
                reply["content"] = [dict(type="tool_use", name=reply["name"], input=reply.get("input"))]
                reply.setdefault("stop_reason", "tool_use")
            else:
                reply["content"] = [_text(reply.get("text", ""))]
                reply.setdefault("stop_reason", "end_turn")
        return reply


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--via", choices=("api", "claude-code", "codex"), default="api")
    parser.add_argument("--model", help="Required except with --via codex.")
    parser.add_argument("--resume", action="store_true", help="Restore memory and usage from the held session.")
    parser.add_argument("--hours", type=float, default=2)
    parser.add_argument("--decision-seconds", type=float, default=10)
    parser.add_argument("--max-dollars", type=float, default=60)
    parser.add_argument("--price-in", type=float)
    parser.add_argument("--price-out", type=float)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--no-fallbacks", action="store_true")
    parser.add_argument("--max-decisions", type=int)
    parser.add_argument("--max-calls", type=int, help="Count all model calls, including retries and debrief.")
    parser.add_argument("--mock", type=Path, help=MockClient.__doc__)
    args = parser.parse_args(argv)
    if not all(math.isfinite(n) and n >= 0 for n in (args.hours, args.max_dollars)):
        parser.error("Hours and dollars must be nonnegative and finite")
    if args.max_decisions is not None and args.max_decisions < 0:
        parser.error("--max-decisions must be nonnegative")
    if args.max_calls is not None and args.max_calls < 0:
        parser.error("--max-calls must be nonnegative")
    if not math.isfinite(args.decision_seconds) or args.decision_seconds <= 0:
        parser.error("--decision-seconds must be positive and finite")
    if args.via != "codex" and not args.model:
        parser.error("--model is required for this route")
    client = None
    if args.via == "api":
        try:
            _prices(args.model, args.price_in, args.price_out)
        except ValueError as exc:
            parser.error(str(exc))
        if args.mock:
            client = MockClient(args.mock)
        else:
            import anthropic
            client = anthropic.Anthropic()
    elif args.mock:
        parser.error("--mock supplies API replies and requires --via api")
    player = LLMPlayer(client, args.model, args.arm, args.effort, via=args.via, fallbacks=not args.no_fallbacks,
                       max_dollars=args.max_dollars, max_calls=args.max_calls,
                       price_in=args.price_in, price_out=args.price_out)
    summary = run_session(HostClient(args.host), player, game_seconds_cap=args.hours * 3600,
                          decision_seconds=args.decision_seconds, max_decisions=args.max_decisions, resume=args.resume)
    if args.via != "codex" and "cost" not in summary:
        # If the connection broke, only the player's local charges are available.
        summary["cost"] = player.total_cost
        if args.via == "claude-code":
            summary["cost_type"] = "notional"
    print(json.dumps(summary))
    return 1 if summary["reason"] in MODEL_ERRORS | {"error", "disconnected"} else 0


if __name__ == "__main__":
    raise SystemExit(main())
