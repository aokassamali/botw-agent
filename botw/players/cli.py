"""Single-turn model CLIs. Only the player process starts these children."""

import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path

from .instructions import STRUCTURED


def _object(properties):
    return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)


DEBRIEF_SCHEMA = _object({"answer": {"type": "string"}})


def decision_schema(tools):
    actions = {}
    for tool in tools:
        fields = tool["input_schema"]["properties"]
        args = {key: value for key, value in fields.items() if key not in ("reason", "note")}
        actions[tool["name"]] = dict(_object(args), type=["object", "null"], description=tool["description"])
    common = tools[0]["input_schema"]["properties"]
    return _object(dict(action=dict(type="string", enum=list(actions)), arguments=_object(actions),
                        reason=common["reason"], note=common["note"]))


def instructions(system, schema):
    # Neither CLI gets native game tools. Include the action reference in the prompt too.
    lines = [system, STRUCTURED]
    for name, spec in schema["properties"]["arguments"]["properties"].items():
        lines.append(f"\n{name} — {spec['description']}")
        for key, arg in spec["properties"].items():
            choices = arg.get("items", {}).get("enum")
            suffix = f" Choose from {', '.join(choices)}." if choices else ""
            lines.append(f"  {key} — {arg['description']}{suffix}")
    return "\n".join(lines)


def _run(command, stdin, *, env=None, cwd=None):
    return subprocess.run(command, input=stdin, capture_output=True, text=True, env=env, cwd=cwd)


def _json(text):
    try:
        data = json.loads(text)
        json.dumps(data, allow_nan=False)
    except ValueError:
        return None
    return data


def claude_code(model, effort, system, content, schema):
    command = ["claude", "-p", "--model", model, "--tools", "", "--system-prompt", system,
               "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--effort", effort, "--json-schema", json.dumps(schema)]
    env = os.environ.copy()
    for key in ("CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"):
        env.pop(key, None)
    user = dict(type="user", message=dict(role="user", content=content))
    proc = _run(command, json.dumps(user) + "\n", env=env)
    lines = proc.stdout.rstrip().splitlines()
    result = _json(lines[-1]) if lines else None
    if not isinstance(result, dict) or result.get("type") != "result":
        return dict(error="missing result")
    text = result.get("result") or ""
    reply = dict(reply_text=text, structured_output=result.get("structured_output"),
                 request_id=result.get("request_id"), usage=result.get("usage") or {},
                 cost=result.get("total_cost_usd") or 0, cost_type="notional",
                 duration_ms=result.get("duration_ms"), stop_reason=result.get("stop_reason", "result"))
    # These errors can also arrive with a nonzero exit. Retrying cannot resolve them.
    if "Not logged in" in text:
        reply["error"] = "not signed in"
    elif "Credit balance is too low" in text:
        reply["error"] = "no credit"
    elif proc.returncode or result.get("is_error"):
        reply["error"] = "claude error"
    return reply


def codex(model, effort, system, content, schema):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        prompt, output, answer = root / "instructions.txt", root / "schema.json", root / "reply.json"
        prompt.write_text(system, encoding="utf-8")
        output.write_text(json.dumps(schema), encoding="utf-8")
        command = ["codex", "exec", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
                   "-s", "read-only", "-c", f"model_instructions_file={json.dumps(str(prompt))}",
                   "-c", f"model_reasoning_effort={json.dumps(effort)}"]
        if model:
            command.extend(["-m", model])
        text = []
        images = 0
        for block in content:
            if block["type"] == "text":
                text.append(block["text"])
            else:
                images += 1
                source = block["source"]
                extension = "jpg" if source["media_type"] == "image/jpeg" else "png"
                path = root / f"image-{images}.{extension}"
                path.write_bytes(base64.b64decode(source["data"]))
                command.extend(["-i", str(path)])
                text[-1] += f" (image {images})"
        command.extend(["--output-schema", str(output), "-o", str(answer), "--json", "-"])
        # No project, user instructions or previous turn files in the working directory.
        work = root / "work"
        work.mkdir()
        proc = _run(command, "\n\n".join(text), cwd=work)
        reply = dict(usage={})
        for line in proc.stdout.splitlines():
            event = _json(line)
            if not isinstance(event, dict):
                continue
            if event.get("type") == "thread.started":
                reply["request_id"] = event.get("thread_id")
            if event.get("type") == "turn.completed":
                reply["stop_reason"] = "turn.completed"
                reply["usage"] = event.get("usage") or {}
        if proc.returncode or not answer.is_file():
            reply["error"] = "codex error" if proc.returncode else "missing reply"
        else:
            reply["reply_text"] = answer.read_text(encoding="utf-8")
            reply["structured_output"] = _json(reply["reply_text"])
        return reply
