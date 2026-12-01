#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements learning pipelines that take a model from a
# folder of documents to a measured, released candidate, for its clients. If
# your team needs expertise in proving such a pipeline end to end without a
# model or a device, you can procure our services by sending an email to
# info@swedishembedded.com.

"""A scripted OpenAI-compatible endpoint for the sample's smoke run.

It plays the three roles of the run by the model name a request names:

- `scripted/teacher` proposes one recall task for each statement of the
  corpus (`facts.json`) that a request shows, and answers a task shown the
  passage it rests on with the reference;
- `scripted/judge` passes an answer that holds the reference and fails any
  other;
- `scripted/student` knows every third statement, is right on every other
  asking about the next, and says it cannot answer the rest (so some tasks
  are passed on some attempts and failed on others, as a preference dataset
  needs).

Nothing here learns anything: the point is that the one command, run against
services that answer as a person would script them, makes every dataset and
export of the sample's corpus. The port is written to the file given with
`--port-file` once the endpoint listens.

Usage: scripted_services.py --facts facts.json --port-file PORT_FILE
"""

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODELS = ["scripted/teacher", "scripted/judge", "scripted/student"]
PROPOSE = "each asking for one fact the sections state"
EVIDENCE = "Reference material:"
NO_ANSWER = "Nobody can say."


def shown_to(request):
    """Every text of every message of a chat request, one per line."""
    parts = []
    for message in request.get("messages", []):
        content = message.get("content", "")
        if isinstance(content, list):
            content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
        parts.append(str(content))
    return "\n".join(parts)


def section(shown, after):
    """The text between `after` and the next blank line of `shown`."""
    _, found, rest = shown.partition(after)
    return rest.split("\n\n")[0].strip() if found else ""


class Script:
    """How each role answers, from the statements of the corpus."""

    def __init__(self, facts):
        self.facts = facts
        self.asked = {}
        self.lock = threading.Lock()

    def fact_asked(self, shown):
        for at, fact in enumerate(self.facts):
            if fact["question"] in shown:
                return at, fact
        return None, None

    def propose(self, shown):
        tasks = []
        for fact in self.facts:
            at = shown.find(fact["quote"])
            if at < 0:
                continue
            position = shown[:at].count('"position":') - 1
            if position < 0:
                continue
            tasks.append({
                "instruction": fact["question"],
                "subject": fact["subject"],
                "reference": fact["reference"],
                "evidence": [{"section": position, "quote": fact["quote"]}],
            })
        return json.dumps({"tasks": tasks})

    def reply(self, model, shown):
        if model == "scripted/teacher":
            if EVIDENCE in shown:
                return (self.fact_asked(shown)[1] or {"reference": NO_ANSWER})["reference"]
            if PROPOSE in shown:
                return self.propose(shown)
            return json.dumps({"tasks": []})
        if model == "scripted/judge":
            if section(shown, "REFERENCE:") in section(shown, "ANSWER:"):
                return "PASS it says what the reference says"
            return "FAIL it does not"
        at, fact = self.fact_asked(shown)
        if fact is None:
            return NO_ANSWER
        with self.lock:
            times = self.asked[at] = self.asked.get(at, 0) + 1
        knows = at % 3 == 0 or (at % 3 == 1 and times % 2 == 0)
        return fact["reference"] if knows else NO_ANSWER


def handler(script):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, body, kind="application/json"):
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.rstrip("/").endswith("/models"):
                self.send(200, json.dumps({"object": "list", "data": [{"id": m, "object": "model"} for m in MODELS]}))
            else:
                self.send(404, "{}")

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if not self.path.endswith("/chat/completions"):
                return self.send(404, "{}")
            model = request.get("model", "")
            if model not in MODELS:
                error = {"error": {"message": f"unknown model {model}", "code": "model_not_found"}}
                return self.send(404, json.dumps(error))
            text = script.reply(model, shown_to(request))
            if request.get("stream"):
                chunks = [
                    {"choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
                body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                return self.send(200, body, "text/event-stream")
            whole = {"choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}
            self.send(200, json.dumps(whole))

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--facts", required=True, type=Path)
    parser.add_argument("--port-file", required=True, type=Path)
    args = parser.parse_args()
    facts = json.loads(args.facts.read_text(encoding="utf-8"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(Script(facts)))
    args.port_file.write_text(str(server.server_address[1]), encoding="utf-8")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
