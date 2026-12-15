# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements hermetic stand-ins for the services a learning
# workflow talks to, so its qualification never reaches a public service, for its
# clients. If your team needs expertise in testing model hubs and model APIs
# offline, you can procure our services by sending an email to
# info@swedishembedded.com.
"""The two services of the qualification that are not the system under test, on the loopback:

* scripted models behind an OpenAI-compatible chat endpoint: the author that writes a task's variants, and a decision
  model that proposes a curation decision by a fixed rule (approve what the verifier passed, reject what it failed,
  and ask a person about an attempt a person intervened in); each answer is recorded, so the qualification counts
  what the rule decided;
* a Hugging Face Hub emulator speaking the calls `splinter publish model` makes: repository creation, information and
  visibility, revisions, refs and tags, a recursive tree, pre-upload, the LFS batch API with a single `PUT` and a
  verification, the JSON-lines commit with its parent check, and downloads. Repositories live in memory.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

# Files at least this large go through LFS.
LFS_FROM = 256
HUB_TOKEN = "qualification-token"


def _serve(handler: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:  # the qualification's own log says what was asked
        pass

    def body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("content-length") or 0))

    def send(self, status: int, payload, headers: dict[str, str] | None = None) -> None:
        data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("content-length", str(len(data)))
        self.send_header("content-type", "application/json")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)


# --- scripted models ---------------------------------------------------------------------------------------------


class ScriptedModels:
    """An OpenAI-compatible endpoint whose models answer by rule: `author` with fixed variants, `curator` with a
    decision read from the trajectory it is shown."""

    def __init__(self, variants: list[dict]):
        self.variants = variants
        self.decisions: list[dict] = []
        models = self

        class Handler(_Handler):
            def do_GET(self) -> None:
                self.send(200, {"object": "list", "data": [{"id": name, "object": "model"}
                                                            for name in ("author", "curator")]})

            def do_POST(self) -> None:
                request = json.loads(self.body() or b"{}")
                started = time.monotonic()
                content = models.answer(request)
                models.decisions.append({"model": request.get("model"), "seconds": time.monotonic() - started})
                if request.get("stream"):
                    self.stream(request, content)
                else:
                    self.send(200, completion(request, content))

            def stream(self, request: dict, content: str) -> None:
                chunks = [{"id": "q", "object": "chat.completion.chunk", "model": request.get("model"),
                           "choices": [{"index": 0, "delta": {"role": "assistant", "content": content},
                                        "finish_reason": None}]},
                          {"id": "q", "object": "chat.completion.chunk", "model": request.get("model"),
                           "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}]
                data = b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server, self.url = _serve(Handler)

    def answer(self, request: dict) -> str:
        model = str(request.get("model", ""))
        if model.endswith("author"):
            return json.dumps({"tasks": self.variants})
        if model.endswith("curator"):
            return json.dumps(decide(last_text(request)))
        return "unknown model"

    def stop(self) -> None:
        self._server.shutdown()


def completion(request: dict, content: str) -> dict:
    return {"id": "q", "object": "chat.completion", "model": request.get("model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


def last_text(request: dict) -> str:
    for message in reversed(request.get("messages") or []):
        content = message.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if message.get("role") == "user" and content:
            return content
    return ""


def decide(prompt: str) -> dict:
    """The scripted decision: the last trajectory in the prompt (examples come before it) approved for `sft` when the
    verifier passed it and rejected when it failed it; an attempt a person intervened in, or one never verified, goes
    to a person."""
    verified = re.findall(r'"verified"\s*:\s*(true|false|null)', prompt)
    intervened = re.findall(r'"intervened"\s*:\s*(true|false)', prompt)
    last = verified[-1] if verified else "null"
    if last == "null" or (intervened and intervened[-1] == "true"):
        return {"admission": {"decision": "reject", "objectives": []}, "messages": [],
                "reason": "a person spoke in this attempt, or it was not verified", "needs_person": True}
    if last == "true":
        return {"admission": {"decision": "approve", "objectives": ["sft"]}, "messages": [],
                "reason": "the verifier passed it", "needs_person": False}
    return {"admission": {"decision": "reject", "objectives": []}, "messages": [],
            "reason": "the verifier failed it", "needs_person": False}


# --- the Hub emulator --------------------------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class HubEmulator:
    """The Hub's model and dataset repository calls, in memory; writes need the emulator's token."""

    def __init__(self):
        self.repos: dict[str, dict] = {}
        self.lfs: dict[str, bytes] = {}
        self.log: list[str] = []
        self.lock = threading.Lock()
        hub = self

        class Handler(_Handler):
            def do_GET(self) -> None:
                self.route("GET")

            def do_POST(self) -> None:
                self.route("POST")

            def do_PUT(self) -> None:
                self.route("PUT")

            def route(self, method: str) -> None:
                body = self.body()
                authorised = self.headers.get("authorization") == f"Bearer {HUB_TOKEN}"
                with hub.lock:
                    hub.log.append(f"{method} {self.path}")
                    status, payload, headers = hub.route(method, self.path, body, authorised)
                self.send(status, payload, headers)

        self._server, self.url = _serve(Handler)

    def stop(self) -> None:
        self._server.shutdown()

    @staticmethod
    def key(kind: str, owner: str, name: str) -> str:
        return f"models/{owner}/{name}" if kind == "models" else f"{owner}/{name}"

    def head(self, repo_id: str) -> dict[str, bytes]:
        repo = self.repos[repo_id]
        return repo["commits"][repo["branches"]["main"]]

    def route(self, method: str, target: str, body: bytes, authorised: bool):
        path, _, query = target.partition("?")
        seg = [unquote(s) for s in path.strip("/").split("/")]
        if method in ("POST", "PUT") and not seg[0].startswith("lfs-") and not authorised:
            return 401, {"error": "unauthorised"}, None
        if method == "POST" and seg == ["api", "repos", "create"]:
            return self.create(json.loads(body))
        if len(seg) >= 4 and seg[0] == "api" and seg[1] in ("datasets", "models"):
            repo_id = self.key(seg[1], seg[2], seg[3])
            repo = self.repos.get(repo_id)
            if repo is None:
                return 404, {"error": "Repository not found"}, None
            rest = seg[4:]
            if method == "GET" and not rest:
                return 200, {"id": repo_id, "sha": repo["branches"]["main"], "private": repo["private"]}, None
            if method == "PUT" and rest == ["settings"]:
                repo["private"] = json.loads(body).get("private") is True
                return 200, {}, None
            return self.repo_call(repo_id, repo, method, rest, query, body)
        if method == "POST" and seg[-4:] == ["info", "lfs", "objects", "batch"]:
            return self.batch(json.loads(body))
        if method == "GET" and "resolve" in seg:
            at = seg.index("resolve")
            kind = "datasets" if seg[0] == "datasets" else "models"
            owner, name = seg[at - 2], seg[at - 1]
            repo = self.repos.get(self.key(kind, owner, name))
            commit = self.resolve(repo, seg[at + 1]) if repo else None
            data = repo["commits"][commit].get("/".join(seg[at + 2:])) if commit else None
            return (200, data, None) if data is not None else (404, {"error": "Entry not found"}, None)
        if method == "PUT" and seg[0] == "lfs-put":
            if _sha256(body) != seg[1]:
                return 400, {"error": "content does not match oid"}, None
            self.lfs[seg[1]] = body
            return 200, {}, None
        if method == "POST" and seg[0] == "lfs-verify":
            return (200, {}, None) if seg[1] in self.lfs else (404, {"error": "not uploaded"}, None)
        return 404, {"error": "no such endpoint"}, None

    def create(self, asked: dict):
        kind = "models" if asked.get("type") == "model" else "datasets"
        repo_id = self.key(kind, asked["organization"], asked["name"])
        if repo_id in self.repos:
            return 409, {"error": "You already created this repo"}, None
        commit = _sha256(repo_id.encode())[:40]
        self.repos[repo_id] = {"private": asked.get("private") is True or asked.get("visibility") == "private",
                               "commits": {commit: {".gitattributes": b"*.safetensors filter=lfs -text\n"}},
                               "branches": {"main": commit}, "tags": {}}
        return 200, {"url": f"{self.url}/{repo_id}"}, None

    @staticmethod
    def resolve(repo: dict, revision: str) -> str | None:
        if revision in repo["branches"]:
            return repo["branches"][revision]
        if revision in repo["tags"]:
            return repo["tags"][revision]
        return revision if revision in repo["commits"] else None

    def repo_call(self, repo_id: str, repo: dict, method: str, rest: list[str], query: str, body: bytes):
        if method == "GET" and len(rest) == 2 and rest[0] == "revision":
            sha = self.resolve(repo, rest[1])
            return (200, {"id": repo_id, "sha": sha}, None) if sha else (404, {"error": "Revision not found"}, None)
        if method == "GET" and rest == ["refs"]:
            refs = lambda refs, kind: [{"name": n, "ref": f"refs/{kind}/{n}", "targetCommit": t}  # noqa: E731
                                       for n, t in refs.items()]
            return 200, {"branches": refs(repo["branches"], "heads"), "tags": refs(repo["tags"], "tags"),
                         "converts": []}, None
        if method == "GET" and len(rest) >= 2 and rest[0] == "tree":
            commit = self.resolve(repo, rest[1])
            if commit is None:
                return 404, {"error": "Revision not found"}, None
            entries = []
            for name, data in sorted(repo["commits"][commit].items()):
                entry = {"type": "file", "oid": "0", "size": len(data), "path": name}
                if len(data) >= LFS_FROM:
                    entry["lfs"] = {"oid": _sha256(data), "size": len(data), "pointerSize": 130}
                entries.append(entry)
            return 200, entries, None
        if method == "POST" and len(rest) == 2 and rest[0] == "preupload":
            files = [{"path": f["path"], "uploadMode": "lfs" if f["size"] >= LFS_FROM else "regular",
                      "shouldIgnore": False} for f in json.loads(body)["files"]]
            return 200, {"files": files}, None
        if method == "POST" and len(rest) == 2 and rest[0] == "tag":
            asked = json.loads(body)
            commit = self.resolve(repo, rest[1])
            if asked["tag"] in repo["tags"]:
                return 409, {"error": "tag exists"}, None
            if commit is None:
                return 404, {"error": "Revision not found"}, None
            repo["tags"][asked["tag"]] = commit
            return 200, {}, None
        if method == "POST" and len(rest) == 2 and rest[0] == "commit":
            return self.commit(repo_id, repo, rest[1], body)
        return 404, {"error": "no such endpoint"}, None

    def commit(self, repo_id: str, repo: dict, branch: str, body: bytes):
        lines = [json.loads(line) for line in body.decode().splitlines() if line.strip()]
        header, operations = lines[0], lines[1:]
        head = repo["branches"][branch]
        parent = header.get("value", {}).get("parentCommit")
        if parent is not None and parent != head:
            return 412, {"error": "A commit has happened since. Please refresh and try again."}, None
        files = dict(repo["commits"][head])
        for line in operations:
            value = line["value"]
            if line["key"] == "file":
                files[value["path"]] = base64.b64decode(value["content"])
            elif line["key"] == "lfsFile":
                data = self.lfs.get(value["oid"])
                if data is None:
                    return 422, {"error": "LFS object not uploaded"}, None
                files[value["path"]] = data
            elif line["key"] == "deletedFile":
                files.pop(value["path"], None)
        commit = _sha256(head.encode() + body)[:40]
        repo["commits"][commit] = files
        repo["branches"][branch] = commit
        return 200, {"commitOid": commit, "commitUrl": f"{self.url}/{repo_id}/commit/{commit}"}, None

    def batch(self, asked: dict):
        objects = []
        for item in asked["objects"]:
            oid, size = item["oid"], item["size"]
            if oid in self.lfs:
                objects.append({"oid": oid, "size": size})
            else:
                objects.append({"oid": oid, "size": size,
                                "actions": {"upload": {"href": f"{self.url}/lfs-put/{oid}"},
                                            "verify": {"href": f"{self.url}/lfs-verify/{oid}"}}})
        return 200, {"transfer": "basic", "objects": objects}, None
