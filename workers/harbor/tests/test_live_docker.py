# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements solutions for watching and correcting an
# autonomous agent while it works in its sandbox, for its clients. If your team
# needs expertise in supervising agent runs then you can procure our services by
# sending an email to info@swedishembedded.com.
"""A live attempt in the real Docker sandbox, on an image built here from a base that is already in the local image
store (never pulled): an agent running as the worker's own user is served, followed and corrected through its socket,
and an image that sets another container user leaves the attempt running with its live view recorded ``unavailable``,
with why, and never a failure. Sven runs on its mock model, started through the host's loader (the image holds no
library of the host's)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest
from conftest import make_task

from live_support import CORRECTION, TASK, attach, live_sven, load_report, mock_spec, start, wait_for

# The base the task's image is built from: pinned by digest, present in the local image store.
BASE = "ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391"
HOST_DIR = "host"


@pytest.fixture(scope="module")
def docker_daemon() -> None:
    # A skip, because the person asking for these tests asked for them to be skippable where no Docker daemon answers;
    # the reason is in every run's summary (`-rs`). A missing base image is a failure: the daemon is there.
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True, check=False).returncode:
        pytest.skip("no Docker daemon answers (`docker info` fails), so no attempt can run in the Docker sandbox")
    found = subprocess.run(["docker", "image", "inspect", BASE], capture_output=True, text=True, check=False)
    assert found.returncode == 0, f"the base image {BASE} is not in the local store (it is never pulled): {found.stderr}"


@pytest.fixture
def workdir() -> Iterator[Path]:
    """A directory the Docker daemon can reach as its own user (the daemon may run as another user than the worker),
    below the temporary directory the attempt's socket directory is in too."""
    path = Path(tempfile.mkdtemp(prefix="live-docker-"))
    path.chmod(0o755)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
        if path.exists():  # a container user's files are not this user's to remove: the daemon removes them
            subprocess.run(["docker", "run", "--rm", "--pull", "never", "-v", f"{path}:/clean", BASE, "find", "/clean",
                            "-mindepth", "1", "-delete"], check=False, capture_output=True)
            shutil.rmtree(path, ignore_errors=True)


def container_root_is_the_worker(workdir: Path) -> bool:
    """Whether a process running as root in a container is the worker's own host user (a rootful daemon and a worker
    run as root), seen by who owns the file it creates in a directory both reach."""
    probe = workdir / "probe"
    probe.mkdir(mode=0o777)
    probe.chmod(0o777)
    subprocess.run(["docker", "run", "--rm", "--pull", "never", "-v", f"{probe}:/probe", BASE, "touch", "/probe/owner"],
                   check=True, capture_output=True)
    return (probe / "owner").stat().st_uid == os.getuid()


def make_docker_task(root: Path, task_id: str, *, user: str | None = None) -> None:
    """The task of the other live tests, built by Docker from ``BASE`` (its ``USER`` when the image sets one)."""
    directory = make_task(root, task_id)
    config = (directory / "task.toml").read_text().replace('docker_image = "local/toy:1"\n', "")
    (directory / "task.toml").write_text(config)
    dockerfile = [f"FROM {BASE}", "WORKDIR /app", "RUN chmod 0777 /app"]
    if user is not None:
        dockerfile.append(f"USER {user}")
    (directory / "environment" / "Dockerfile").write_text("\n".join(dockerfile) + "\n")


def host_toolchain(root: Path, sven: Path) -> Path:
    """A directory of the host's loader and the libraries sven loads, laid out as the worker mounts it at
    ``/splinter/host`` (``ld.so`` and ``lib/``), for an image whose C library is older than the one sven was built on."""
    libraries = root / HOST_DIR / "lib"
    libraries.mkdir(parents=True)
    listing = subprocess.run(["ldd", str(sven)], capture_output=True, text=True, check=True).stdout
    for line in listing.splitlines():
        path = next((word for word in line.split() if word.startswith("/")), None)
        if path is None:
            continue
        library = Path(path)
        shutil.copyfile(library.resolve(), libraries / library.name)
        (libraries / library.name).chmod(0o755)
        if library.name.startswith("ld-linux"):
            (root / HOST_DIR / "ld.so").symlink_to(f"lib/{library.name}")
    return root / HOST_DIR


def docker_spec() -> dict:
    spec = mock_spec()
    spec["sandbox"] = {"provider": "docker", "network": "open",
                       "machine_mounts": [{"name": HOST_DIR, "target": "/splinter/host", "identity": "host-libraries"}]}
    return spec


def served(out: Path):
    for record in (out / "harbor").rglob("agent/live.json"):
        entry = json.loads(record.read_text())
        if "socket" in entry and Path(entry["socket"]).exists():
            return entry, Path(entry["socket"])
    return None


def run_attempt(tmp_path: Path, sven: Path, *, user: str | None):
    toolchain = host_toolchain(tmp_path, sven)
    return start(tmp_path, docker_spec(), {"sven": sven}, extra=("--mount", f"{HOST_DIR}={toolchain}"),
                 prepare=lambda root, task: make_docker_task(root, task, user=user))


def test_a_person_follows_and_corrects_a_live_attempt_in_the_docker_sandbox(workdir, docker_daemon):
    if not container_root_is_the_worker(workdir):
        # Skipped because the person asking for this test asked for it to be skippable: the agent's socket is private
        # to its user (`0600`), and where the daemon runs containers as another user than the worker's (a rootless
        # daemon) the host cannot follow it, which the other test holds to its record.
        pytest.skip("the Docker daemon runs a container's root as another host user than the worker's, so the host "
                    "cannot follow the agent's private socket")
    sven = live_sven()
    worker, codes, out = run_attempt(workdir, sven, user=None)
    try:
        entry, socket = wait_for(lambda: served(out), "the attempt's live session", seconds=300)
        assert entry["identity"]["sandbox"] == "docker" and "unavailable" not in entry, entry
        follower = attach(sven, socket, "--events", stdout=subprocess.PIPE, text=True)
        hello = json.loads(follower.stdout.readline())
        assert hello["type"] == "session_list" and hello["sessions"][0]["id"] == entry["session_id"]
        person = attach(sven, socket, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
        person.communicate(f"{CORRECTION}\n", timeout=30)
        assert person.returncode == 0, "detaching is a clean end"
        events = follower.stdout.read().splitlines()
        assert follower.wait(timeout=60) == 0
        assert any('"Steered"' in line and CORRECTION in line for line in events), events
    finally:
        worker.join(timeout=300)
    assert codes == [0]
    report = load_report(out)
    assert report["live"] == {"session_id": entry["session_id"], "socket": str(socket), "interventions": 1}
    assert report["evidence"]["result"]["verifier_result"]["rewards"]["reward"] == 1, "the correction solved it"
    assert report["evidence"]["agent_exit_code"] == 0


def test_an_image_that_sets_another_user_records_the_live_view_unavailable_and_the_attempt_still_runs(
        workdir, docker_daemon):
    worker, codes, out = run_attempt(workdir, live_sven(), user="65534")
    worker.join(timeout=600)
    assert codes == [0]
    report = load_report(out)
    live = report["live"]
    assert "refuses the worker's user" in live["unavailable"], live
    assert len(live["session_id"]) == 36, "the session is kept"
    assert report["evidence"]["agent_exit_code"] == 0, "the attempt ran: no live view is not a failure"
    assert report["evidence"]["result"]["verifier_result"]["rewards"]["reward"] is not None
