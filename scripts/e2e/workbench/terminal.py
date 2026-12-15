# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Martin Schröder <info@swedishembedded.com>
#
# Swedish Embedded AB implements tests that drive terminal programs through a
# pseudo-terminal as a person would, for its clients. If your team needs expertise
# in verifying full-screen terminal interfaces, you can procure our services by
# sending an email to info@swedishembedded.com.
"""A program on a pseudo-terminal, read into a screen of cells as a terminal would draw it, so a check reads what a
person would see. The screen understands what a full-screen interface writes (cursor positioning and movement,
erasing); attributes are ignored and no scrolling region is kept."""

from __future__ import annotations

import fcntl
import os
import pty
import re
import select
import signal
import struct
import subprocess
import termios
import threading
import time

from stack import Failed

ROWS = 40
COLUMNS = 140
CSI = re.compile(rb"\x1b\[([?0-9;]*)([@-~])")


class Screen:
    """A grid of characters written by a terminal program's output."""

    def __init__(self, rows: int, columns: int):
        self.rows, self.columns = rows, columns
        self.cells = [[" "] * columns for _ in range(rows)]
        self.row = self.column = 0
        self._pending = b""

    def text(self) -> str:
        return "\n".join("".join(line).rstrip() for line in self.cells)

    def feed(self, data: bytes) -> None:
        data = self._pending + data
        self._pending = b""
        index = 0
        while index < len(data):
            byte = data[index]
            if byte == 0x1B:
                match = CSI.match(data, index)
                if match:
                    self._csi(match.group(1).decode(), match.group(2).decode())
                    index = match.end()
                    continue
                if index + 1 >= len(data) or (data[index + 1] == ord("[") and len(data) - index < 32):
                    self._pending = data[index:]
                    return
                # Another escape (a character set, a mode): its next byte ends it; an OSC string ends at BEL or ST.
                if data[index + 1] == ord("]"):
                    end = min((p for p in (data.find(b"\x07", index), data.find(b"\x1b\\", index)) if p >= 0),
                              default=-1)
                    if end < 0:
                        self._pending = data[index:]
                        return
                    index = end + (1 if data[end] == 0x07 else 2)
                    continue
                index += 3 if data[index + 1] in b"()" else 2
                continue
            if byte == 0x0D:
                self.column = 0
            elif byte == 0x0A:
                self.row = min(self.row + 1, self.rows - 1)
            elif byte == 0x08:
                self.column = max(self.column - 1, 0)
            elif byte >= 0x20:
                length = 1 if byte < 0x80 else (2 if byte >> 5 == 0b110 else 3 if byte >> 4 == 0b1110 else 4)
                if index + length > len(data):
                    self._pending = data[index:]
                    return
                self._put(data[index:index + length].decode("utf-8", "replace"))
                index += length
                continue
            index += 1

    def _put(self, char: str) -> None:
        if self.column >= self.columns:
            self.column = 0
            self.row = min(self.row + 1, self.rows - 1)
        self.cells[self.row][self.column] = char
        self.column += 1

    def _csi(self, params: str, final: str) -> None:
        if params.startswith("?"):
            return
        numbers = [int(p) if p else 0 for p in params.split(";")] if params else []
        first = numbers[0] if numbers else 0
        if final in "Hf":
            self.row = min(max((numbers[0] if numbers else 1) - 1, 0), self.rows - 1)
            self.column = min(max((numbers[1] if len(numbers) > 1 else 1) - 1, 0), self.columns - 1)
        elif final == "A":
            self.row = max(self.row - max(first, 1), 0)
        elif final == "B":
            self.row = min(self.row + max(first, 1), self.rows - 1)
        elif final == "C":
            self.column = min(self.column + max(first, 1), self.columns - 1)
        elif final == "D":
            self.column = max(self.column - max(first, 1), 0)
        elif final == "G":
            self.column = min(max(first - 1, 0), self.columns - 1)
        elif final == "J":
            rows = range(self.rows) if first == 2 or first == 3 else (
                range(self.row + 1, self.rows) if first == 0 else range(0, self.row))
            for row in rows:
                self.cells[row] = [" "] * self.columns
            if first == 0:
                self.cells[self.row][self.column:] = [" "] * (self.columns - self.column)
        elif final == "K":
            if first == 0:
                self.cells[self.row][self.column:] = [" "] * (self.columns - self.column)
            elif first == 1:
                self.cells[self.row][:self.column + 1] = [" "] * (self.column + 1)
            else:
                self.cells[self.row] = [" "] * self.columns
        elif final == "X":
            end = min(self.column + max(first, 1), self.columns)
            self.cells[self.row][self.column:end] = [" "] * (end - self.column)


class Terminal:
    """`argv` on a pseudo-terminal of ROWS x COLUMNS, its output drawn into a Screen by a reader thread."""

    def __init__(self, argv: list[str], cwd, env: dict[str, str]):
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLUMNS, 0, 0))
        self.process = subprocess.Popen(argv, cwd=cwd, env={**env, "TERM": "xterm-256color"}, stdin=slave,
                                        stdout=slave, stderr=slave, start_new_session=True)
        os.close(slave)
        self.master = master
        self.screen = Screen(ROWS, COLUMNS)
        self.lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        while True:
            try:
                ready, _, _ = select.select([self.master], [], [], 0.2)
                if not ready:
                    if self.process.poll() is not None:
                        return
                    continue
                data = os.read(self.master, 65536)
            except OSError:
                return
            if not data:
                return
            with self.lock:
                self.screen.feed(data)

    def text(self) -> str:
        with self.lock:
            return self.screen.text()

    def press(self, keys: str | bytes, pause: float = 0.15) -> None:
        os.write(self.master, keys.encode() if isinstance(keys, str) else keys)
        time.sleep(pause)

    def wait_for(self, *texts: str, seconds: float = 30.0) -> str:
        """The screen once it shows every one of `texts`; a timeout fails with what it showed."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            screen = self.text()
            if all(t in screen for t in texts):
                return screen
            if self.process.poll() is not None:
                break
            time.sleep(0.2)
        raise Failed(f"the workbench never showed {texts!r}; it showed:\n{self.text()}")

    def close(self, quit_keys: str = "q") -> int:
        """Quits the program with `quit_keys` (killed when it does not quit within 20 s); its exit status."""
        try:
            if self.process.poll() is None:
                self.press(quit_keys)
                try:
                    self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.process.send_signal(signal.SIGKILL)
                    self.process.wait()
        finally:
            os.close(self.master)
        return self.process.returncode
