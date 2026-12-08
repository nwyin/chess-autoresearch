"""Persistent Stockfish UCI subprocess pool for batched 8x8 evaluation."""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from engine.env import BatchEnv


def find_stockfish() -> str | None:
    return shutil.which("stockfish")


class _UCIWorker:
    def __init__(self, binary: str, elo: int | None = None):
        self.proc = subprocess.Popen(
            [binary],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self._send("uci")
        self._wait_for("uciok")
        self._send("setoption name Threads value 1")
        self._send("setoption name Hash value 16")
        if elo is not None:
            assert 1320 <= elo <= 3190, f"Stockfish UCI_Elo must be in [1320, 3190], got {elo}"
            self._send("setoption name UCI_LimitStrength value true")
            self._send(f"setoption name UCI_Elo value {int(elo)}")
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, cmd: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _wait_for(self, token: str) -> list[str]:
        assert self.proc.stdout is not None
        lines: list[str] = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"Stockfish exited unexpectedly while waiting for {token!r}")
            s = line.strip()
            lines.append(s)
            if s == token or s.startswith(token + " "):
                return lines

    def bestmove(self, fen: str, depth: int = 0, nodes: int = 0, movetime_ms: int = 0) -> str:
        self._send(f"position fen {fen}")
        if depth > 0:
            self._send(f"go depth {int(depth)}")
        elif nodes > 0:
            self._send(f"go nodes {int(nodes)}")
        else:
            mt = movetime_ms if movetime_ms > 0 else 15
            self._send(f"go movetime {int(mt)}")
        lines = self._wait_for("bestmove")
        parts = lines[-1].split()
        assert len(parts) >= 2 and parts[0] == "bestmove", f"Unexpected UCI response: {lines[-1]!r}"
        return parts[1]

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self._send("quit")
                self.proc.wait(timeout=2.0)
            except Exception:
                self.proc.kill()
                self.proc.wait(timeout=2.0)


class StockfishPool:
    """Thread-pooled persistent Stockfish UCI workers matching BatchEnv's mask API."""

    def __init__(self, num_workers: int = 0, elo: int | None = None, binary: str | None = None):
        bin_path = binary or find_stockfish()
        if not bin_path:
            raise FileNotFoundError("stockfish binary not found on PATH")
        if num_workers <= 0:
            num_workers = min(8, max(1, (os.cpu_count() or 4)))
        self.num_workers = int(num_workers)
        self._workers: list[_UCIWorker] = [_UCIWorker(bin_path, elo=elo) for _ in range(self.num_workers)]
        self._pool: queue.Queue[_UCIWorker] = queue.Queue()
        for w in self._workers:
            self._pool.put(w)
        self._exec = ThreadPoolExecutor(max_workers=self.num_workers)

    def __enter__(self) -> StockfishPool:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_exec", None) is not None:
            self._exec.shutdown(wait=True)
            self._exec = None
        for w in getattr(self, "_workers", []):
            w.close()
        self._workers = []

    def batch_actions(
        self,
        env: BatchEnv,
        mask: np.ndarray,
        depth: int = 0,
        nodes: int = 0,
        movetime_ms: int = 0,
    ) -> np.ndarray:
        assert self._exec is not None, "StockfishPool is closed"
        m = np.asarray(mask, dtype=bool)
        assert m.shape == (env.batch_size,)
        active = np.flatnonzero(m)
        actions = np.zeros((env.batch_size,), dtype=np.int32)
        if active.size == 0:
            return actions

        fens = [(int(i), env.get_fen(int(i))) for i in active]

        def _query(item: tuple[int, str]) -> tuple[int, str]:
            idx, fen = item
            w = self._pool.get()
            try:
                bm = w.bestmove(fen, depth=depth, nodes=nodes, movetime_ms=movetime_ms)
                return idx, bm
            finally:
                self._pool.put(w)

        for idx, uci in self._exec.map(_query, fens):
            actions[idx] = env.uci_to_action(idx, uci)
        return actions
