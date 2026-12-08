"""Thin ctypes wrapper around engine/losalamos.c."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from engine.build import build, lib_path

NUM_ACTIONS = 1332
OBS_SHAPE = (6, 6, 12)

STATUS_ONGOING = 0
STATUS_WHITE_WIN = 1
STATUS_BLACK_WIN = 2
STATUS_DRAW_STALEMATE = 3
STATUS_DRAW_50MOVE = 4
STATUS_DRAW_REPETITION = 5
STATUS_DRAW_INSUFFICIENT = 6
STATUS_DRAW_MAXPLY = 7

STATUS_NAMES = {
    STATUS_ONGOING: "ongoing",
    STATUS_WHITE_WIN: "white_win",
    STATUS_BLACK_WIN: "black_win",
    STATUS_DRAW_STALEMATE: "draw_stalemate",
    STATUS_DRAW_50MOVE: "draw_50move",
    STATUS_DRAW_REPETITION: "draw_repetition",
    STATUS_DRAW_INSUFFICIENT: "draw_insufficient",
    STATUS_DRAW_MAXPLY: "draw_maxply",
}


def _load_lib() -> ctypes.CDLL:
    path = lib_path()
    if not path.exists():
        build()
    lib = ctypes.CDLL(str(path))

    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i8_p = ctypes.POINTER(ctypes.c_int8)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    f32_p = ctypes.POINTER(ctypes.c_float)

    lib.la_init_tables.argtypes = []
    lib.la_init_tables.restype = None

    lib.la_perft.argtypes = [ctypes.c_int]
    lib.la_perft.restype = ctypes.c_uint64

    lib.la_perft_fen.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.la_perft_fen.restype = ctypes.c_uint64

    lib.la_batch_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.la_batch_create.restype = ctypes.c_void_p

    lib.la_batch_destroy.argtypes = [ctypes.c_void_p]
    lib.la_batch_destroy.restype = None

    lib.la_batch_reset.argtypes = [ctypes.c_void_p, u8_p]
    lib.la_batch_reset.restype = None

    lib.la_batch_reset_openings.argtypes = [ctypes.c_void_p, ctypes.c_int, i32_p, i32_p]
    lib.la_batch_reset_openings.restype = None

    lib.la_batch_observe.argtypes = [ctypes.c_void_p, f32_p, u8_p, i8_p, u8_p]
    lib.la_batch_observe.restype = None

    lib.la_batch_step.argtypes = [ctypes.c_void_p, i32_p, f32_p, u8_p, u8_p]
    lib.la_batch_step.restype = ctypes.c_int

    lib.la_batch_random_actions.argtypes = [ctypes.c_void_p, i32_p]
    lib.la_batch_random_actions.restype = None

    lib.la_batch_greedy_actions.argtypes = [ctypes.c_void_p, i32_p]
    lib.la_batch_greedy_actions.restype = None

    lib.la_batch_ab_actions.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        u8_p,
        i32_p,
    ]
    lib.la_batch_ab_actions.restype = None

    lib.la_generate_2ply_openings.argtypes = [ctypes.c_int, i32_p, i32_p]
    lib.la_generate_2ply_openings.restype = ctypes.c_int

    lib.la_init_tables()
    return lib


_LIB = _load_lib()


def perft(depth: int) -> int:
    assert depth >= 0
    return int(_LIB.la_perft(int(depth)))


def perft_fen(fen: str, depth: int) -> int:
    assert depth >= 0
    res = int(_LIB.la_perft_fen(fen.encode("ascii"), int(depth)))
    assert res != (1 << 64) - 1, f"Invalid FEN: {fen}"
    return res


def generate_2ply_openings() -> tuple[np.ndarray, np.ndarray]:
    cap = 256
    p1 = np.empty(cap, dtype=np.int32)
    p2 = np.empty(cap, dtype=np.int32)
    n = _LIB.la_generate_2ply_openings(
        cap,
        p1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        p2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    assert 0 < n <= cap, f"Unexpected opening count {n}"
    return p1[:n].copy(), p2[:n].copy()


class BatchEnv:
    """Vectorized C99 batch of 6x6 Los Alamos Chess games."""

    def __init__(self, batch_size: int, max_ply: int = 200, seed: int = 1):
        assert batch_size > 0
        assert max_ply > 0
        self.batch_size = int(batch_size)
        self.max_ply = int(max_ply)
        self._handle = _LIB.la_batch_create(self.batch_size, self.max_ply, int(seed))
        assert self._handle, "Failed to allocate BatchHandle"

        # Preallocated contiguous buffers for zero-churn C <-> NumPy/MLX exchange
        self._obs = np.empty((self.batch_size, *OBS_SHAPE), dtype=np.float32)
        self._mask = np.empty((self.batch_size, NUM_ACTIONS), dtype=np.uint8)
        self._stm = np.empty((self.batch_size,), dtype=np.int8)
        self._status = np.empty((self.batch_size,), dtype=np.uint8)
        self._rewards = np.empty((self.batch_size,), dtype=np.float32)
        self._done = np.empty((self.batch_size,), dtype=np.uint8)
        self._actions_out = np.empty((self.batch_size,), dtype=np.int32)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            _LIB.la_batch_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def reset(self, mask: np.ndarray | None = None) -> None:
        assert self._handle is not None
        if mask is None:
            _LIB.la_batch_reset(self._handle, None)
            return
        m = np.ascontiguousarray(mask, dtype=np.uint8)
        assert m.shape == (self.batch_size,)
        _LIB.la_batch_reset(self._handle, m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))

    def reset_openings(self, ply1: np.ndarray, ply2: np.ndarray) -> None:
        assert self._handle is not None
        p1 = np.ascontiguousarray(ply1, dtype=np.int32)
        p2 = np.ascontiguousarray(ply2, dtype=np.int32)
        assert p1.ndim == 1 and p1.shape == p2.shape and p1.size > 0
        _LIB.la_batch_reset_openings(
            self._handle,
            int(p1.size),
            p1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )

    def observe(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self._handle is not None
        _LIB.la_batch_observe(
            self._handle,
            self._obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._stm.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            self._status.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        return self._obs, self._mask, self._stm, self._status

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self._handle is not None
        act = np.ascontiguousarray(actions, dtype=np.int32)
        assert act.shape == (self.batch_size,)
        rc = _LIB.la_batch_step(
            self._handle,
            act.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            self._rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._done.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._status.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc != 0:
            bad_idx = -(rc + 1)
            raise ValueError(f"Illegal action {int(act[bad_idx])} for game {bad_idx}")
        return self._rewards, self._done, self._status

    def random_actions(self) -> np.ndarray:
        assert self._handle is not None
        _LIB.la_batch_random_actions(
            self._handle,
            self._actions_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self._actions_out.copy()

    def greedy_actions(self) -> np.ndarray:
        assert self._handle is not None
        _LIB.la_batch_greedy_actions(
            self._handle,
            self._actions_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self._actions_out.copy()

    def ab_actions(
        self,
        depth: int = 2,
        max_nodes: int = 0,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        assert self._handle is not None
        assert depth >= 0 and max_nodes >= 0 and (depth >= 1 or max_nodes > 0)
        if mask is None:
            mask_ptr = None
        else:
            m = np.ascontiguousarray(mask, dtype=np.uint8)
            assert m.shape == (self.batch_size,)
            mask_ptr = m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        _LIB.la_batch_ab_actions(
            self._handle,
            int(depth),
            int(max_nodes),
            mask_ptr,
            self._actions_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self._actions_out.copy()
