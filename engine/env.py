"""Thin ctypes wrapper around engine/chess.c."""

from __future__ import annotations

import ctypes

import numpy as np

from engine.build import build, lib_path

NUM_ACTIONS = 4672
OBS_SHAPE = (8, 8, 19)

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

    lib.ch_init_tables.argtypes = []
    lib.ch_init_tables.restype = None

    lib.ch_perft.argtypes = [ctypes.c_int]
    lib.ch_perft.restype = ctypes.c_uint64

    lib.ch_perft_fen.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.ch_perft_fen.restype = ctypes.c_uint64

    lib.ch_batch_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    lib.ch_batch_create.restype = ctypes.c_void_p

    lib.ch_batch_destroy.argtypes = [ctypes.c_void_p]
    lib.ch_batch_destroy.restype = None

    lib.ch_batch_reset.argtypes = [ctypes.c_void_p, u8_p]
    lib.ch_batch_reset.restype = None

    lib.ch_batch_reset_openings.argtypes = [ctypes.c_void_p, ctypes.c_int, i32_p, i32_p]
    lib.ch_batch_reset_openings.restype = None

    lib.ch_batch_observe.argtypes = [ctypes.c_void_p, f32_p, u8_p, i8_p, u8_p]
    lib.ch_batch_observe.restype = None

    lib.ch_batch_step.argtypes = [ctypes.c_void_p, i32_p, f32_p, u8_p, u8_p]
    lib.ch_batch_step.restype = ctypes.c_int

    lib.ch_batch_get_fen.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.ch_batch_get_fen.restype = ctypes.c_int

    lib.ch_batch_uci_to_action.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p]
    lib.ch_batch_uci_to_action.restype = ctypes.c_int

    lib.ch_batch_action_to_uci.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.ch_batch_action_to_uci.restype = ctypes.c_int

    lib.ch_batch_random_actions.argtypes = [ctypes.c_void_p, i32_p]
    lib.ch_batch_random_actions.restype = None

    lib.ch_batch_greedy_actions.argtypes = [ctypes.c_void_p, i32_p]
    lib.ch_batch_greedy_actions.restype = None

    lib.ch_batch_ab_actions.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        u8_p,
        i32_p,
    ]
    lib.ch_batch_ab_actions.restype = None

    lib.ch_generate_2ply_openings.argtypes = [ctypes.c_int, i32_p, i32_p]
    lib.ch_generate_2ply_openings.restype = ctypes.c_int

    lib.ch_init_tables()
    return lib


_LIB = _load_lib()


def perft(depth: int) -> int:
    assert depth >= 0
    return int(_LIB.ch_perft(int(depth)))


def perft_fen(fen: str, depth: int) -> int:
    assert depth >= 0
    res = int(_LIB.ch_perft_fen(fen.encode("ascii"), int(depth)))
    assert res != (1 << 64) - 1, f"Invalid FEN: {fen}"
    return res


def generate_2ply_openings() -> tuple[np.ndarray, np.ndarray]:
    cap = 512
    p1 = np.empty(cap, dtype=np.int32)
    p2 = np.empty(cap, dtype=np.int32)
    n = _LIB.ch_generate_2ply_openings(
        cap,
        p1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        p2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    assert n == 400, f"Unexpected 2-ply opening count {n}"
    return p1[:n].copy(), p2[:n].copy()


class BatchEnv:
    """Vectorized C99 batch of 8x8 FIDE Chess games."""

    def __init__(self, batch_size: int, max_ply: int = 200, seed: int = 1):
        assert batch_size > 0
        assert max_ply > 0
        self.batch_size = int(batch_size)
        self.max_ply = int(max_ply)
        self._handle = _LIB.ch_batch_create(self.batch_size, self.max_ply, int(seed))
        assert self._handle, "Failed to allocate BatchHandle"

        self._obs = np.empty((self.batch_size, *OBS_SHAPE), dtype=np.float32)
        self._mask = np.empty((self.batch_size, NUM_ACTIONS), dtype=np.uint8)
        self._stm = np.empty((self.batch_size,), dtype=np.int8)
        self._status = np.empty((self.batch_size,), dtype=np.uint8)
        self._rewards = np.empty((self.batch_size,), dtype=np.float32)
        self._done = np.empty((self.batch_size,), dtype=np.uint8)
        self._actions_out = np.empty((self.batch_size,), dtype=np.int32)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            _LIB.ch_batch_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def reset(self, mask: np.ndarray | None = None) -> None:
        assert self._handle is not None
        if mask is None:
            _LIB.ch_batch_reset(self._handle, None)
            return
        m = np.ascontiguousarray(mask, dtype=np.uint8)
        assert m.shape == (self.batch_size,)
        _LIB.ch_batch_reset(self._handle, m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))

    def reset_openings(self, ply1: np.ndarray, ply2: np.ndarray) -> None:
        assert self._handle is not None
        p1 = np.ascontiguousarray(ply1, dtype=np.int32)
        p2 = np.ascontiguousarray(ply2, dtype=np.int32)
        assert p1.ndim == 1 and p1.shape == p2.shape and p1.size > 0
        _LIB.ch_batch_reset_openings(
            self._handle,
            int(p1.size),
            p1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p2.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )

    def observe(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self._handle is not None
        _LIB.ch_batch_observe(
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
        rc = _LIB.ch_batch_step(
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

    def get_fen(self, idx: int) -> str:
        assert self._handle is not None and 0 <= idx < self.batch_size
        buf = ctypes.create_string_buffer(128)
        rc = _LIB.ch_batch_get_fen(self._handle, int(idx), buf, len(buf))
        assert rc > 0, f"Failed to format FEN for game {idx}"
        return buf.value.decode("ascii")

    def uci_to_action(self, idx: int, uci: str) -> int:
        assert self._handle is not None and 0 <= idx < self.batch_size
        act = _LIB.ch_batch_uci_to_action(self._handle, int(idx), uci.encode("ascii"))
        assert act >= 0, f"Illegal or unparsed UCI move {uci!r} for game {idx}"
        return int(act)

    def action_to_uci(self, idx: int, action: int) -> str:
        assert self._handle is not None and 0 <= idx < self.batch_size
        buf = ctypes.create_string_buffer(16)
        rc = _LIB.ch_batch_action_to_uci(self._handle, int(idx), int(action), buf, len(buf))
        assert rc > 0, f"Illegal or unmapped action {action} for game {idx}"
        return buf.value.decode("ascii")

    def random_actions(self) -> np.ndarray:
        assert self._handle is not None
        _LIB.ch_batch_random_actions(
            self._handle,
            self._actions_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self._actions_out.copy()

    def greedy_actions(self) -> np.ndarray:
        assert self._handle is not None
        _LIB.ch_batch_greedy_actions(
            self._handle,
            self._actions_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self._actions_out.copy()

    def ab_actions(
        self,
        depth: int = 2,
        max_nodes: int = 0,
        mask: np.ndarray | None = None,
        num_threads: int = 0,
    ) -> np.ndarray:
        assert self._handle is not None
        assert depth >= 0 and max_nodes >= 0 and (depth >= 1 or max_nodes > 0)
        if mask is None:
            mask_ptr = None
        else:
            m = np.ascontiguousarray(mask, dtype=np.uint8)
            assert m.shape == (self.batch_size,)
            mask_ptr = m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        _LIB.ch_batch_ab_actions(
            self._handle,
            int(depth),
            int(max_nodes),
            int(num_threads),
            mask_ptr,
            self._actions_out.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        return self._actions_out.copy()
