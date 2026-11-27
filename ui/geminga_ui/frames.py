"""Binary frames: arrays from the server to the page without JSON in between.

    "GMF1" | u32 header length | header JSON | pad to 8 | array, pad to 8 | array, ...

The header lists each array with its name, dtype (`i4`, `u4`, `f4`, `u1`, `u2`, `i2`, `f8`),
shape, byte offset (from the end of the padded header) and codec:

* `raw`     — the array's own bytes, little-endian, read in place as a typed array;
* `bitpack` — GEMINGA's per-block bit packing (`geminga.codec.BitpackCodec`): a block table
  (4 × u32 per block of 128) then the packed words. The page decodes it with the *same* WGSL
  kernel the library ships (`WGSL_BITPACK_DECODE`) when WebGPU is there, or with a JavaScript
  port of the host decoder when it is not. Integer arrays only; anything else stays raw.

Integer coordinates and counts — what a Stereo-seq window is made of — pack four to ten times
smaller, which is what makes a map served from a lab machine usable over a building's network.
"""
from __future__ import annotations

import json
import struct
from typing import Iterable, Optional

import numpy as np

from .web import Response, to_jsonable

__all__ = ["frame", "encode_array", "decode_frame", "DTYPES"]

MAGIC = b"GMF1"
DTYPES = {"<i4": "i4", "<u4": "u4", "<f4": "f4", "|u1": "u1", "<u2": "u2", "<i2": "i2", "<f8": "f8",
          "|i1": "i1", "<i8": "i8", "<u8": "u8"}
_PACKABLE = ("i4", "u4", "i2", "u2", "u1", "i1")


def _pad8(n: int) -> int:
    return (8 - n % 8) % 8


def _canon(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype.kind == "b":
        a = a.astype(np.uint8)
    if a.dtype.kind == "f" and a.dtype.itemsize != 8:
        a = a.astype("<f4", copy=False)
    elif a.dtype.kind == "f":
        a = a.astype("<f8", copy=False)
    elif a.dtype.kind in "iu" and a.dtype.itemsize == 8:
        lo, hi = (int(a.min()), int(a.max())) if a.size else (0, 0)
        if lo >= -(2 ** 31) and hi < 2 ** 31:
            a = a.astype("<i4")
        else:
            a = a.astype("<f8")                       # beyond int32: JS reads float64 exactly to 2**53
    a = np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<"), copy=False))
    return a


def encode_array(name: str, a: np.ndarray, codec: str = "raw") -> tuple:
    """(descriptor, payload bytes) for one array."""
    a = _canon(a)
    dt = DTYPES.get(a.dtype.str)
    if dt is None:
        raise TypeError(f"{name}: dtype {a.dtype} cannot go in a frame")
    desc = {"name": name, "dtype": dt, "shape": list(a.shape), "codec": "raw"}
    if codec == "bitpack" and dt in _PACKABLE and a.size >= 256:
        from geminga.codec import BitpackCodec
        enc = BitpackCodec().encode(a.reshape(-1))
        table = np.ascontiguousarray(np.asarray(enc.payload["table"], "<u4"))
        words = np.ascontiguousarray(np.asarray(enc.payload["words"], "<u4"))
        if table.nbytes + words.nbytes < a.nbytes:     # only when it actually helps
            desc.update({"codec": "bitpack", "n": int(a.size), "n_blocks": int(enc.meta["n_blocks"]),
                         "table_nbytes": int(table.nbytes), "words_nbytes": int(words.nbytes),
                         "raw_nbytes": int(a.nbytes)})
            return desc, table.tobytes() + words.tobytes()
    desc["raw_nbytes"] = int(a.nbytes)
    return desc, a.tobytes()


def frame(arrays: Iterable, meta: Optional[dict] = None, codec: str = "raw") -> Response:
    """A `Response` holding `arrays` — (name, ndarray) pairs, or (name, ndarray, codec) to choose
    per array — and `meta` as one frame."""
    descs, payloads, off = [], [], 0
    for item in arrays:
        name, a = item[0], item[1]
        d, p = encode_array(name, a, item[2] if len(item) > 2 else codec)
        d["offset"] = off
        d["nbytes"] = len(p)
        descs.append(d)
        pad = _pad8(len(p))
        payloads.append(p + b"\0" * pad)
        off += len(p) + pad
    head = json.dumps({"meta": to_jsonable(meta or {}), "arrays": descs},
                      separators=(",", ":"), allow_nan=False).encode("utf-8")
    head += b" " * _pad8(8 + len(head))
    body = MAGIC + struct.pack("<I", len(head)) + head + b"".join(payloads)
    raw = sum(d["raw_nbytes"] for d in descs)
    return Response(body, "application/x-geminga-frame",
                    headers={"X-Geminga-Raw-Bytes": str(raw), "X-Geminga-Frame-Bytes": str(len(body))})


def decode_frame(body: bytes) -> tuple:
    """(meta, {name: ndarray}) — the inverse, for tests and for Python clients such as PRISM."""
    if body[:4] != MAGIC:
        raise ValueError("not a GEMINGA frame")
    (hl,) = struct.unpack("<I", body[4:8])
    head = json.loads(body[8:8 + hl].decode("utf-8"))
    base = 8 + hl
    out = {}
    inv = {v: k for k, v in DTYPES.items()}
    for d in head["arrays"]:
        start = base + d["offset"]
        chunk = body[start:start + d["nbytes"]]
        dt = np.dtype(inv[d["dtype"]])
        if d["codec"] == "bitpack":
            from geminga.codec import BitpackCodec, Encoded
            tn = d["table_nbytes"]
            table = np.frombuffer(chunk[:tn], "<u4")
            words = np.frombuffer(chunk[tn:tn + d["words_nbytes"]], "<u4")
            enc = Encoded("bitpack", dt.str, (d["n"],), len(chunk), d["raw_nbytes"],
                          {"table": table, "words": words}, {"n": d["n"], "n_blocks": d["n_blocks"]})
            arr = BitpackCodec().decode(enc).reshape(d["shape"])
        else:
            arr = np.frombuffer(chunk, dt).reshape(d["shape"])
        out[d["name"]] = arr
    return head["meta"], out
