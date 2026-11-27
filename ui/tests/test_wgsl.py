"""The page's shaders, compiled and run with wgpu-py on whatever adapter this machine has.

The page runs the library's bitpack decoder and then its own assembly kernel on the browser's
GPU; here the same two kernels run on the server's, and the instances they produce must be
exactly what the CPU computes from the raw arrays.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")
import geminga_ui  # noqa: E402

JS = os.path.join(os.path.dirname(geminga_ui.__file__), "static", "js", "gfx", "webgpu.js")


def _shader(name: str) -> str:
    src = open(JS, encoding="utf-8").read()
    m = re.search(name + r" = /\* wgsl \*/ `(.*?)`;", src, re.S)
    assert m, name
    return m.group(1)


@pytest.fixture(scope="module")
def device():
    try:
        return wgpu.utils.get_default_device()
    except Exception as e:                       # no adapter at all on this machine
        pytest.skip(f"no wgpu adapter: {e}")


def test_page_shaders_compile(device):
    from geminga.codec import WGSL_BITPACK_DECODE
    from geminga.stage import POINTS_WGSL
    for code in (_shader("ASSEMBLE_WGSL"), _shader("IMAGE_WGSL"), POINTS_WGSL, WGSL_BITPACK_DECODE):
        device.create_shader_module(code=code)


def _run(device, code, buffers, uniform, n_groups, out_index, out_size):
    mod = device.create_shader_module(code=code)
    pipe = device.create_compute_pipeline(layout="auto", compute={"module": mod, "entry_point": "main"})
    bufs = []
    for i, data in enumerate(buffers):
        if data is None:
            bufs.append(device.create_buffer(size=out_size, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC))
        else:
            b = np.ascontiguousarray(data)
            pad = np.zeros(max(16, (b.nbytes + 7) // 4 * 4), np.uint8)
            pad[: b.nbytes] = b.view(np.uint8).ravel()
            bufs.append(device.create_buffer_with_data(data=pad, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC))
    ub = device.create_buffer_with_data(data=np.ascontiguousarray(uniform), usage=wgpu.BufferUsage.UNIFORM)
    entries = [{"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}} for i, b in enumerate(bufs)]
    entries.append({"binding": len(bufs), "resource": {"buffer": ub, "offset": 0, "size": ub.size}})
    bg = device.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=entries)
    enc = device.create_command_encoder()
    p = enc.begin_compute_pass()
    p.set_pipeline(pipe)
    p.set_bind_group(0, bg)
    p.dispatch_workgroups(*n_groups)
    p.end()
    device.queue.submit([enc.finish()])
    return device.queue.read_buffer(bufs[out_index])


def test_decode_then_assemble_matches_the_cpu(device):
    from geminga.codec import WGSL_BITPACK_DECODE, BitpackCodec
    rng = np.random.default_rng(5)
    n = 20_000
    x = np.sort(rng.integers(-300, 30_000, n)).astype(np.int32)
    y = rng.integers(0, 30_000, n).astype(np.int32)
    v = rng.poisson(3, n).astype(np.int32)
    size = 50.0
    decoded = []
    for a in (x, y):
        enc = BitpackCodec().encode(a)
        table = np.asarray(enc.payload["table"], "<u4").ravel()
        words = np.asarray(enc.payload["words"], "<u4").ravel()
        if words.size == 0:
            words = np.zeros(4, "<u4")
        raw = _run(device, WGSL_BITPACK_DECODE, [table, words, None], np.array([n, enc.meta["n_blocks"], 0, 0], "<u4"),
                   (int(np.ceil(enc.meta["n_blocks"] / 64)), 1, 1), 2, n * 4 + 2048)
        lanes = np.frombuffer(raw, "<u4")[:n]
        assert np.array_equal(lanes.view(np.int32), a)
        decoded.append(lanes)
    params = np.zeros(8, "<u4")
    params[:4] = [n, 0, 0, 0]                              # kinds: int32, int32, int32
    params[4:6] = np.array([size, size / 2], "<f4").view("<u4")
    raw = _run(device, _shader("ASSEMBLE_WGSL"), [decoded[0], decoded[1], v.view("<u4"), None], params,
               (int(np.ceil(n / 256)), 1, 1), 3, n * 16)
    inst = np.frombuffer(raw, "<f4").reshape(-1, 4)[:n]
    want = np.stack([x + size / 2, y + size / 2, np.full(n, size), v], 1).astype(np.float32)
    assert np.array_equal(inst, want)
