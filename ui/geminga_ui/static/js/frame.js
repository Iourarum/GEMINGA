// GMF1 frames: arrays from the server without JSON in between, and the bitpack decoder.
//
//   "GMF1" | u32 header length | header JSON | arrays, each 8-byte aligned
//
// A bit-packed array arrives as GEMINGA's block table (4 x u32 per block of 128) and packed
// words. On WebGPU the map hands those straight to the library's own WGSL decoder; everywhere
// else `unpack` below does the same arithmetic on the CPU.

const TYPED = {
  i4: Int32Array, u4: Uint32Array, f4: Float32Array, f8: Float64Array,
  u1: Uint8Array, i1: Int8Array, u2: Uint16Array, i2: Int16Array,
};

export function parseFrame(buf) {
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== "GMF1") throw new Error("not a GEMINGA frame");
  const hl = dv.getUint32(4, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, hl)));
  const base = 8 + hl;
  const arrays = {};
  for (const d of head.arrays) {
    const start = base + d.offset;
    const entry = { ...d };
    if (d.codec === "bitpack") {
      entry.table = new Uint32Array(buf, start, d.table_nbytes / 4);
      entry.words = new Uint32Array(buf, start + d.table_nbytes, d.words_nbytes / 4);
      // `.data` reads the same whether the array came raw or packed: unpacked on first use
      let cached = null;
      Object.defineProperty(entry, "data", { enumerable: true, get() { return cached || (cached = arrayOf(entry)); } });
    } else {
      const T = TYPED[d.dtype];
      if (!T) throw new Error(`unsupported dtype ${d.dtype}`);
      const n = d.raw_nbytes / T.BYTES_PER_ELEMENT;
      entry.data = new T(buf, start, n);
    }
    arrays[d.name] = entry;
  }
  return { meta: head.meta || {}, arrays, bytes: buf.byteLength };
}

// The host decoder, block by block: mode 0 is base + value, mode 1 is a zig-zag delta run.
export function unpack(table, words, n) {
  const out = new Uint32Array(n);
  const nb = table.length / 4;
  for (let b = 0; b < nb; b++) {
    const off = table[b * 4], base = table[b * 4 + 1] >>> 0, mw = table[b * 4 + 2], cnt = table[b * 4 + 3];
    const mode = mw >>> 8, width = mw & 0xff;
    const first = b * 128;
    const mask = width >= 32 ? 0xffffffff : ((1 << width) >>> 0) - 1;
    const lane = (i) => {
      const startBit = i * width;
      const wi = off + (startBit >>> 5);
      const bo = startBit & 31;
      let v = words[wi] >>> bo;
      if (bo > 0 && bo + width > 32) v = (v | (words[wi + 1] << (32 - bo))) >>> 0;
      return width < 32 ? (v & mask) >>> 0 : v >>> 0;
    };
    if (mode === 0) {
      for (let i = 0; i < cnt; i++) out[first + i] = (base + (width ? lane(i) : 0)) >>> 0;
    } else {
      let acc = base;
      out[first] = acc;
      for (let i = 1; i < cnt; i++) {
        const z = width ? lane(i) : 0;
        let d = z >>> 1;
        if (z & 1) d = (0 - d - 1) >>> 0;
        acc = (acc + d) >>> 0;
        out[first + i] = acc;
      }
    }
  }
  return out;
}

// Any array of a frame as a typed array of its own dtype (bitpack decoded on the CPU).
export function arrayOf(entry) {
  if (entry.codec !== "bitpack") return entry.data;
  const lanes = unpack(entry.table, entry.words, entry.n);
  switch (entry.dtype) {
    case "i4": return new Int32Array(lanes.buffer);
    case "u4": return lanes;
    case "i2": return Int16Array.from(new Int32Array(lanes.buffer));
    case "u2": return Uint16Array.from(lanes);
    case "i1": return Int8Array.from(new Int32Array(lanes.buffer));
    case "u1": return Uint8Array.from(lanes);
    default: throw new Error(`bitpack of ${entry.dtype}`);
  }
}

export function decodeAll(frame) {
  const out = {};
  for (const [k, e] of Object.entries(frame.arrays)) out[k] = arrayOf(e);
  return out;
}
