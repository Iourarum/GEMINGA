//! Decompression on a thread of its own, ahead of the parser.
//!
//! A gzipped FASTQ or GEM is read in two steps that each cost about as much as the other:
//! inflating the bytes and parsing the records. Done one after the other on one thread, the rate
//! is the sum of both costs; done on two threads, it is the slower of the two. `ReadAhead` runs
//! the inflater on its own thread and hands the parser full blocks through a bounded channel.
//!
//! What it holds: `depth` blocks of `block` bytes (4 × 1 MB by default) per open compressed
//! file, outside the budget — small and fixed, whatever the file's size. When the reader is
//! dropped the channel closes and the thread ends at its next block.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::sync::mpsc::{sync_channel, Receiver};

pub const BLOCK: usize = 1 << 20;
pub const DEPTH: usize = 4;

pub struct ReadAhead {
    rx: Receiver<io::Result<Vec<u8>>>,
    buf: Vec<u8>,
    pos: usize,
    done: bool,
}

impl ReadAhead {
    pub fn new<R: Read + Send + 'static>(mut inner: R, block: usize, depth: usize) -> Self {
        let (tx, rx) = sync_channel::<io::Result<Vec<u8>>>(depth.max(1));
        let block = block.max(4096);
        std::thread::Builder::new()
            .name("geminga-inflate".into())
            .spawn(move || loop {
                let mut v = vec![0u8; block];
                let mut filled = 0;
                // fill the block, so the parser gets few, large reads
                let res = loop {
                    match inner.read(&mut v[filled..]) {
                        Ok(0) => break Ok(()),
                        Ok(n) => {
                            filled += n;
                            if filled == v.len() {
                                break Ok(());
                            }
                        }
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => break Err(e),
                    }
                };
                match res {
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                    Ok(()) => {
                        let last = filled < v.len();
                        v.truncate(filled);
                        if filled > 0 && tx.send(Ok(v)).is_err() {
                            return; // the reader is gone
                        }
                        if last {
                            return; // end of stream: dropping `tx` tells the reader
                        }
                    }
                }
            })
            .expect("cannot start the decompression thread");
        Self {
            rx,
            buf: Vec::new(),
            pos: 0,
            done: false,
        }
    }
}

impl Read for ReadAhead {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        while self.pos >= self.buf.len() {
            if self.done {
                return Ok(0);
            }
            match self.rx.recv() {
                Ok(Ok(v)) => {
                    self.buf = v;
                    self.pos = 0;
                }
                Ok(Err(e)) => {
                    self.done = true;
                    return Err(e);
                }
                Err(_) => {
                    self.done = true;
                    return Ok(0);
                }
            }
        }
        let n = out.len().min(self.buf.len() - self.pos);
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// True when the file starts with the gzip magic (BGZF is gzip too).
pub fn is_gzip(path: &str) -> io::Result<bool> {
    let mut f = File::open(path)?;
    let mut m = [0u8; 2];
    let n = f.read(&mut m)?;
    Ok(n == 2 && m == [0x1f, 0x8b])
}

/// True when the file is BGZF (bgzip, BAM, tabix-indexed files): gzip whose every block
/// carries its own compressed size in a `BC` extra field, so blocks can be inflated apart.
pub fn is_bgzf(path: &str) -> io::Result<bool> {
    let mut f = File::open(path)?;
    let mut h = [0u8; 18];
    let n = f.read(&mut h)?;
    Ok(n == 18 && bgzf_block_size(&h).is_some())
}

/// The whole block's size, from the first 18 bytes of a BGZF block (None: not BGZF).
fn bgzf_block_size(h: &[u8]) -> Option<usize> {
    if h.len() < 18 || h[0] != 0x1f || h[1] != 0x8b || h[2] != 8 || h[3] & 4 == 0 {
        return None;
    }
    let xlen = u16::from_le_bytes([h[10], h[11]]) as usize;
    // bgzip writes BC first; other writers may not, so walk the subfields that fit in 18 bytes
    let mut i = 12;
    while i + 4 <= 12 + xlen && i + 6 <= h.len() {
        let slen = u16::from_le_bytes([h[i + 2], h[i + 3]]) as usize;
        if h[i] == b'B' && h[i + 1] == b'C' && slen == 2 {
            return Some(u16::from_le_bytes([h[i + 4], h[i + 5]]) as usize + 1);
        }
        i += 4 + slen;
    }
    None
}

fn inflate_block(block: &[u8]) -> io::Result<Vec<u8>> {
    let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, format!("BGZF: {m}"));
    let xlen = u16::from_le_bytes([block[10], block[11]]) as usize;
    let start = 12 + xlen;
    if block.len() < start + 8 {
        return Err(bad("a block is shorter than its header says"));
    }
    let end = block.len() - 8;
    let want_crc = u32::from_le_bytes(block[end..end + 4].try_into().unwrap());
    let isize = u32::from_le_bytes(block[end + 4..end + 8].try_into().unwrap()) as usize;
    let mut out = Vec::with_capacity(isize);
    let mut d = flate2::Decompress::new(false);
    d.decompress_vec(
        &block[start..end],
        &mut out,
        flate2::FlushDecompress::Finish,
    )
    .map_err(|e| bad(&e.to_string()))?;
    if out.len() != isize {
        return Err(bad("a block inflated to another size than it records"));
    }
    let mut crc = flate2::Crc::new();
    crc.update(&out);
    if crc.sum() != want_crc {
        return Err(bad(
            "a block's checksum does not match (the file is damaged)",
        ));
    }
    Ok(out)
}

/// BGZF inflated on several threads: a batch of blocks is read, each worker inflates its share,
/// and the bytes come out in file order. Every block's size and CRC-32 are checked.
pub struct BgzfReader<R: Read> {
    inner: R,
    workers: usize,
    out: Vec<u8>,
    pos: usize,
    eof: bool,
}

/// Blocks handed to each worker per batch (a block inflates to at most 64 KB).
const BGZF_BATCH: usize = 32;

impl<R: Read> BgzfReader<R> {
    pub fn new(inner: R, workers: usize) -> Self {
        Self {
            inner,
            workers: workers.clamp(1, 8),
            out: Vec::new(),
            pos: 0,
            eof: false,
        }
    }

    fn read_block(&mut self) -> io::Result<Option<Vec<u8>>> {
        let mut h = [0u8; 18];
        let mut got = 0;
        while got < 18 {
            let n = self.inner.read(&mut h[got..])?;
            if n == 0 {
                break;
            }
            got += n;
        }
        if got == 0 {
            return Ok(None);
        }
        let size = (got == 18)
            .then(|| bgzf_block_size(&h))
            .flatten()
            .filter(|s| *s >= 26)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "BGZF: the file ends in the middle of a block, or a block is not BGZF",
                )
            })?;
        let mut block = vec![0u8; size];
        block[..18].copy_from_slice(&h);
        self.inner.read_exact(&mut block[18..])?;
        Ok(Some(block))
    }

    fn fill(&mut self) -> io::Result<()> {
        let mut blocks = Vec::with_capacity(self.workers * BGZF_BATCH);
        while blocks.len() < self.workers * BGZF_BATCH {
            match self.read_block()? {
                Some(b) => blocks.push(b),
                None => {
                    self.eof = true;
                    break;
                }
            }
        }
        self.out.clear();
        self.pos = 0;
        if blocks.is_empty() {
            return Ok(());
        }
        let per = blocks.len().div_ceil(self.workers);
        let parts: Vec<io::Result<Vec<u8>>> = std::thread::scope(|sc| {
            let hs: Vec<_> = blocks
                .chunks(per)
                .map(|chunk| {
                    sc.spawn(move || {
                        let mut v = Vec::with_capacity(chunk.len() * 65536);
                        for b in chunk {
                            v.extend_from_slice(&inflate_block(b)?);
                        }
                        Ok(v)
                    })
                })
                .collect();
            hs.into_iter()
                .map(|h| h.join().expect("a BGZF worker panicked"))
                .collect()
        });
        for p in parts {
            self.out.extend_from_slice(&p?);
        }
        Ok(())
    }
}

impl<R: Read> Read for BgzfReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        while self.pos >= self.out.len() {
            if self.eof {
                return Ok(0);
            }
            self.fill()?; // an empty batch (the 28-byte end marker) loops to the next, or to EOF
        }
        let n = buf.len().min(self.out.len() - self.pos);
        buf[..n].copy_from_slice(&self.out[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// Threads to inflate BGZF with: the machine's cores less one for the parser, 1 to 4;
/// `GEMINGA_INFLATE_THREADS` overrides.
pub fn inflate_threads() -> usize {
    if let Some(n) = std::env::var("GEMINGA_INFLATE_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        return n.clamp(1, 8);
    }
    std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(1))
        .unwrap_or(1)
        .clamp(1, 4)
}

/// A file's bytes, inflated on a thread of its own when it is gzipped — and on several when it
/// is BGZF and there are cores for it.
pub fn open_inflated(path: &str) -> io::Result<Box<dyn Read + Send>> {
    let f = File::open(path)?;
    if is_bgzf(path)? && inflate_threads() > 1 {
        let r = BgzfReader::new(BufReader::with_capacity(BLOCK, f), inflate_threads());
        Ok(Box::new(ReadAhead::new(r, BLOCK, DEPTH)))
    } else if is_gzip(path)? {
        let gz = flate2::read::MultiGzDecoder::new(BufReader::with_capacity(BLOCK, f));
        Ok(Box::new(ReadAhead::new(gz, BLOCK, DEPTH)))
    } else {
        Ok(Box::new(f))
    }
}

/// A FASTA/FASTQ reader over `path`; gzip is inflated ahead of the parser.
pub fn fastx_reader(
    path: &str,
) -> std::result::Result<Box<dyn needletail::parser::FastxReader>, String> {
    if is_gzip(path).map_err(|e| e.to_string())? {
        let r = open_inflated(path).map_err(|e| e.to_string())?;
        needletail::parse_fastx_reader(r).map_err(|e| e.to_string())
    } else {
        needletail::parse_fastx_file(path).map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use std::io::Write;

    #[test]
    fn read_ahead_returns_every_byte_in_order() {
        let data: Vec<u8> = (0..3_000_000u32).map(|i| (i % 251) as u8).collect();
        let mut r = ReadAhead::new(io::Cursor::new(data.clone()), 4096, 2);
        let mut out = Vec::new();
        r.read_to_end(&mut out).unwrap();
        assert_eq!(out, data);
    }

    /// BGZF as bgzip writes it: blocks of at most `chunk` input bytes, then the end marker.
    fn bgzf(data: &[u8], chunk: usize) -> Vec<u8> {
        let mut out = Vec::new();
        let mut block = |part: &[u8]| {
            let mut c = flate2::Compress::new(flate2::Compression::default(), false);
            let mut z = Vec::with_capacity(part.len() + 1024);
            c.compress_vec(part, &mut z, flate2::FlushCompress::Finish)
                .unwrap();
            let bsize = (z.len() + 25) as u16;
            out.extend_from_slice(&[
                0x1f, 0x8b, 8, 4, 0, 0, 0, 0, 0, 0xff, 6, 0, b'B', b'C', 2, 0,
            ]);
            out.extend_from_slice(&bsize.to_le_bytes());
            out.extend_from_slice(&z);
            let mut crc = flate2::Crc::new();
            crc.update(part);
            out.extend_from_slice(&crc.sum().to_le_bytes());
            out.extend_from_slice(&(part.len() as u32).to_le_bytes());
        };
        for part in data.chunks(chunk) {
            block(part);
        }
        block(&[]);
        out
    }

    #[test]
    fn bgzf_inflated_on_several_threads_keeps_every_byte_in_order() {
        let data: Vec<u8> = (0..5_000_000u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 24) as u8)
            .collect();
        let z = bgzf(&data, 60_000);
        assert!(bgzf_block_size(&z[..18]).is_some());
        for workers in [1, 3] {
            let mut out = Vec::new();
            BgzfReader::new(io::Cursor::new(z.clone()), workers)
                .read_to_end(&mut out)
                .unwrap();
            assert!(out == data, "{workers} workers");
        }
        // the standard gzip reader agrees: BGZF is gzip
        let mut plain = Vec::new();
        flate2::read::MultiGzDecoder::new(&z[..])
            .read_to_end(&mut plain)
            .unwrap();
        assert!(plain == data);
        // a damaged block is an error, not wrong bytes
        let mut bad = z.clone();
        bad[4000] ^= 0x55;
        let mut out = Vec::new();
        assert!(BgzfReader::new(io::Cursor::new(bad), 2)
            .read_to_end(&mut out)
            .is_err());
        // a truncated file is an error too
        let mut out = Vec::new();
        assert!(
            BgzfReader::new(io::Cursor::new(z[..z.len() / 2].to_vec()), 2)
                .read_to_end(&mut out)
                .is_err()
        );
    }

    #[test]
    fn a_gzipped_fastq_reads_like_the_plain_one() {
        let dir = std::env::temp_dir().join(format!("geminga-ra-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let plain = dir.join("r.fq");
        let gz = dir.join("r.fq.gz");
        let mut text = String::new();
        for i in 0..20_000 {
            text.push_str(&format!("@r{i}\nACGTACGTAC\n+\nIIIIIIIIII\n"));
        }
        std::fs::write(&plain, &text).unwrap();
        let mut enc = GzEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(text.as_bytes()).unwrap();
        std::fs::write(&gz, enc.finish().unwrap()).unwrap();
        let count = |p: &std::path::Path| {
            let mut r = fastx_reader(p.to_str().unwrap()).unwrap();
            let mut n = 0;
            while let Some(rec) = r.next() {
                rec.unwrap();
                n += 1;
            }
            n
        };
        assert_eq!(count(&plain), 20_000);
        assert_eq!(count(&gz), 20_000);
        assert!(is_gzip(gz.to_str().unwrap()).unwrap());
        // dropping a reader half way ends its thread instead of hanging
        let mut r = fastx_reader(gz.to_str().unwrap()).unwrap();
        r.next().unwrap().unwrap();
        drop(r);
        std::fs::remove_dir_all(&dir).ok();
    }
}
