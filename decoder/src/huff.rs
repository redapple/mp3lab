//! Interleaved Huffman decoding. See `bench/huffbench.c` for the measurements behind it.
//!
//! The side info gives the first bit of every granule/channel ("stream"), so several streams
//! are decoded in one loop, which hides the latency of the table lookups. The loop only stores
//! table entries; `dequant` turns them into floats.

use crate::BATCH;
use crate::tables::*;

pub const LANES: usize = 4;
const BITS: u32 = 11;
const GROUP: usize = 5; // lookups per 64-bit load, 5 * 11 <= 57
const LBITS: u32 = 12; // tables with linbits
const LGROUP: usize = 2;
const LMAX: u32 = 28; // longest pair in those tables, 2 * 28 <= 57
/// Bytes that must be readable after the main data: damaged big values can run
/// 288 * 47 bits past their end.
pub const PAD: usize = 1792;

pub struct Tables {
    /// Pairs: bits 0-5 length, 6-9 x, 10-13 y, 14 sign of x, 15 sign of y. An entry is directly
    /// a shift count, and lengths can be summed without masking. 0 means that the pair needs
    /// more bits; it also stops the stream where it is.
    plain: [[u16; 1 << BITS]; 14],
    /// Quads: bits 0-5 length, 6-9 magnitudes, 10-13 signs.
    quad: [[u16; 1 << BITS]; 2],
    /// Pairs, by (table - 14, linbits): bits 0-5 length with linbits and signs, 6-9 x, 10-13 y.
    linbits: [[[u16; 1 << LBITS]; 14]; 2],
    /// Any code, signs left out, in two steps: by the first 11 bits, then by the next 8 if the
    /// top bit is set, in the block that the other bits give. Bits 0-4 length, 5-8 y, 9-12 x.
    code1: [[u16; 1 << BITS]; 16],
    code2: Vec<[u16; 256]>,
}

impl Tables {
    pub fn new() -> Box<Tables> {
        // SAFETY: zeroed integers and Vecs built below; the Vecs are written before any read.
        let mut t: Box<Tables> = unsafe {
            let mut b = Box::<Tables>::new_uninit();
            let p = b.as_mut_ptr();
            std::ptr::write_bytes(&raw mut (*p).plain, 0, 1);
            std::ptr::write_bytes(&raw mut (*p).quad, 0, 1);
            std::ptr::write_bytes(&raw mut (*p).linbits, 0, 1);
            std::ptr::write_bytes(&raw mut (*p).code1, 0, 1);
            std::ptr::write(&raw mut (*p).code2, Vec::new());
            b.assume_init()
        };
        let mut at = 0;
        for k in 0..15 {
            let mut code = 0u64;
            for _ in 0..=HUFF_COUNT_M1[k] {
                // codes are in increasing order, `code` is left-aligned on 19 bits
                let len = HUFF_LEN[at] as u32;
                let e = len as u16 | (HUFF_SYM[at] as u16) << 5;
                let first = code as usize;
                code += 1 << (19 - len);
                if len <= BITS {
                    t.code1[k + 1][first >> 8..code as usize >> 8].fill(e);
                } else {
                    let block = &mut t.code1[k + 1][first >> 8];
                    if *block == 0 {
                        *block = 0x8000 | t.code2.len() as u16;
                        t.code2.push([0; 256]);
                    }
                    let start = first & 255;
                    t.code2[(*block & 0x7fff) as usize][start..start + (1 << (19 - len))].fill(e);
                }
                at += 1;
            }
        }
        for k in 1..14 {
            for i in 0..1u32 << BITS {
                let (e, len) = t.pair(k, i << (32 - BITS));
                if len <= BITS {
                    t.plain[k][i as usize] = e;
                }
            }
        }
        for k in 0..2 {
            for sym in 0..16u32 {
                let (code, len) = (QUAD_CODE[k][sym as usize] as u32, QUAD_LEN[k][sym as usize] as u32);
                let first = (code << (BITS - len)) as usize;
                for i in first..first + (1 << (BITS - len)) {
                    let (w, mut n, mut e) = ((i as u32) << (32 - BITS), len, 0);
                    for v in 0..4 {
                        if sym >> (3 - v) & 1 != 0 {
                            e |= 1 << (6 + v) | (w << n >> 31) << (10 + v);
                            n += 1;
                        }
                    }
                    t.quad[k][i] = (e | n) as u16;
                }
            }
        }
        for s in &HUFF_SELECT[16..] {
            let (k, lin) = (s[0] as usize, s[1] as u32);
            for i in 0..1u32 << LBITS {
                let (x, y, len) = t.code(k, i << (32 - LBITS));
                let total = pair_len(x, y, len, lin);
                if len <= LBITS && total <= LMAX {
                    t.linbits[k - 14][lin as usize][i as usize] = (total | x << 6 | y << 10) as u16;
                }
            }
        }
        t
    }

    /// (x, y, length of the code alone)
    #[inline(always)]
    fn code(&self, table: usize, w: u32) -> (u32, u32, u32) {
        let mut e = self.code1[table][(w >> (32 - BITS)) as usize] as u32;
        if e & 0x8000 != 0 {
            e = self.code2[(e & 0x7fff) as usize][(w >> 13 & 255) as usize] as u32;
        }
        (e >> 9 & 15, e >> 5 & 15, e & 31)
    }

    /// An entry for `plain`, and its length, which can be more than the table holds.
    #[inline(always)]
    fn pair(&self, table: usize, w: u32) -> (u16, u32) {
        let (x, y, len) = self.code(table, w);
        let (nx, ny) = ((x != 0) as u32, (y != 0) as u32);
        let sx = w << len >> 31 & nx;
        let sy = w << (len + nx) >> 31 & ny;
        let n = len + nx + ny;
        ((n | x << 6 | y << 10 | sx << 14 | sy << 15) as u16, n)
    }
}

#[inline(always)]
fn pair_len(x: u32, y: u32, code: u32, lin: u32) -> u32 {
    code + (x != 0) as u32 + (y != 0) as u32 + ((x == 15) as u32 + (y == 15) as u32) * lin
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Stream {
    pub pairs: [u16; 288 + 16],
    pub quads: [u16; 144 + 16],
    /// Linbits regions: the last 32 bits of each pair.
    pub tails: [u32; 288 + 16],
    pub pos: u32,
    pub end: u32,
    pub regions: [u16; 3], // in pairs
    pub table: [u8; 3],
    pub linbits: [u8; 3],
    pub quad_table: u8,
    /// Lines wanted: 576, or less if the caller has cut `regions` and drops the rest.
    pub lines: u16,
    /// Leave this stream out: its lines are not needed.
    pub skip: bool,
    pub nb_quads: u16,
    pub nb_pairs: u16, // decoded so far
    region: u8,
    /// Set by `decode` when the data does not end where it should.
    pub bad: bool,
}

impl Stream {
    pub const EMPTY: Stream = Stream {
        pairs: [0; 304], quads: [0; 160], tails: [0; 304], pos: 0, end: 0, regions: [0; 3], table: [0; 3],
        linbits: [0; 3], quad_table: 0, lines: 576, skip: false, nb_quads: 0, nb_pairs: 0, region: 0, bad: false,
    };
}

#[inline(always)]
unsafe fn peek(buf: *const u8, pos: u32) -> u64 {
    unsafe { u64::from_be(buf.add(pos as usize >> 3).cast::<u64>().read_unaligned()) << (pos & 7) }
}

struct Queue {
    ids: [u8; BATCH * 3],
    head: usize,
    len: usize,
}

hot! {
/// Queues the stream for the loop that its next region needs.
fn enqueue(q: &mut [Queue; 2], s: &mut Stream, id: usize) {
    while s.region < 3 {
        let r = s.region as usize;
        if s.regions[r] != 0 && s.table[r] != 0 {
            let q = &mut q[(s.linbits[r] > 0) as usize];
            q.ids[q.len] = id as u8;
            q.len += 1;
            return;
        }
        s.nb_pairs += s.regions[r];
        s.region += 1;
    }
}
}

#[derive(Clone, Copy)]
struct Lane {
    pos: u32,
    left: i32, // pairs left in the region
    out: *mut u16,
    tail: *mut u32,
    tab: *const u16,
    id: usize, // IDLE if none
}
const IDLE: usize = usize::MAX;

hot! {
/// Decodes up to `BATCH` streams. Memory use is bounded whatever the data, given `PAD`
/// readable bytes after each stream's end.
///
/// # Safety
/// `buf` must be readable from each `pos / 8` to `end / 8 + PAD`, and region sizes must add up
/// to at most 288.
pub unsafe fn decode(t: &Tables, st: &mut [Stream], buf: *const u8) {
    debug_assert!(st.len() <= BATCH);
    let empty = || Queue { ids: [0; BATCH * 3], head: 0, len: 0 };
    let mut q = [empty(), empty()];
    for (i, s) in st.iter_mut().enumerate() {
        s.region = 0;
        s.nb_pairs = 0;
        s.nb_quads = 0;
        if !s.bad && !s.skip {
            enqueue(&mut q, s, i);
        }
    }
    unsafe {
        while q[0].head < q[0].len || q[1].head < q[1].len {
            if q[1].head < q[1].len {
                pairs::<LGROUP, LBITS, true>(t, st, buf, &mut q);
            }
            if q[0].head < q[0].len {
                pairs::<GROUP, BITS, false>(t, st, buf, &mut q);
            }
        }
        quads(t, st, buf);
    }
}
}

hot! {
/// Reads a pair whose entry is 0.
#[inline(never)]
unsafe fn long_pair<const LIN: bool>(t: &Tables, st: &[Stream], buf: *const u8, l: &mut Lane) {
    unsafe {
        let s = &*st.as_ptr().add(l.id);
        let r = s.region as usize;
        let w = peek(buf, l.pos);
        let len;
        if LIN {
            let (x, y, n) = t.code(s.table[r] as usize, (w >> 32) as u32);
            len = pair_len(x, y, n, s.linbits[r] as u32);
            *l.tail = (w >> (64 - len)) as u32;
            *l.out = (x << 6 | y << 10) as u16;
        } else {
            let (e, n) = t.pair(s.table[r] as usize, (w >> 32) as u32);
            len = n;
            *l.out = e;
        }
        l.tail = l.tail.add(1);
        l.out = l.out.add(1);
        l.pos += len;
        l.left -= 1;
    }
}
}

hot! {
/// Finishes a region with less than a group left, then loads the next one. False if there is
/// none for this loop.
#[inline(never)]
unsafe fn next_region<const G: usize, const B: u32, const LIN: bool>(
    t: &Tables, st: &mut [Stream], buf: *const u8, q: &mut [Queue; 2], l: &mut Lane,
) -> bool {
    unsafe {
        loop {
            if l.id != IDLE {
                while l.left > 0 {
                    if l.left >= G as i32 {
                        return true;
                    }
                    let w = peek(buf, l.pos);
                    let e = *l.tab.add((w >> (64 - B)) as usize);
                    if e == 0 {
                        long_pair::<LIN>(t, st, buf, l);
                        continue;
                    }
                    *l.out = e;
                    if LIN {
                        *l.tail = (w >> ((e as u32).wrapping_neg() & 63)) as u32;
                    }
                    l.out = l.out.add(1);
                    l.tail = l.tail.add(1);
                    l.pos += e as u32 & 63;
                    l.left -= 1;
                }
                let s = &mut st[l.id];
                s.pos = l.pos;
                s.nb_pairs += s.regions[s.region as usize];
                s.region += 1;
                enqueue(q, s, l.id);
            }
            let mine = &mut q[LIN as usize];
            if mine.head == mine.len {
                l.id = IDLE;
                return false;
            }
            l.id = mine.ids[mine.head] as usize;
            mine.head += 1;
            let s = &mut st[l.id];
            let r = s.region as usize;
            l.pos = s.pos;
            l.left = s.regions[r] as i32;
            l.out = s.pairs.as_mut_ptr().add(s.nb_pairs as usize);
            l.tail = s.tails.as_mut_ptr().add(s.nb_pairs as usize);
            l.tab = if LIN {
                t.linbits[s.table[r] as usize - 14][s.linbits[r] as usize].as_ptr()
            } else {
                t.plain[s.table[r] as usize].as_ptr()
            };
        }
    }
}
}

hot! {
unsafe fn pairs<const G: usize, const B: u32, const LIN: bool>(
    t: &Tables, st: &mut [Stream], buf: *const u8, q: &mut [Queue; 2],
) {
    use std::ptr::{null, null_mut};
    let mut idle_out = [0u16; 304];
    let mut idle_tail = [0u32; 304];
    let idle_tab = if LIN { t.linbits[1][4].as_ptr() } else { t.plain[1].as_ptr() };
    let mut lanes = [Lane { pos: 0, left: 0, out: null_mut(), tail: null_mut(), tab: null(), id: IDLE }; LANES];
    let mut live = 0;
    unsafe {
        for l in &mut lanes {
            live += next_region::<G, B, LIN>(t, st, buf, q, l) as usize;
        }
        while live > 0 {
            let mut n = 288;
            for l in &mut lanes {
                if l.id == IDLE {
                    l.pos = 0;
                    l.out = idle_out.as_mut_ptr();
                    l.tail = idle_tail.as_mut_ptr();
                    l.tab = idle_tab;
                } else {
                    n = n.min(l.left);
                }
            }
            n /= G as i32;
            for l in &mut lanes {
                l.left -= n * G as i32; // misses give back what they do not use
            }
            let mut pos = lanes.map(|l| l.pos);
            let mut out = lanes.map(|l| l.out);
            let mut tail = lanes.map(|l| l.tail);
            let tab = lanes.map(|l| l.tab);
            loop {
                let mut w = pos.map(|p| peek(buf, p));
                let mut sum = [0u32; LANES];
                let mut e = [0u16; LANES];
                for k in 0..G {
                    for i in 0..LANES {
                        let v = *tab[i].add((w[i] >> (64 - B)) as usize);
                        *out[i].add(k) = v;
                        if LIN {
                            *tail[i].add(k) = (w[i] >> ((v as u32).wrapping_neg() & 63)) as u32;
                        }
                        w[i] <<= v as u32 & 63;
                        sum[i] = sum[i].wrapping_add(v as u32);
                        e[i] = v;
                    }
                }
                for i in 0..LANES {
                    pos[i] += sum[i] & 63;
                    if e[i] == 0 && lanes[i].id != IDLE {
                        // the entries after the first 0 are 0 as well
                        let mut k = 0;
                        for j in 0..G - 1 {
                            k += (*out[i].add(j) != 0) as usize;
                        }
                        let l = &mut lanes[i];
                        l.pos = pos[i];
                        l.out = out[i].add(k);
                        l.tail = tail[i].add(k);
                        l.left += (G - k) as i32;
                        long_pair::<LIN>(t, st, buf, l);
                        pos[i] = l.pos;
                        out[i] = l.out;
                        tail[i] = l.tail;
                    } else {
                        out[i] = out[i].add(G);
                        tail[i] = tail[i].add(G);
                    }
                }
                n -= 1;
                if n == 0 {
                    break;
                }
            }
            for i in 0..LANES {
                let l = &mut lanes[i];
                l.pos = pos[i];
                l.out = out[i];
                l.tail = tail[i];
                if l.id != IDLE && l.left < G as i32 {
                    live -= !next_region::<G, B, LIN>(t, st, buf, q, l) as usize;
                }
            }
        }
    }
}
}

#[derive(Clone, Copy)]
struct QLane {
    pos: u32,
    end: u32,
    out: *mut u16,
    stop: *mut u16,
    tab: *const u16,
    id: usize,
}

hot! {
/// Decodes quads up to the end of each stream.
unsafe fn quads(t: &Tables, st: &mut [Stream], buf: *const u8) {
    let mut idle_out = [0u16; 160];
    let idle = {
        let p = idle_out.as_mut_ptr();
        QLane { pos: 0, end: u32::MAX, out: p, stop: unsafe { p.add(144) }, tab: t.quad[1].as_ptr(), id: IDLE }
    };
    let mut next = 0;
    let mut live = 0;
    let mut lanes = [idle; LANES];
    let mut take = |st: &mut [Stream], live: &mut usize| {
        while next < st.len() {
            let s = &mut st[next];
            next += 1;
            if s.skip {
                continue;
            }
            // whole granules round down, cut ones up
            let left = (s.lines as usize).saturating_sub(2 * s.nb_pairs as usize);
            let max = if s.lines == 576 { left / 4 } else { left.div_ceil(4) };
            s.bad |= s.pos > s.end;
            if !s.bad && max > 0 && s.pos < s.end {
                *live += 1;
                let out = s.quads.as_mut_ptr();
                let tab = t.quad[s.quad_table as usize].as_ptr();
                return QLane { pos: s.pos, end: s.end, out, stop: unsafe { out.add(max) }, tab, id: next - 1 };
            }
        }
        idle
    };
    for l in &mut lanes {
        *l = take(st, &mut live);
    }
    unsafe {
        while live > 0 {
            let mut w = lanes.map(|l| peek(buf, l.pos));
            let mut sum = [0u32; LANES];
            for k in 0..GROUP {
                for i in 0..LANES {
                    let v = *lanes[i].tab.add((w[i] >> (64 - BITS)) as usize);
                    *lanes[i].out.add(k) = v;
                    w[i] <<= v as u32 & 63;
                    sum[i] = sum[i].wrapping_add(v as u32);
                }
            }
            for i in 0..LANES {
                let l = &mut lanes[i];
                let (mut p, mut o) = (l.pos, l.out);
                l.pos += sum[i] & 63;
                l.out = o.add(GROUP);
                if l.pos >= l.end || l.out >= l.stop {
                    if l.id != IDLE {
                        let s = &mut st[l.id];
                        while p < l.end && o < l.stop {
                            p += *o as u32 & 63;
                            o = o.add(1);
                        }
                        // a last quad past the end is dropped, unless it fills the granule
                        if p > l.end && (o < l.stop || s.lines != 576) {
                            o = o.sub(1);
                        }
                        s.nb_quads = o.offset_from(s.quads.as_ptr()) as u16;
                        live -= 1;
                    }
                    *l = take(st, &mut live);
                }
            }
        }
    }
}
}
