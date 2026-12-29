/* huffbench file.mp3 [reps]
 *
 * Times MP3 Huffman decoding alone (bits to dequantised floats), one thread, MPEG-1 only.
 * A "stream" is one granule of one channel: its start is known from the side info,
 * so several streams can be decoded in one interleaved loop without speculation.
 *
 *   patch     port of the loop in patches/mp3-huffman-fast.patch, floats written directly
 *   lanes N   new loop: stores raw table entries, N streams at once, then SIMD to float.
 *             Tables with linbits have their own mode: the code alone gives the total length
 *             of a pair, so escapes need no branch and their values are extracted in SIMD.
 *
 * Every variant is checked against a plain reference decoder before it is timed.
 * Gains use global_gain only (no scalefactors): same work for every variant.
 * Huffman tables come from the patched libavcodec.a, so FFmpeg's LGPL applies. */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "libavcodec/mpegaudiodata.h"
#include "libavcodec/vlc.h"

#define INL static inline __attribute__((always_inline))
#define NOINL static __attribute__((noinline))
#define TB 11              /* table index bits */
#define GR 5               /* lookups per 64-bit load: 5 * 11 <= 57 */
#define EB 12              /* same, tables with linbits */
#define GE 2               /* 2 * 28 <= 57, longer pairs are misses */
#define PAD 4096
#define MAXBATCH 256

typedef struct {
    uint32_t pos, end;     /* bits in the compacted main data */
    uint16_t rs[3], bv;    /* pairs per region, total pairs */
    uint8_t tab[3], lin[3], c1;
    int16_t gain;
} Strm;

typedef struct { uint16_t strm, pair; int16_t x, y; } Esc;

static uint8_t *md;        /* main data, headers and side info removed */
static Strm *st;
static int nst, nframes, srate;

/* entry: bits 0-5 length, 6-9 x, 10-13 y, 14 sign x, 15 sign y; 0 = long code or escape.
 * The length is in the low 6 bits, so an entry is directly a shift count, and a sum of
 * entries gives the sum of lengths modulo 64. A 0 entry stalls the stream harmlessly. */
static uint16_t T[16][1 << TB] __attribute__((aligned(64)));
/* quads: bits 0-5 length, 6-9 magnitudes, 10-13 signs, first value in the lowest bit */
static uint16_t Q[2][1 << TB] __attribute__((aligned(64)));
/* linbits tables, by (VLC - 14, linbits): 0-5 total length, 6-9 x, 10-13 y; 0 = miss */
static uint16_t E[2][14][1 << EB] __attribute__((aligned(64)));
/* long codes: C1 by the first 11 bits gives a block of C2, indexed by the next 8.
 * Entries: 0-5 code length, 6-9 x, 10-13 y */
static uint16_t C1[14][2048], C2[1 << 18];
static float pow43[8208], gaintab[512], (*expval)[16];

INL uint64_t peek(uint32_t pos)
{
    uint64_t v;
    memcpy(&v, md + (pos >> 3), 8);
    return __builtin_bswap64(v) << (pos & 7);
}

/* one pair by walking FFmpeg's VLC tables; returns the length */
NOINL int pair_slow(uint64_t w, int l, int lin, int *v)
{
    const VLCElem *e = &ff_huff_vlc[l][w >> 57];
    int len = 0;
    while (e->len < 0) {
        int nb = -e->len;
        w <<= 7; len += 7;
        e = &ff_huff_vlc[l][e->sym + (w >> (64 - nb))];
    }
    w <<= e->len; len += e->len;
    v[0] = e->sym >> 5; v[1] = e->sym & 15;
    for (int i = 0; i < 2; i++) {
        if (v[i] == 15 && lin) { v[i] += w >> (64 - lin); w <<= lin; len += lin; }
        if (v[i]) { if (w >> 63) v[i] = -v[i]; w <<= 1; len++; }
    }
    return len;
}

static int quad_slow(uint64_t w, int t, int *v)
{
    const VLCElem *e = &ff_huff_quad_vlc[t].table[w >> (64 - ff_huff_quad_vlc[t].bits)];
    int len = e->len;
    w <<= len;
    for (int i = 0; i < 4; i++) {
        v[i] = e->sym >> (3 - i) & 1;
        if (v[i]) { if (w >> 63) v[i] = -1; w <<= 1; len++; }
    }
    return len;
}

static void init_tables(void)
{
    ff_mpegaudiodec_common_init_static();
    for (int l = 1; l < 16; l++)
        for (unsigned i = 0; i < 1 << TB; i++) {
            int v[2], len = pair_slow((uint64_t)i << (64 - TB), l, 0, v);
            int x = abs(v[0]), y = abs(v[1]);
            if (len > TB || (l >= 14 && (x == 15 || y == 15))) continue;
            T[l][i] = len | x << 6 | y << 10 | (v[0] < 0) << 14 | (v[1] < 0) << 15;
        }
    int blocks = 0;
    for (int l = 1; l < 14; l++)
        for (unsigned i = 0; i < 2048; i++) {
            C1[l][i] = blocks;
            for (unsigned j = 0; j < 256; j++) {
                uint64_t w = (uint64_t)(i << 8 | j) << 45;
                int v[2], len = pair_slow(w, l, 0, v);
                len -= !!v[0] + !!v[1];
                C2[blocks << 8 | j] = len > 19 ? 0 : len | abs(v[0]) << 6 | abs(v[1]) << 10;
            }
            /* keep the block only if some code of 11 bits or less does not cover it */
            if (T[l][i] == 0 && blocks < (1 << 10) - 1) blocks++;
        }
    if (blocks >= (1 << 10) - 1) abort();
    for (int l = 14; l < 16; l++) for (int lin = 1; lin < 14; lin++)
        for (unsigned i = 0; i < 1 << EB; i++) {
            /* the pattern after the code can turn a sign to 1, never change the length */
            int v[2], len = pair_slow((uint64_t)i << (64 - EB), l, 0, v), x = abs(v[0]), y = abs(v[1]);
            if (len - !!x - !!y > EB) continue;
            len += lin * ((x == 15) + (y == 15));
            if (len <= 28) E[l - 14][lin][i] = len | x << 6 | y << 10;
        }
    for (int t = 0; t < 2; t++)
        for (unsigned i = 0; i < 1 << TB; i++) {
            int v[4], e = quad_slow((uint64_t)i << (64 - TB), t, v);
            for (int k = 0; k < 4; k++) e |= !!v[k] << (6 + k) | (v[k] < 0) << (10 + k);
            Q[t][i] = e;
        }
    for (int i = 0; i < 8208; i++) pow43[i] = pow(i, 4.0 / 3);
    expval = aligned_alloc(64, sizeof(float) * 16 * 512);
    for (int g = 0; g < 512; g++) {
        gaintab[g] = pow(2, (g - 210) / 4.0);
        for (int i = 0; i < 16; i++) expval[g][i] = pow43[i] * gaintab[g];
    }
}

/* ---- index pass ---- */
static uint32_t gb(const uint8_t *p, int *pos, int n)
{
    uint32_t v = 0;
    while (n--) { v = v << 1 | (p[*pos >> 3] >> (7 - (*pos & 7)) & 1); ++*pos; }
    return v;
}

static int load(const char *name)
{
    static const int br[16] = {0,32,40,48,56,64,80,96,112,128,160,192,224,256,320,0};
    static const int sr[4] = {44100,48000,32000,0};
    static const uint8_t slen[2][16] = {{0,0,0,0,3,1,1,1,2,2,2,3,3,3,4,4},{0,1,2,3,0,1,2,3,1,2,3,1,2,3,2,3}};
    static const uint8_t sfg[4] = {6,5,5,5};
    FILE *f = fopen(name, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f), p = 0;
    rewind(f);
    uint8_t *d = calloc(1, sz + PAD);
    if (fread(d, 1, sz, f) != (size_t)sz) return -1;
    fclose(f);
    md = calloc(1, sz + PAD);
    st = calloc(sz / 24 + 8, 4 * sizeof *st);
    uint32_t mp = 0;
    if (!memcmp(d, "ID3", 3)) p = 10 + (d[6] << 21 | d[7] << 14 | d[8] << 7 | d[9]);
    while (p + 4 < sz) {
        const uint8_t *h = d + p;
        if (h[0] != 0xff || (h[1] & 0xfe) != 0xfa || !br[h[2] >> 4] || !sr[h[2] >> 2 & 3]) { p++; continue; }
        int sri = h[2] >> 2 & 3, nch = (h[3] >> 6) == 3 ? 1 : 2, crc = !(h[1] & 1);
        int flen = 144000 * br[h[2] >> 4] / sr[sri] + (h[2] >> 1 & 1), silen = nch == 2 ? 32 : 17;
        if (p + flen > sz) break;
        const uint8_t *si = h + 4 + 2 * crc;
        int bp = 0, body = flen - 4 - 2 * crc - silen;
        uint32_t mdb = gb(si, &bp, 9), scfsi[2] = {0};
        int ok = mdb <= mp && memcmp(si + silen, "Xing", 4) && memcmp(si + silen, "Info", 4);
        gb(si, &bp, nch == 2 ? 3 : 5);
        for (int c = 0; c < nch; c++) scfsi[c] = gb(si, &bp, 4);
        uint32_t cur = (mp - mdb) * 8;
        srate = sr[sri];
        Strm *base = st + nst;
        for (int g = 0; g < 2; g++) for (int c = 0; c < nch; c++) {
            Strm s = {0};
            int sel[3] = {0}, r0, r1, p2 = 0;
            int p23 = gb(si, &bp, 12), bv = gb(si, &bp, 9);
            s.gain = gb(si, &bp, 8);
            int sc = gb(si, &bp, 4), s1 = slen[0][sc], s2 = slen[1][sc];
            if (gb(si, &bp, 1)) {
                int bt = gb(si, &bp, 2), mix = gb(si, &bp, 1);
                sel[0] = gb(si, &bp, 5); sel[1] = gb(si, &bp, 5);
                gb(si, &bp, 9);
                r0 = 18; r1 = 288;
                p2 = bt == 2 ? (mix ? 17 : 18) * s1 + 18 * s2 : -1;
            } else {
                for (int i = 0; i < 3; i++) sel[i] = gb(si, &bp, 5);
                int a = gb(si, &bp, 4), b = gb(si, &bp, 3), l = a + b + 2;
                r0 = ff_band_index_long[sri][a + 1] >> (ff_band_index_long[sri][22] > 288);
                r1 = ff_band_index_long[sri][l > 22 ? 22 : l] >> (ff_band_index_long[sri][22] > 288);
                p2 = -1;
            }
            if (p2 < 0) {
                p2 = 0;
                for (int k = 0, b = 0; k < 4; k++)
                    for (int i = 0; i < sfg[k]; i++, b++)
                        if (!g || !(scfsi[c] >> (3 - k) & 1)) p2 += b < 11 ? s1 : s2;
            }
            gb(si, &bp, 2);                       /* preflag, scalefac_scale */
            s.c1 = gb(si, &bp, 1);
            if (bv > 288 || p2 > p23) ok = 0;
            s.bv = bv;
            if (r0 > bv) r0 = bv;
            if (r1 > bv) r1 = bv;
            s.rs[0] = r0; s.rs[1] = r1 - r0; s.rs[2] = bv - r1;
            for (int i = 0; i < 3; i++) { s.tab[i] = ff_mpa_huff_data[sel[i]][0]; s.lin[i] = ff_mpa_huff_data[sel[i]][1]; }
            s.pos = cur + p2; s.end = cur + p23; cur += p23;
            *base++ = s;
        }
        memcpy(md + mp, si + silen, body);
        mp += body;
        if (ok && cur <= mp * 8) { nst += 2 * nch; nframes++; }
        p += flen;
    }
    free(d);
    return nst ? 0 : -1;
}

/* ---- reference: one code at a time, integers ---- */
static int over;          /* streams whose big values run past the end */
static uint32_t ref_stream(const Strm *s, int16_t *o)
{
    uint32_t pos = s->pos;
    int i = 0, v[4];
    memset(o, 0, 576 * 2);
    for (int r = 0; r < 3; r++)
        for (int k = 0; k < s->rs[r]; k++, i += 2)
            if (s->tab[r]) {
                pos += pair_slow(peek(pos), s->tab[r], s->lin[r], v);
                o[i] = v[0]; o[i + 1] = v[1];
            }
    if (pos > s->end) over++;
    while (i <= 572 && pos < s->end) {
        int len = quad_slow(peek(pos), s->c1, v);
        if (pos + len > s->end) break;
        pos += len;
        for (int k = 0; k < 4; k++) o[i++] = v[k];
    }
    return pos;
}

/* ---- port of the FFmpeg patch ---- */
static uint16_t P[16][1 << TB], PQ[2][1024];
static void init_patch(void)
{
    for (int l = 1; l < 16; l++) for (int i = 0; i < 1 << TB; i++) {
        unsigned e = T[l][i], x = e >> 6 & 15, y = e >> 10 & 15;
        if (e && x < 15 && y < 15) P[l][i] = (e >> 14 & 1) << 15 | (e >> 15) << 14 | (e & 63) << 8 | x << 4 | y;
    }
    for (int t = 0; t < 2; t++) for (int i = 0; i < 1024; i++) {
        unsigned e = Q[t][i << (TB - 10)], m = 0;
        for (int k = 0; k < 4; k++) m |= (e >> (6 + k) & 1) << (3 - k) | (e >> (10 + k) & 1) << (15 - k);
        PQ[t][i] = m | (e & 63) << 8;
    }
}
INL void puts_(float *d, float v, uint32_t sign)
{
    uint32_t u;
    memcpy(&u, &v, 4); u ^= sign & 0x80000000u; memcpy(d, &u, 4);
}
NOINL void run_patch(int first, int n, float (*out)[608])
{
    int16_t ex[576];
    for (int q = 0; q < n; q++) {
        const Strm *s = st + first + q;
        float *o = out[q];
        uint32_t pos = s->pos, limit = s->end;
        int i = 0;
        for (int k = 0; k < 576; k++) ex[k] = s->gain;   /* the decoder has per-line exponents */
        __asm__ volatile("" : : "r"(ex) : "memory");
        for (int r = 0; r < 3; r++) {
            int j = s->rs[r], l = s->tab[r];
            const uint16_t *fast = P[l];
            if (!j) continue;
            if (!l) { memset(o + i, 0, j * 8); i += 2 * j; continue; }
            while (j > 0) {
                if (pos >= limit) goto done;
                uint64_t w = peek(pos);
                int c = j < GR ? j : GR;
                do {
                    unsigned e = fast[w >> (64 - TB)];
                    int len = e >> 8 & 15;
                    const float *t = expval[ex[i]];
                    if (!len) {
                        int v[2];
                        pos += pair_slow(peek(pos), l, s->lin[r], v);
                        for (int k = 0; k < 2; k++)
                            o[i + k] = copysignf(pow43[abs(v[k])] * gaintab[ex[i]], v[k]);
                        i += 2; j--;
                        break;
                    }
                    puts_(o + i, t[e >> 4 & 15], e << 16);
                    puts_(o + i + 1, t[e & 15], e << 17);
                    w <<= len; pos += len; i += 2; j--;
                } while (--c && pos < limit);
            }
        }
        int last = 0;
        while (i <= 572) {
            if (pos >= limit) { if (pos > limit && last) i -= 4; break; }
            last = 1;
            unsigned e = PQ[s->c1][peek(pos) >> 54];
            for (int k = 0; k < 4; k++) {
                float v = expval[ex[i + k]][1];
                uint32_t u; memcpy(&u, &v, 4);
                u &= -(e >> (3 - k) & 1);
                u ^= (e << (16 + k)) & 0x80000000u;
                memcpy(o + i + k, &u, 4);
            }
            pos += e >> 8 & 15; i += 4;
        }
done:
        memset(o + i, 0, (576 - i) * 4);
    }
}

/* ---- interleaved loop ---- */
typedef struct {
    uint16_t p[288 + 16], q[144 + 16];
    uint32_t u[288 + 16];              /* linbits regions: last 32 bits of each pair */
    uint32_t pos; int nq, r, done;     /* done: pairs decoded so far */
} Raw;
static Raw raw[MAXBATCH] __attribute__((aligned(64)));
static Esc esc[MAXBATCH * 288];
static int nesc;
static uint16_t scratch[512];
static uint32_t scratchu[512];

/* Streams wait here for the loop that suits their next region: 0 plain, 1 linbits. */
static uint16_t ready[2][MAXBATCH * 3];
static int rh[2], rt[2];

static void enqueue(const Strm *s, int i)
{
    Raw *r = raw + i;
    for (; r->r < 3; r->done += s->rs[r->r++]) {
        if (!s->rs[r->r]) continue;
        if (!s->tab[r->r]) continue;
        int m = s->lin[r->r] > 0;
        ready[m][rt[m]++] = i;
        return;
    }
}

typedef struct { uint32_t pos; uint16_t *o, *oe; uint32_t *u; const uint16_t *t; int s, l; } Lane;

/* a pair whose code and signs do not fit the first table, as a T entry */
INL unsigned long_code(uint64_t w, int l)
{
    unsigned e = C2[C1[l][w >> 53] << 8 | (w >> 45 & 255)];
    unsigned nx = (e >> 6 & 15) != 0, ny = (e >> 10 & 15) != 0, sx, sy;
    w = w << (e & 63);
    sx = w >> 63 & nx; w <<= nx;
    sy = w >> 63 & ny;
    return e + nx + ny + (sx << 14) + (sy << 15);
}

NOINL void miss_linbits(Lane *L, const Strm *st0)
{
    int v[2], r = raw[L->s].r;
    L->pos += pair_slow(peek(L->pos), st0[L->s].tab[r], st0[L->s].lin[r], v);
    *L->o = 0; *L->u = 0;
    esc[nesc++] = (Esc){ L->s, L->o - raw[L->s].p, v[0], v[1] };
    L->o++; L->u++;
}

/* Finish regions with few pairs left; load a region with a full group. 0 = none ready. */
NOINL int next_region(Lane *L, const Strm *st0, const int m)
{
    const int G = m ? GE : GR;
    for (;;) {
        while (L->s >= 0 && L->o < L->oe) {
            if (L->oe - L->o >= G) return 1;
            uint64_t w = peek(L->pos);
            unsigned e = m ? L->t[w >> (64 - EB)] : L->t[w >> (64 - TB)];
            if (!e && m) { miss_linbits(L, st0); continue; }
            if (!e) e = long_code(w, L->l);
            *L->o++ = e; L->pos += e & 63;
            if (m) *L->u++ = w >> (-e & 63);
        }
        if (L->s >= 0) {
            Raw *r = raw + L->s;
            r->pos = L->pos; r->done = L->oe - r->p; r->r++;
            enqueue(st0 + L->s, L->s);
        }
        if (rh[m] == rt[m]) { L->s = -2; return 0; }
        L->s = ready[m][rh[m]++];
        Raw *r = raw + L->s;
        const Strm *s = st0 + L->s;
        L->pos = r->pos; L->o = r->p + r->done; L->oe = L->o + s->rs[r->r]; L->u = r->u + r->done;
        L->l = s->tab[r->r];
        L->t = m ? E[L->l - 14][s->lin[r->r]] : T[L->l];
    }
}

INL void pairs_mode(const Strm *st0, const int N, const int m)
{
    const int G = m ? GE : GR, B = m ? EB : TB;
    Lane L[8];
    int live = 0;
    for (int l = 0; l < N; l++) { L[l].s = -1; live += next_region(&L[l], st0, m); }
    while (live) {
        int g = 1000;
        for (int l = 0; l < N; l++) {
            if (L[l].s == -2)
                L[l] = (Lane){ 0, scratch, scratch + 300, scratchu, m ? E[1][4] : T[1], -2, 1 };
            int r = L[l].oe - L[l].o;
            if (r < g) g = r;
        }
        g /= G;
        uint32_t pos[8]; uint16_t *o[8]; const uint16_t *t[8]; uint32_t *u[8];
#pragma GCC unroll 8
        for (int l = 0; l < N; l++) { pos[l] = L[l].pos; o[l] = L[l].o; t[l] = L[l].t; u[l] = L[l].u; }
        do {
            uint64_t w[8]; uint32_t sum[8], e[8];
#pragma GCC unroll 8
            for (int l = 0; l < N; l++) { w[l] = peek(pos[l]); sum[l] = 0; }
#pragma GCC unroll 8
            for (int k = 0; k < G; k++)
#pragma GCC unroll 8
                for (int l = 0; l < N; l++) {
                    e[l] = t[l][w[l] >> (64 - B)];
                    o[l][k] = e[l];
                    if (m) u[l][k] = w[l] >> (-e[l] & 63);
                    w[l] = w[l] << (e[l] & 63);
                    sum[l] += e[l];
                }
#pragma GCC unroll 8
            for (int l = 0; l < N; l++) {
                pos[l] += sum[l] & 63;
                if (__builtin_expect(!e[l], 0)) {
                    /* entries after the first miss are 0 too and added nothing to sum */
                    int k = 0;
#pragma GCC unroll 8
                    for (int i = 0; i < G - 1; i++) k += o[l][i] != 0;
                    o[l] += k;
                    if (m) {
                        if (L[l].s < 0) continue;
                        L[l].pos = pos[l]; L[l].o = o[l]; L[l].u = u[l] + k;
                        miss_linbits(&L[l], st0);
                        pos[l] = L[l].pos; o[l] = L[l].o; u[l] = L[l].u;
                    } else {
                        unsigned x = long_code(peek(pos[l]), L[l].l);
                        *o[l]++ = x;
                        pos[l] += x & 63;
                    }
                } else {
                    o[l] += G;
                    if (m) u[l] += G;
                }
            }
        } while (--g);
#pragma GCC unroll 8
        for (int l = 0; l < N; l++) { L[l].pos = pos[l]; L[l].o = o[l]; L[l].u = u[l]; }
        for (int l = 0; l < N; l++)
            if (L[l].s >= 0 && L[l].oe - L[l].o < G && !next_region(&L[l], st0, m)) live--;
    }
}

INL void pairs_N(int first, int n, const int N)
{
    const Strm *st0 = st + first;
    rh[0] = rh[1] = rt[0] = rt[1] = 0;
    for (int s = 0; s < n; s++) {
        raw[s].pos = st0[s].pos; raw[s].r = raw[s].done = 0;
        enqueue(st0 + s, s);
    }
    while (rh[0] < rt[0] || rh[1] < rt[1]) {
        if (rh[1] < rt[1]) pairs_mode(st0, N, 1);
        if (rh[0] < rt[0]) pairs_mode(st0, N, 0);
    }
}

typedef struct { uint32_t pos, end; uint16_t *o, *oe; const uint16_t *t; int s; } QLane;
/* The group before o ended the stream: count the quads that fit, then take a new stream. */
NOINL int next_quads(QLane *L, int first, int n, int *nexts, uint32_t gpos)
{
    if (L->s >= 0) {
        uint16_t *b = L->o - GR;
        int k = 0;
        while (k < GR && b + k < L->oe && gpos + (b[k] & 63) <= L->end) gpos += b[k++] & 63;
        raw[L->s].nq = b + k - raw[L->s].q;
    }
    while (*nexts < n) {
        int s = (*nexts)++, max = (576 - 2 * st[first + s].bv) / 4;
        if (raw[s].pos >= st[first + s].end || !max) { raw[s].nq = 0; continue; }
        *L = (QLane){ raw[s].pos, st[first + s].end, raw[s].q, raw[s].q + max, Q[st[first + s].c1], s };
        return 1;
    }
    *L = (QLane){ 0, ~0u, scratch, scratch + 400, Q[1], -2 };
    return 0;
}

INL void quads_N(int first, int n, const int N)
{
    QLane L[8];
    int nexts = 0, live = 0;
#pragma GCC unroll 8
    for (int l = 0; l < N; l++) { L[l].s = -1; live += next_quads(&L[l], first, n, &nexts, 0); }
    while (live) {
        uint64_t w[8]; uint32_t sum[8];
#pragma GCC unroll 8
        for (int l = 0; l < N; l++) { w[l] = peek(L[l].pos); sum[l] = 0; }
#pragma GCC unroll 8
        for (int k = 0; k < GR; k++)
#pragma GCC unroll 8
            for (int l = 0; l < N; l++) {
                unsigned e = L[l].t[w[l] >> (64 - TB)];
                L[l].o[k] = e;
                w[l] = w[l] << (e & 63);
                sum[l] += e;
            }
#pragma GCC unroll 8
        for (int l = 0; l < N; l++) {
            uint32_t p0 = L[l].pos;
            L[l].pos += sum[l] & 63; L[l].o += GR;
            if (L[l].pos >= L[l].end || L[l].o >= L[l].oe) {
                int was = L[l].s >= 0;
                live -= was - (next_quads(&L[l], first, n, &nexts, p0));
            }
        }
    }
}

/* raw entries to floats, 8 pairs or 2 quads at a time */
INL __m256 sgn(__m256i v, int sh) { return _mm256_castsi256_ps(_mm256_and_si256(_mm256_slli_epi32(v, sh), _mm256_set1_epi32(0x80000000))); }
NOINL void to_float(int first, int n, float (*out)[608])
{
    const __m256 lo = _mm256_loadu_ps(pow43), hi = _mm256_loadu_ps(pow43 + 8);
    const __m256i m15 = _mm256_set1_epi32(15);
    float gl[592 + 16];
    for (int s = 0; s < n; s++) {
        const Raw *r = raw + s;
        float *o = out[s];
        int bv = st[first + s].bv, i;
        for (i = 0; i < 576; i += 8) _mm256_storeu_ps(gl + i, _mm256_set1_ps(gaintab[st[first + s].gain]));
        __asm__ volatile("" : : "r"(gl) : "memory");
        for (int g = 0, a = 0; g < 3; a += st[first + s].rs[g++]) {
            const int b = a + st[first + s].rs[g], lin = st[first + s].lin[g];
            if (a == b) continue;
            if (!st[first + s].tab[g]) { memset(o + 2 * a, 0, (b - a) * 8); continue; }
            const __m256i vl = _mm256_set1_epi32(lin), lm = _mm256_set1_epi32((1 << lin) - 1);
            const __m256i one = _mm256_set1_epi32(1), z = _mm256_setzero_si256();
            for (i = a; i < b; i += 8) {
                __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(r->p + i)));
                __m256i xi = _mm256_and_si256(_mm256_srli_epi32(v, 6), m15), yi = _mm256_and_si256(_mm256_srli_epi32(v, 10), m15);
                __m256 x, y;
                if (lin) {   /* bits of the pair, from the last: sign y, linbits y, sign x, linbits x */
                    __m256i u = _mm256_loadu_si256((const __m256i *)(r->u + i));
                    __m256i ny = _mm256_andnot_si256(_mm256_cmpeq_epi32(yi, z), one), nx = _mm256_andnot_si256(_mm256_cmpeq_epi32(xi, z), one);
                    __m256i ey = _mm256_cmpeq_epi32(yi, m15), ex = _mm256_cmpeq_epi32(xi, m15);
                    __m256i sy = _mm256_and_si256(u, ny);
                    u = _mm256_srlv_epi32(u, ny);
                    yi = _mm256_add_epi32(yi, _mm256_and_si256(_mm256_and_si256(u, lm), ey));
                    u = _mm256_srlv_epi32(u, _mm256_and_si256(ey, vl));
                    __m256i sx = _mm256_and_si256(u, nx);
                    u = _mm256_srlv_epi32(u, nx);
                    xi = _mm256_add_epi32(xi, _mm256_and_si256(_mm256_and_si256(u, lm), ex));
                    x = _mm256_xor_ps(_mm256_i32gather_ps(pow43, xi, 4), sgn(sx, 31));
                    y = _mm256_xor_ps(_mm256_i32gather_ps(pow43, yi, 4), sgn(sy, 31));
                } else {
                    x = _mm256_blendv_ps(_mm256_permutevar8x32_ps(lo, xi), _mm256_permutevar8x32_ps(hi, xi), _mm256_castsi256_ps(_mm256_slli_epi32(xi, 28)));
                    y = _mm256_blendv_ps(_mm256_permutevar8x32_ps(lo, yi), _mm256_permutevar8x32_ps(hi, yi), _mm256_castsi256_ps(_mm256_slli_epi32(yi, 28)));
                    x = _mm256_xor_ps(x, sgn(v, 17)); y = _mm256_xor_ps(y, sgn(v, 16));
                }
                __m256 c = _mm256_unpacklo_ps(x, y), d = _mm256_unpackhi_ps(x, y);
                _mm256_storeu_ps(o + 2 * i, _mm256_mul_ps(_mm256_permute2f128_ps(c, d, 0x20), _mm256_loadu_ps(gl + 2 * i)));
                _mm256_storeu_ps(o + 2 * i + 8, _mm256_mul_ps(_mm256_permute2f128_ps(c, d, 0x31), _mm256_loadu_ps(gl + 2 * i + 8)));
            }
        }
        const __m256i ms = _mm256_setr_epi32(25, 24, 23, 22, 25, 24, 23, 22), ss = _mm256_setr_epi32(21, 20, 19, 18, 21, 20, 19, 18);
        for (i = 0; i < r->nq; i += 2) {
            __m256i v = _mm256_setr_m128i(_mm_set1_epi32(r->q[i]), _mm_set1_epi32(r->q[i + 1]));
            __m256 m = _mm256_castsi256_ps(_mm256_srai_epi32(_mm256_sllv_epi32(v, ms), 31));
            __m256 g = _mm256_xor_ps(_mm256_loadu_ps(gl + 2 * bv + 4 * i), sgn(_mm256_sllv_epi32(v, ss), 0));
            _mm256_storeu_ps(o + 2 * bv + 4 * i, _mm256_and_ps(m, g));
        }
        i = 2 * bv + 4 * r->nq;
        if (i < 576) memset(o + i, 0, (576 - i) * 4);
    }
    for (int k = 0; k < nesc; k++) {
        float gn = gaintab[st[first + esc[k].strm].gain], *o = out[esc[k].strm] + 2 * esc[k].pair;
        o[0] = copysignf(pow43[abs(esc[k].x)] * gn, esc[k].x);
        o[1] = copysignf(pow43[abs(esc[k].y)] * gn, esc[k].y);
    }
}

#define DEF(N) NOINL void huff_##N(int f, int n) { nesc = 0; pairs_N(f, n, N); quads_N(f, n, N); }
DEF(1) DEF(2) DEF(3) DEF(4) DEF(5) DEF(6) DEF(8)

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
static float out[MAXBATCH][608] __attribute__((aligned(64)));

static int check(void (*h)(int, int), int batch)
{
    int16_t ref[576];
    int bad = 0;
    for (int f = 0; f < nst; f += batch) {
        int n = nst - f < batch ? nst - f : batch;
        if (h) { h(f, n); to_float(f, n, out); } else run_patch(f, n, out);
        for (int s = 0; s < n; s++) {
            ref_stream(st + f + s, ref);
            for (int i = 0; i < 576; i++) {
                float r = copysignf(pow43[abs(ref[i])] * gaintab[st[f + s].gain], ref[i]);
                if (r != out[s][i]) { bad++; break; }
            }
        }
    }
    return bad;
}

int main(int argc, char **argv)
{
    static const struct { const char *name; void (*h)(int, int); int batch; } V[] = {
        {"patch", 0, 64}, {"1 lane", huff_1, 64}, {"2 lanes", huff_2, 64}, {"3 lanes", huff_3, 64}, {"4 lanes", huff_4, 64},
        {"5 lanes", huff_5, 64}, {"6 lanes", huff_6, 64}, {"8 lanes", huff_8, 64},
        {"4 lanes, 1 frame", huff_4, 4}, {"4 lanes, 4 frames", huff_4, 16} };
    enum { NV = sizeof V / sizeof *V };
    double best[NV][2];
    int reps = argc > 2 ? atoi(argv[2]) : 15, exact = 0, bad = 0;
    int16_t tmp[576];
    if (argc < 2) return 2;
    init_tables(); init_patch();
    if (load(argv[1])) { fprintf(stderr, "no usable MPEG-1 layer III data in %s\n", argv[1]); return 1; }
    long pairs = 0;
    for (int i = 0; i < nst; i++) { exact += ref_stream(st + i, tmp) == st[i].end; pairs += st[i].bv; }
    printf("%s: %d frames, %d streams, %.1f%% end exactly on part2_3_length, %d overruns, %.0f pairs/stream\n",
           argv[1], nframes, nst, 100.0 * exact / nst, over, (double)pairs / nst);
    for (int v = 0; v < NV; v++) {
        int b = check(V[v].h, V[v].batch);
        if (b) { printf("  %s: %d STREAMS DIFFER\n", V[v].name, b); bad = 1; }
        best[v][0] = best[v][1] = 1e30;
    }
    for (int r = 0; r < reps; r++)        /* variants take turns, so drift hits all of them */
        for (int v = 0; v < NV; v++) {
            double th = 0, t0 = now();
            for (int f = 0; f < nst; f += V[v].batch) {
                int n = nst - f < V[v].batch ? nst - f : V[v].batch;
                if (V[v].h) V[v].h(f, n); else run_patch(f, n, out);
            }
            th = now() - t0;
            t0 = now();
            for (int f = 0; f < nst; f += V[v].batch) {
                int n = nst - f < V[v].batch ? nst - f : V[v].batch;
                if (V[v].h) V[v].h(f, n); else run_patch(f, n, out);
                if (V[v].h) to_float(f, n, out);
            }
            double t = now() - t0;
            if (th < best[v][0]) best[v][0] = th;
            if (t < best[v][1]) best[v][1] = t;
        }
    printf("  %-18s %12s %14s %9s\n", "", "bits ns/frm", "to float ns/frm", "vs patch");
    for (int v = 0; v < NV; v++)
        printf("  %-18s %12.0f %14.0f %8.2fx\n", V[v].name, best[v][0] / nframes, best[v][1] / nframes, best[0][1] / best[v][1]);
    return bad;
}
