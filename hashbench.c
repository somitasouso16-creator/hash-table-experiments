/*
 * hashbench.c  -  Hash table experiments for our "Project for Paper"
 *
 * Experiment A (sub-problem 1): chaining vs linear probing at load 0.5 / 0.7 / 0.9
 * Experiment B (sub-problem 2): 3 hash functions x 2 kinds of keys (linear probing)
 * Experiment C (sub-problem 3): a table that grows (doubles) with max load 0.5 / 0.7 / 0.9
 *
 * Compile (gcc):   gcc -O2 -o hashbench hashbench.c
 * Run:             ./hashbench          (on Windows: hashbench.exe)
 *
 * The results are printed on the screen AND saved in the file results.txt.
 *
 * "probes" = how many slots (or list nodes) we look at to do one operation,
 * counting the first slot. 1.0 means no collision at all; bigger = more collisions.
 *
 * IMPORTANT: always compile with optimization (-O2, or "Release" in an IDE).
 * Keep the same setting every time you run, and say it in the paper.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdarg.h>
#include <time.h>

typedef uint32_t u32;
typedef uint64_t u64;

#define Q     1000000      /* number of lookups we time (successful and unsuccessful) */
#define REPS  3            /* every test is run 3 times; we keep the fastest time     */
#define MAXN  (1u << 20)   /* biggest number of keys we ever store                    */

static FILE *fout;
static volatile u64 sink;  /* makes sure the compiler does not delete our loops */

/* print to the screen and to results.txt at the same time */
static void P(const char *fmt, ...)
{
    va_list a;
    va_start(a, fmt);
    vprintf(fmt, a);
    va_end(a);
    if (fout) {
        va_start(a, fmt);
        vfprintf(fout, fmt, a);
        va_end(a);
    }
}

static double now_sec(void) { return (double)clock() / (double)CLOCKS_PER_SEC; }

/* ---------- random numbers (xorshift) ---------- */
static u64 rng_state = 88172645463325252ULL;
static u32 rnd(void)
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (u32)(rng_state >> 32);
}

/* ---------- hash functions ---------- */
/* strong mixer (the last step of MurmurHash3); it never maps a non-zero number to 0 */
static u32 fmix32(u32 h)
{
    h ^= h >> 16; h *= 0x85ebca6bU;
    h ^= h >> 13; h *= 0xc2b2ae35U;
    h ^= h >> 16;
    return h;
}

enum { H_DIV, H_MUL, H_MURMUR };
static const char *hf_name[] = { "division (key mod m)", "multiplication (Knuth)", "murmur3 mixer" };

/* the table size is always m = 2^bits */
static u32 hashf(int which, u32 key, u32 bits)
{
    u32 mask = (1u << bits) - 1u;
    if (which == H_DIV) return key & mask;                              /* key mod 2^bits */
    if (which == H_MUL) return (u32)((key * 2654435769U) >> (32 - bits)); /* Knuth's constant */
    return fmix32(key) & mask;
}

/* ---------- the keys we store ---------- */
enum { KEYS_RANDOM, KEYS_STRIDE };
static const char *set_name[] = { "random keys", "multiples of 16" };

static u32 make_key(int set, u32 i)   /* i >= 1; the result is never 0 and all keys differ */
{
    if (set == KEYS_RANDOM) return fmix32(i);
    return i * 16u;                   /* like ids or memory addresses */
}

static u32 *keys_buf, *hit_buf, *miss_buf;

static void prepare_keys(int set, u32 n)
{
    u32 j;
    for (j = 0; j < n; j++) keys_buf[j] = make_key(set, j + 1);
    for (j = 0; j < Q; j++) {
        hit_buf[j]  = keys_buf[rnd() % n];            /* keys that ARE in the table     */
        miss_buf[j] = make_key(set, n + 1 + j);       /* keys that are NOT in the table */
    }
}

/* ======================================================================
 *  Linear probing (open addressing). A slot with 0 is empty.
 * ====================================================================== */
typedef struct { u32 *s; u32 bits; int hf; } LP;

static u64 lp_insert(LP *t, u32 key)      /* returns the number of probes */
{
    u32 mask = (1u << t->bits) - 1u;
    u32 i = hashf(t->hf, key, t->bits);
    u64 p = 1;
    while (t->s[i] != 0) { i = (i + 1) & mask; p++; }
    t->s[i] = key;
    return p;
}

static int lp_find(const LP *t, u32 key, u64 *probes)
{
    u32 mask = (1u << t->bits) - 1u;
    u32 i = hashf(t->hf, key, t->bits);
    u64 p = 1;
    while (t->s[i] != 0) {
        if (t->s[i] == key) { *probes = p; return 1; }
        i = (i + 1) & mask;
        p++;
    }
    *probes = p;
    return 0;
}

/* ======================================================================
 *  Separate chaining. Nodes live in two arrays; index 0 means "no node".
 * ====================================================================== */
typedef struct { u32 *head, *nkey, *nnext; u32 bits, count; int hf; } CH;

static u64 ch_insert(CH *t, u32 key)
{
    u32 h = hashf(t->hf, key, t->bits);
    u32 node = ++t->count;
    t->nkey[node] = key;
    t->nnext[node] = t->head[h];
    t->head[h] = node;
    return 1;
}

static int ch_find(const CH *t, u32 key, u64 *probes)
{
    u32 node = t->head[hashf(t->hf, key, t->bits)];
    u64 p = 1;                                   /* the bucket itself */
    while (node != 0) {
        p++;
        if (t->nkey[node] == key) { *probes = p; return 1; }
        node = t->nnext[node];
    }
    *probes = p;
    return 0;
}

/* ======================================================================
 *  One test = build the table with n = alpha * m keys, then time the lookups
 * ====================================================================== */
typedef struct {
    double ins_ns, hit_ns, miss_ns;       /* time per operation (nanoseconds) */
    double ins_pr, hit_pr, miss_pr;       /* average probes per operation     */
    double bytes_per_key;
} Result;

static Result bench(int use_chain, int hf, int set, u32 bits, double alpha)
{
    Result r;
    u32 size = 1u << bits;
    u32 n = (u32)(alpha * size);
    u32 j;
    int rep;
    double bi = 1e30, bh = 1e30, bm = 1e30;
    u64 ip = 0, hp = 0, mp = 0;

    prepare_keys(set, n);

    for (rep = 0; rep < REPS; rep++) {
        LP lp = { NULL, 0, 0 };
        CH ch = { NULL, NULL, NULL, 0, 0, 0 };
        double t0, t1, t2, t3;
        u64 ipr = 0, hpr = 0, mpr = 0, pr, found = 0;

        if (use_chain) {
            ch.bits = bits; ch.count = 0; ch.hf = hf;
            ch.head  = (u32 *)calloc(size, sizeof(u32));
            ch.nkey  = (u32 *)calloc((size_t)n + 2, sizeof(u32));
            ch.nnext = (u32 *)calloc((size_t)n + 2, sizeof(u32));
        } else {
            lp.bits = bits; lp.hf = hf;
            lp.s = (u32 *)calloc(size, sizeof(u32));
        }
        if ((use_chain && (!ch.head || !ch.nkey || !ch.nnext)) || (!use_chain && !lp.s)) {
            printf("Out of memory\n"); exit(1);
        }

        t0 = now_sec();
        for (j = 0; j < n; j++) ipr += use_chain ? ch_insert(&ch, keys_buf[j]) : lp_insert(&lp, keys_buf[j]);
        t1 = now_sec();
        for (j = 0; j < Q; j++) {
            found += use_chain ? ch_find(&ch, hit_buf[j], &pr) : lp_find(&lp, hit_buf[j], &pr);
            hpr += pr;
        }
        t2 = now_sec();
        for (j = 0; j < Q; j++) {
            found += use_chain ? ch_find(&ch, miss_buf[j], &pr) : lp_find(&lp, miss_buf[j], &pr);
            mpr += pr;
        }
        t3 = now_sec();
        sink += found;

        if (t1 - t0 < bi) bi = t1 - t0;
        if (t2 - t1 < bh) bh = t2 - t1;
        if (t3 - t2 < bm) bm = t3 - t2;
        ip = ipr; hp = hpr; mp = mpr;

        if (use_chain) { free(ch.head); free(ch.nkey); free(ch.nnext); }
        else free(lp.s);
    }

    r.ins_ns = bi * 1e9 / n;   r.hit_ns = bh * 1e9 / Q;   r.miss_ns = bm * 1e9 / Q;
    r.ins_pr = (double)ip / n; r.hit_pr = (double)hp / Q; r.miss_pr = (double)mp / Q;
    r.bytes_per_key = use_chain ? (4.0 * size + 8.0 * ((double)n + 1)) / n : 4.0 * size / n;
    return r;
}

/* ======================================================================
 *  Experiment C: a linear probing table that grows by doubling
 * ====================================================================== */
static void grow(LP *t)
{
    u32 oldsize = 1u << t->bits, i;
    u32 *old = t->s;
    t->bits++;
    t->s = (u32 *)calloc((size_t)1 << t->bits, sizeof(u32));
    if (!t->s) { printf("Out of memory\n"); exit(1); }
    for (i = 0; i < oldsize; i++)
        if (old[i] != 0) lp_insert(t, old[i]);
    free(old);
}

static void resize_test(u32 N, double thr)
{
    int rep;
    double best = 1e30;
    u32 resizes = 0, finalbits = 0, j;
    double hit_pr = 0;

    prepare_keys(KEYS_RANDOM, N);

    for (rep = 0; rep < REPS; rep++) {
        LP t;
        u32 count = 0, rs = 0;
        double t0, t1;
        t.bits = 4; t.hf = H_MUL;
        t.s = (u32 *)calloc((size_t)1 << t.bits, sizeof(u32));

        t0 = now_sec();
        for (j = 0; j < N; j++) {
            if ((double)(count + 1) > thr * (double)(1u << t.bits)) { grow(&t); rs++; }
            lp_insert(&t, keys_buf[j]);
            count++;
        }
        t1 = now_sec();
        if (t1 - t0 < best) best = t1 - t0;
        resizes = rs; finalbits = t.bits;

        if (rep == REPS - 1) {            /* average probes for successful lookups */
            u64 hp = 0, pr, found = 0;
            for (j = 0; j < Q; j++) { found += lp_find(&t, hit_buf[j], &pr); hp += pr; }
            sink += found;
            hit_pr = (double)hp / Q;
        }
        free(t.s);
    }
    P("%8u  %5.2f  %10u  %8.1f  %8u  %11.1f  %12.2f  %10.3f\n",
      N, thr, 1u << finalbits, 4.0 * (double)(1u << finalbits) / (1024.0 * 1024.0), resizes,
      best * 1e9 / N, hit_pr, (double)N / (double)(1u << finalbits));
}

/* ====================================================================== */
int main(void)
{
    const double alphas[3] = { 0.5, 0.7, 0.9 };
    const u32 Ns[3] = { 300000, 600000, 900000 };
    int a, h, s, c;
    u32 BITS = 20;                       /* table size m = 2^20 = 1,048,576 slots */

    fout = fopen("results.txt", "w");
    keys_buf = (u32 *)malloc(MAXN * sizeof(u32));
    hit_buf  = (u32 *)malloc(Q * sizeof(u32));
    miss_buf = (u32 *)malloc(Q * sizeof(u32));
    if (!keys_buf || !hit_buf || !miss_buf) { printf("Out of memory\n"); return 1; }

    P("HASH TABLE EXPERIMENTS   (m = %u slots, %d lookups per test, best of %d runs)\n\n",
      1u << BITS, Q, REPS);

    /* ---- Experiment A ---- */
    P("EXPERIMENT A: collision resolution (random keys, multiplication hash)\n");
    P("  table     load   insert    hit    miss | probes: insert   hit   miss | bytes/key\n");
    P("                   (ns)      (ns)   (ns) |\n");
    for (c = 1; c >= 0; c--) {
        for (a = 0; a < 3; a++) {
            Result r = bench(c, H_MUL, KEYS_RANDOM, BITS, alphas[a]);
            P("  %-8s  %.1f  %7.1f  %6.1f  %6.1f | %14.2f %6.2f %6.2f | %8.1f\n",
              c ? "chaining" : "linear", alphas[a], r.ins_ns, r.hit_ns, r.miss_ns,
              r.ins_pr, r.hit_pr, r.miss_pr, r.bytes_per_key);
        }
    }
    P("  (hit = lookup of a key that is in the table, miss = lookup of a key that is not)\n\n");

    /* ---- Experiment B ---- */
    P("EXPERIMENT B: hash function design (linear probing)\n");
    P("  hash function            keys              load   insert    hit    miss | probes: hit   miss\n");
    P("                                                    (ns)     (ns)   (ns) |\n");
    for (s = 0; s < 2; s++)
        for (h = 0; h < 3; h++)
            for (a = 0; a < 3; a++) {
                Result r = bench(0, h, s, BITS, alphas[a]);
                P("  %-24s %-16s  %.1f  %7.1f  %6.1f  %6.1f | %12.2f %6.2f\n",
                  hf_name[h], set_name[s], alphas[a], r.ins_ns, r.hit_ns, r.miss_ns,
                  r.hit_pr, r.miss_pr);
            }
    P("\n");

    /* ---- Experiment C ---- */
    P("EXPERIMENT C: resizing (linear probing, starts with 16 slots, doubles when load > max)\n");
    P("  keys N    max   final slots  size(MB)  resizes  insert(ns)  hit probes  final load\n");
    for (a = 0; a < 3; a++) {
        int t;
        for (t = 0; t < 3; t++) resize_test(Ns[a], alphas[t]);
        P("\n");
    }
    P("(insert time includes all the resizing work; 'size' counts 4 bytes per slot)\n");
    P("checksum (ignore): %llu\n", (unsigned long long)sink);

    if (fout) fclose(fout);
    free(keys_buf); free(hit_buf); free(miss_buf);
    printf("\nDone. The results are also saved in results.txt\n");
    return 0;
}
