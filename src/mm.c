/*
 * mm.c - matrix-multiply cache benchmark for COMP/ELEC 554.
 *
 * Kernels: the six loop orders of the classic n x n multiply (ijk, jik, kij,
 * ikj, jki, kji) and two tiled (blocked) versions. One process measures one
 * (kernel, n, tile) point, pinned to one core, and prints one CSV line.
 * --pad P stores rows with a stride of n + P doubles; --hugepages backs the
 * matrices with 2 MB pages (Linux).
 *
 * Build (MSVC):  cl /O2 src\mm.c            (add /DNOVEC for scalar inner loops)
 * Build (gcc):   gcc -O2 -o mm src/mm.c     (add -DNOVEC -fno-tree-vectorize)
 */
#ifndef _WIN32
#define _GNU_SOURCE
#endif
#define _CRT_SECURE_NO_WARNINGS
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#define RESTRICT __restrict
#else
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>
#if defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif
#define RESTRICT restrict
#endif

/* NOVEC keeps the innermost loops scalar, so timing differences come from the
   memory access pattern rather than from which loops the compiler vectorizes. */
#if defined(NOVEC) && defined(_MSC_VER)
#define NOVEC_LOOP __pragma(loop(no_vector))
#elif defined(NOVEC) && defined(__clang__)
#define NOVEC_LOOP _Pragma("clang loop vectorize(disable) interleave(disable)")
#else
#define NOVEC_LOOP
#endif

typedef ptrdiff_t idx;
typedef void (*kernel_fn)(const double *RESTRICT a, const double *RESTRICT b,
                          double *RESTRICT c, idx n, idx ld, idx T);

/* ---- untiled kernels: c must be zero on entry ---- */

static void mm_ijk(const double *RESTRICT a, const double *RESTRICT b,
                   double *RESTRICT c, idx n, idx ld, idx T)
{
    idx i, j, k;
    (void)T;
    for (i = 0; i < n; i++)
        for (j = 0; j < n; j++) {
            double sum = 0.0;
            NOVEC_LOOP
            for (k = 0; k < n; k++)
                sum += a[i * ld + k] * b[k * ld + j];
            c[i * ld + j] = sum;
        }
}

static void mm_jik(const double *RESTRICT a, const double *RESTRICT b,
                   double *RESTRICT c, idx n, idx ld, idx T)
{
    idx i, j, k;
    (void)T;
    for (j = 0; j < n; j++)
        for (i = 0; i < n; i++) {
            double sum = 0.0;
            NOVEC_LOOP
            for (k = 0; k < n; k++)
                sum += a[i * ld + k] * b[k * ld + j];
            c[i * ld + j] = sum;
        }
}

static void mm_kij(const double *RESTRICT a, const double *RESTRICT b,
                   double *RESTRICT c, idx n, idx ld, idx T)
{
    idx i, j, k;
    (void)T;
    for (k = 0; k < n; k++)
        for (i = 0; i < n; i++) {
            double r = a[i * ld + k];
            NOVEC_LOOP
            for (j = 0; j < n; j++)
                c[i * ld + j] += r * b[k * ld + j];
        }
}

static void mm_ikj(const double *RESTRICT a, const double *RESTRICT b,
                   double *RESTRICT c, idx n, idx ld, idx T)
{
    idx i, j, k;
    (void)T;
    for (i = 0; i < n; i++)
        for (k = 0; k < n; k++) {
            double r = a[i * ld + k];
            NOVEC_LOOP
            for (j = 0; j < n; j++)
                c[i * ld + j] += r * b[k * ld + j];
        }
}

static void mm_jki(const double *RESTRICT a, const double *RESTRICT b,
                   double *RESTRICT c, idx n, idx ld, idx T)
{
    idx i, j, k;
    (void)T;
    for (j = 0; j < n; j++)
        for (k = 0; k < n; k++) {
            double r = b[k * ld + j];
            NOVEC_LOOP
            for (i = 0; i < n; i++)
                c[i * ld + j] += a[i * ld + k] * r;
        }
}

static void mm_kji(const double *RESTRICT a, const double *RESTRICT b,
                   double *RESTRICT c, idx n, idx ld, idx T)
{
    idx i, j, k;
    (void)T;
    for (k = 0; k < n; k++)
        for (j = 0; j < n; j++) {
            double r = b[k * ld + j];
            NOVEC_LOOP
            for (i = 0; i < n; i++)
                c[i * ld + j] += a[i * ld + k] * r;
        }
}

/* ---- tiled kernels: T x T mini multiplications, edges clipped to n ---- */

static idx imin(idx x, idx y) { return x < y ? x : y; }

/* Same structure as the lecture slide: ijk order inside each tile. */
static void mm_tiled_ijk(const double *RESTRICT a, const double *RESTRICT b,
                         double *RESTRICT c, idx n, idx ld, idx T)
{
    idx i, j, k, i1, j1, k1;
    for (i = 0; i < n; i += T)
        for (j = 0; j < n; j += T)
            for (k = 0; k < n; k += T) {
                idx ie = imin(i + T, n), je = imin(j + T, n), ke = imin(k + T, n);
                for (i1 = i; i1 < ie; i1++)
                    for (j1 = j; j1 < je; j1++) {
                        double sum = c[i1 * ld + j1];
                        NOVEC_LOOP
                        for (k1 = k; k1 < ke; k1++)
                            sum += a[i1 * ld + k1] * b[k1 * ld + j1];
                        c[i1 * ld + j1] = sum;
                    }
            }
}

/* Tiling combined with the best untiled order (ikj) inside each tile. */
static void mm_tiled_ikj(const double *RESTRICT a, const double *RESTRICT b,
                         double *RESTRICT c, idx n, idx ld, idx T)
{
    idx i, j, k, i1, j1, k1;
    for (i = 0; i < n; i += T)
        for (k = 0; k < n; k += T)
            for (j = 0; j < n; j += T) {
                idx ie = imin(i + T, n), je = imin(j + T, n), ke = imin(k + T, n);
                for (i1 = i; i1 < ie; i1++)
                    for (k1 = k; k1 < ke; k1++) {
                        double r = a[i1 * ld + k1];
                        NOVEC_LOOP
                        for (j1 = j; j1 < je; j1++)
                            c[i1 * ld + j1] += r * b[k1 * ld + j1];
                    }
            }
}

/* Tiling plus register blocking: inside each tile, C is computed in MR x NR blocks
   that stay in registers while k runs through the tile, so each value loaded from A
   or B feeds several multiply-adds. Edge blocks smaller than MR x NR use the ikj loop. */
#define MR 4
#define NR 8
static void mm_tiled_reg(const double *RESTRICT a, const double *RESTRICT b,
                         double *RESTRICT c, idx n, idx ld, idx T)
{
    idx i, j, k, i1, j1, k1, r, s;
    for (i = 0; i < n; i += T)
        for (k = 0; k < n; k += T)
            for (j = 0; j < n; j += T) {
                idx ie = imin(i + T, n), je = imin(j + T, n), ke = imin(k + T, n);
                for (i1 = i; i1 < ie; i1 += MR)
                    for (j1 = j; j1 < je; j1 += NR) {
                        if (i1 + MR <= ie && j1 + NR <= je) {
                            double acc[MR][NR];
                            for (r = 0; r < MR; r++)
                                for (s = 0; s < NR; s++)
                                    acc[r][s] = c[(i1 + r) * ld + j1 + s];
                            for (k1 = k; k1 < ke; k1++) {
                                const double *brow = b + k1 * ld + j1;
                                for (r = 0; r < MR; r++) {
                                    double ar = a[(i1 + r) * ld + k1];
                                    NOVEC_LOOP
                                    for (s = 0; s < NR; s++)
                                        acc[r][s] += ar * brow[s];
                                }
                            }
                            for (r = 0; r < MR; r++)
                                for (s = 0; s < NR; s++)
                                    c[(i1 + r) * ld + j1 + s] = acc[r][s];
                        } else {
                            idx rmax = imin(i1 + MR, ie), smax = imin(j1 + NR, je);
                            for (r = i1; r < rmax; r++)
                                for (k1 = k; k1 < ke; k1++) {
                                    double ar = a[r * ld + k1];
                                    NOVEC_LOOP
                                    for (s = j1; s < smax; s++)
                                        c[r * ld + s] += ar * b[k1 * ld + s];
                                }
                        }
                    }
            }
}

static const struct {
    const char *name;
    kernel_fn fn;
    int tiled;
} KERNELS[] = {
    {"ijk", mm_ijk, 0}, {"jik", mm_jik, 0}, {"kij", mm_kij, 0},
    {"ikj", mm_ikj, 0}, {"jki", mm_jki, 0}, {"kji", mm_kji, 0},
    {"tiled_ijk", mm_tiled_ijk, 1}, {"tiled_ikj", mm_tiled_ikj, 1}, {"tiled_reg", mm_tiled_reg, 1},
};
#define NKERNELS ((int)(sizeof(KERNELS) / sizeof(KERNELS[0])))

/* ---- platform layer: timer, TSC, aligned memory, core selection ---- */

#define MAXCPU 256
static int g_ncpu = 0;
static int g_eff[MAXCPU]; /* efficiency class per logical CPU, -1 = unknown */

static uint64_t tsc_now(void)
{
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    return __rdtsc();
#else
    return 0;
#endif
}

#ifdef _WIN32

static double now_sec(void)
{
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (!freq.QuadPart)
        QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
}

static void *alloc64(size_t bytes) { return _aligned_malloc(bytes, 64); }

static PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX query_lpi(LOGICAL_PROCESSOR_RELATIONSHIP rel,
                                                          DWORD *len)
{
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX buf;
    *len = 0;
    GetLogicalProcessorInformationEx(rel, NULL, len);
    buf = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)malloc(*len);
    if (!buf || !GetLogicalProcessorInformationEx(rel, buf, len)) {
        free(buf);
        return NULL;
    }
    return buf;
}

static void topo_init(void)
{
    DWORD len, off;
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX buf = query_lpi(RelationProcessorCore, &len);
    int b;
    for (b = 0; b < MAXCPU; b++)
        g_eff[b] = -1;
    if (!buf)
        return;
    for (off = 0; off < len;) {
        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX p =
            (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)((char *)buf + off);
        if (p->Relationship == RelationProcessorCore && p->Processor.GroupMask[0].Group == 0) {
            KAFFINITY m = p->Processor.GroupMask[0].Mask;
            for (b = 0; b < 64; b++)
                if (m & ((KAFFINITY)1 << b)) {
                    g_eff[b] = p->Processor.EfficiencyClass;
                    if (b + 1 > g_ncpu)
                        g_ncpu = b + 1;
                }
        }
        off += p->Size;
    }
    free(buf);
}

static void print_caches(int cpu)
{
    static const char *TYPE[] = {"unified", "instruction", "data", "trace"};
    DWORD len, off;
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX buf = query_lpi(RelationCache, &len);
    if (!buf)
        return;
    for (off = 0; off < len;) {
        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX p =
            (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)((char *)buf + off);
        if (p->Relationship == RelationCache && p->Cache.GroupMask.Group == 0 &&
            (p->Cache.GroupMask.Mask & ((KAFFINITY)1 << cpu))) {
            KAFFINITY m = p->Cache.GroupMask.Mask;
            int shared = 0;
            for (; m; m &= m - 1)
                shared++;
            printf("cache cpu=%d level=%d type=%s size_kb=%lu line=%d assoc=%d shared_by=%d\n",
                   cpu, (int)p->Cache.Level, TYPE[p->Cache.Type & 3],
                   (unsigned long)(p->Cache.CacheSize / 1024), (int)p->Cache.LineSize,
                   (int)p->Cache.Associativity, shared);
        }
        off += p->Size;
    }
    free(buf);
}

static int pin_to_cpu(int cpu)
{
    SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    return SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)1 << cpu) != 0;
}

#else /* POSIX */

static double now_sec(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static void *alloc64(size_t bytes)
{
    void *p = NULL;
    return posix_memalign(&p, 64, bytes) ? NULL : p;
}

static void topo_init(void)
{
    int b;
    for (b = 0; b < MAXCPU; b++)
        g_eff[b] = -1;
    g_ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (g_ncpu > MAXCPU)
        g_ncpu = MAXCPU;
}

static void print_caches(int cpu)
{
    printf("# cache info for cpu %d: see lscpu -C\n", cpu);
}

static int pin_to_cpu(int cpu)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    return sched_setaffinity(0, sizeof(set), &set) == 0;
}

#endif

/* "p" = first core of the highest efficiency class, "e" = first of the lowest,
   otherwise a logical CPU number. Machines without hybrid cores give CPU 0. */
static int resolve_core(const char *spec)
{
    int b, best = 0;
    if (strcmp(spec, "p") != 0 && strcmp(spec, "e") != 0)
        return atoi(spec);
    for (b = 1; b < g_ncpu; b++) {
        if (spec[0] == 'p' && g_eff[b] > g_eff[best])
            best = b;
        if (spec[0] == 'e' && g_eff[b] < g_eff[best])
            best = b;
    }
    return best;
}

static void print_info(void)
{
    int b, cls, pcpu = resolve_core("p"), ecpu = resolve_core("e");
    printf("logical_cpus=%d\n", g_ncpu);
    for (cls = 0; cls < 8; cls++) {
        int any = 0;
        for (b = 0; b < g_ncpu; b++)
            if (g_eff[b] == cls) {
                printf(any ? ",%d" : "efficiency_class=%d cpus=%d", any ? b : cls, b);
                any = 1;
            }
        if (any)
            printf("\n");
    }
    print_caches(pcpu);
    if (ecpu != pcpu && g_eff[ecpu] != g_eff[pcpu])
        print_caches(ecpu);
}

/* Allocates one matrix. With huge set, the buffer is 2 MB aligned and marked for
   transparent huge pages, so a column walk needs far fewer TLB entries (Linux only). */
static double *alloc_matrix(size_t bytes, int huge)
{
#ifndef _WIN32
    if (huge) {
        size_t align = (size_t)2 << 20, size = (bytes + align - 1) / align * align;
        void *p = NULL;
        if (posix_memalign(&p, align, size))
            return NULL;
        madvise(p, size, MADV_HUGEPAGE);
        return (double *)p;
    }
#else
    (void)huge;
#endif
    return (double *)alloc64(bytes);
}

/* Huge-page memory the process holds, in kB, or -1 where it cannot be read. */
static long huge_kb(void)
{
    long kb = -1;
#ifndef _WIN32
    char line[256];
    FILE *f = fopen("/proc/self/smaps_rollup", "r");
    if (!f)
        return -1;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "AnonHugePages: %ld kB", &kb) == 1)
            break;
    fclose(f);
#endif
    return kb;
}

/* ---- benchmark driver ---- */

static void fill(double *m, size_t count, uint32_t seed)
{
    size_t i;
    for (i = 0; i < count; i++) {
        seed = seed * 1664525u + 1013904223u;
        m[i] = (double)(seed >> 8) / 16777216.0;
    }
}

static void usage(void)
{
    int i;
    fprintf(stderr, "usage: mm --kernel NAME --n N [--tile T] [--core p|e|CPU]\n"
                    "          [--min-reps R] [--max-reps R] [--min-time S] [--max-time S]\n"
                    "          [--pad P] [--hugepages] [--check] [--header]\n"
                    "       mm --info\n"
                    "kernels:");
    for (i = 0; i < NKERNELS; i++)
        fprintf(stderr, " %s", KERNELS[i].name);
    fprintf(stderr, "\n");
}

int main(int argc, char **argv)
{
    const char *kname = NULL, *core = "p";
    idx n = 0, T = 0, pad = 0, ld, r, s;
    int min_reps = 3, max_reps = 50, check = 0, header = 0, info = 0, huge = 0;
    double min_time = 0.5, max_time = 20.0;
    int i, ki = -1, cpu, reps = 0;
    size_t count, bytes;
    double *a, *b, *c, best = 1e300, total = 0.0, checksum = 0.0;
    uint64_t best_tsc = 0;

    for (i = 1; i < argc; i++) {
        const char *arg = argv[i];
        const char *val = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (!strcmp(arg, "--info")) info = 1;
        else if (!strcmp(arg, "--check")) check = 1;
        else if (!strcmp(arg, "--header")) header = 1;
        else if (!strcmp(arg, "--hugepages")) huge = 1;
        else if (!val) { usage(); return 2; }
        else if (!strcmp(arg, "--kernel")) { kname = val; i++; }
        else if (!strcmp(arg, "--n")) { n = atoi(val); i++; }
        else if (!strcmp(arg, "--tile")) { T = atoi(val); i++; }
        else if (!strcmp(arg, "--pad")) { pad = atoi(val); i++; }
        else if (!strcmp(arg, "--core")) { core = val; i++; }
        else if (!strcmp(arg, "--min-reps")) { min_reps = atoi(val); i++; }
        else if (!strcmp(arg, "--max-reps")) { max_reps = atoi(val); i++; }
        else if (!strcmp(arg, "--min-time")) { min_time = atof(val); i++; }
        else if (!strcmp(arg, "--max-time")) { max_time = atof(val); i++; }
        else { usage(); return 2; }
    }

    topo_init();
    if (info) {
        print_info();
        return 0;
    }
    if (header)
        printf("kernel,n,tile,cpu,eff_class,reps,best_sec,mean_sec,ns_per_iter,tsc_per_iter,"
               "checksum\n");
    if (!kname)
        return header ? 0 : (usage(), 2);
    for (i = 0; i < NKERNELS; i++)
        if (!strcmp(kname, KERNELS[i].name))
            ki = i;
    if (ki < 0 || n <= 0 || pad < 0 || (KERNELS[ki].tiled && T <= 0)) {
        usage();
        return 2;
    }
    if (!KERNELS[ki].tiled)
        T = 0;

    cpu = resolve_core(core);
    if (cpu < 0 || cpu >= MAXCPU || !pin_to_cpu(cpu)) {
        fprintf(stderr, "cannot pin to cpu %d\n", cpu);
        return 1;
    }

#ifdef _WIN32
    if (huge) {
        fprintf(stderr, "--hugepages is only supported on Linux\n");
        return 2;
    }
#endif
    ld = n + pad;
    count = (size_t)n * (size_t)ld;
    bytes = count * sizeof(double);
    a = alloc_matrix(bytes, huge);
    b = alloc_matrix(bytes, huge);
    c = alloc_matrix(bytes, huge);
    if (!a || !b || !c) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    fill(a, count, 1u);
    fill(b, count, 2u);
    memset(c, 0, bytes);
    if (huge)
        fprintf(stderr, "AnonHugePages: %ld kB\n", huge_kb());

    do {
        double t0, dt;
        uint64_t c0, c1;
        memset(c, 0, bytes);
        t0 = now_sec();
        c0 = tsc_now();
        KERNELS[ki].fn(a, b, c, n, ld, T);
        c1 = tsc_now();
        dt = now_sec() - t0;
        if (dt < best) {
            best = dt;
            best_tsc = c1 - c0;
        }
        total += dt;
        reps++;
    } while (reps < max_reps && total < max_time && (reps < min_reps || total < min_time));

    for (r = 0; r < n; r++)
        for (s = 0; s < n; s++)
            checksum += c[r * ld + s];

    if (check) {
        double *ref = alloc_matrix(bytes, 0), maxerr = 0.0;
        if (!ref) {
            fprintf(stderr, "out of memory\n");
            return 1;
        }
        memset(ref, 0, bytes);
        mm_ijk(a, b, ref, n, ld, 0);
        for (r = 0; r < n; r++)
            for (s = 0; s < n; s++) {
                double e = fabs(c[r * ld + s] - ref[r * ld + s]) / (fabs(ref[r * ld + s]) + 1.0);
                if (e > maxerr)
                    maxerr = e;
            }
        if (maxerr > 1e-9) {
            fprintf(stderr, "CHECK FAILED: %s n=%d tile=%d max rel err %.3e\n", kname, (int)n,
                    (int)T, maxerr);
            return 3;
        }
    }

    {
        double iters = (double)n * (double)n * (double)n;
        /* ns_per_iter and tsc_per_iter come from the fastest repetition. */
        printf("%s,%d,%d,%d,%d,%d,%.9f,%.9f,%.4f,%.4f,%.10e\n", kname, (int)n, (int)T, cpu,
               g_eff[cpu], reps, best, total / reps, best * 1e9 / iters,
               (double)best_tsc / iters, checksum);
    }
    return 0;
}
