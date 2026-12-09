/* learn_native.c -- the C kernel of the learn-native brick: the distance work
 * of the learn brick's k-nearest neighbours, k-NN imputer, k-means and
 * silhouette score, and the sums over the rows of its logistic regression.
 *
 * It registers one prototype, LearnNativeMatrix: a table of rows held in C,
 * made from an Array of rows once (at fit) and searched many times.
 *
 *   m = LearnNativeMatrix create(rows)       rows of Integers, Floats and nils
 *   m nearest(row, k, manhattan)             [indices, distances] of the k nearest
 *   m distancesTo(row)                       each row's nan-euclidean distance, or nil
 *   m logisticLoss(theta, y, s, outs)        the weighted log loss, summed over the rows
 *   m logisticSums(theta, y, s, outs)        [gradient, Hessian (upper triangle)] of it
 *   m kmeansStep(centers)                    [labels, distances, inertia, sums, counts]
 *   m kmeansNearer(row, closest)             [each row's (nearer) squared distance, their sum]
 *   m silhouetteSums(clusters, k)            each row's summed distances to each cluster
 *
 * The results are exactly what learn's Clay code computes, so a program gives
 * the same answers with this brick and without it. That means doing each step
 * as Clay does: an Integer minus an Integer is an exact integer, and its
 * square exact, before either meets a Float; arithmetic with a Float is done
 * in 32-bit floats; sqrt is sqrtf, as Math sqrt is, exp is expf, as Math exp
 * is, and log is the double log rounded to a float, as Math log is; sums run
 * in learn's order. (brick.json compiles with
 * -ffp-contract=off on macOS and Linux: a fused multiply-add would round
 * differently. MSVC's default /fp:precise doesn't fuse.)
 *
 * The C API is clay_plugin.h: values cross as opaque handles, arguments are
 * borrowed, and a method returns a new reference.
 */
#include "clay_plugin.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static const ClayPluginAPI *api;

/* A value as Clay holds it: an Integer (exact), a 32-bit Float, or nil */
enum { CELL_NIL = 0, CELL_INT = 1, CELL_FLOAT = 2 };

typedef struct {
    uint8_t kind;
    int64_t i;
    float f;
} Cell;

/* What each matrix owns (Clay owns the struct itself: data_size) */
typedef struct {
    size_t rows, cols;
    Cell *cells;        /* rows * cols, row by row */
} Matrix;

static void matrix_free(void *data) {
    Matrix *m = (Matrix *)data;
    free(m->cells);
    m->cells = NULL;
}

static Matrix *matrix_of(ClayPluginObject self) {
    Matrix *m = (Matrix *)api->get_data(self);
    if (!m || !m->cells) {
        api->raise("LearnNativeMatrix: make one with LearnNativeMatrix create(rows)", "RuntimeError");
        return NULL;
    }
    return m;
}

/* A Clay value as a Cell; 0 if it isn't a number (or nil, when allowed) */
static int to_cell(ClayPluginValue v, int allow_nil, Cell *out) {
    out->i = 0;
    out->f = 0.0f;
    if (api->is_int(v)) { out->kind = CELL_INT; out->i = (int64_t)api->to_int(v); return 1; }
    if (api->is_float(v)) { out->kind = CELL_FLOAT; out->f = api->to_float(v); return 1; }
    if (allow_nil && api->is_nil(v)) { out->kind = CELL_NIL; return 1; }
    return 0;
}

static float cell_float(const Cell *c) { return c->kind == CELL_INT ? (float)c->i : c->f; }

/* Raises unless row is an Array of `cols` numbers (or nils, when allowed).
 * An error doesn't return here (Clay unwinds with longjmp), so every check
 * comes before anything is allocated. */
static void check_row(ClayPluginValue row, size_t cols, int allow_nil, const char *who) {
    Cell c;
    if (!api->is_array(row) || api->array_size(row) != cols) api->raise(who, "ArgumentError");
    for (size_t j = 0; j < cols; j++)
        if (!to_cell(api->array_get(row, j), allow_nil, &c)) api->raise(who, "ArgumentError");
}

/* A checked row into out (nothing here can raise) */
static void fill_row(ClayPluginValue row, size_t cols, Cell *out) {
    for (size_t j = 0; j < cols; j++) to_cell(api->array_get(row, j), 1, &out[j]);
}

/* LearnNativeMatrix create(rows): self is the prototype */
static ClayPluginValue matrix_create(ClayPluginObject self, int argc, ClayPluginValue *argv) {
    const char *bad = "LearnNativeMatrix create: expected an Array of rows, each the same number of numbers (or nil)";
    if (argc < 1 || !api->is_array(argv[0]) || api->array_size(argv[0]) == 0) {
        api->raise(bad, "ArgumentError");
        return CLAY_NIL;
    }
    size_t rows = api->array_size(argv[0]);
    ClayPluginValue first = api->array_get(argv[0], 0);
    if (!api->is_array(first) || api->array_size(first) == 0) {
        api->raise(bad, "ArgumentError");
        return CLAY_NIL;
    }
    size_t cols = api->array_size(first);
    for (size_t i = 0; i < rows; i++) check_row(api->array_get(argv[0], i), cols, 1, bad);
    Cell *cells = (Cell *)malloc(rows * cols * sizeof(Cell));
    if (!cells) {
        api->raise("learn-native: out of memory", "RuntimeError");
        return CLAY_NIL;
    }
    for (size_t i = 0; i < rows; i++) fill_row(api->array_get(argv[0], i), cols, cells + i * cols);
    /* the matrix owns the cells from here (matrix_free); clone raises only
     * when out of memory, and then the cells are lost with it */
    ClayPluginObject obj = api->clone(self);
    Matrix *m = (Matrix *)api->get_data(obj);
    m->cells = cells;
    m->rows = rows;
    m->cols = cols;
    return (ClayPluginValue)obj;
}

static ClayPluginValue matrix_rows(ClayPluginObject self, int argc, ClayPluginValue *argv) {
    CLAY_UNUSED(argc); CLAY_UNUSED(argv);
    Matrix *m = matrix_of(self);
    return m ? api->make_int((intptr_t)m->rows) : CLAY_NIL;
}

static ClayPluginValue matrix_cols(ClayPluginObject self, int argc, ClayPluginValue *argv) {
    CLAY_UNUSED(argc); CLAY_UNUSED(argv);
    Matrix *m = matrix_of(self);
    return m ? api->make_int((intptr_t)m->cols) : CLAY_NIL;
}

/* (a - b) squared (or |a - b| for manhattan), as Clay computes it: exact for
 * two Integers, then made a Float; in 32-bit floats otherwise */
static float term(const Cell *a, const Cell *b, int manhattan) {
    if (a->kind == CELL_INT && b->kind == CELL_INT) {
        int64_t t = a->i - b->i;
        if (manhattan) return (float)(t < 0 ? -t : t);
        return (float)(t * t);
    }
    float t = cell_float(a) - cell_float(b);
    if (manhattan) return fabsf(t);
    return t * t;
}

/* m nearest(row, k, manhattan) -> [indices, distances]: the k rows nearest to
 * row, nearest first (on equal distances, the earlier row first). Euclidean
 * distances are the square roots of the summed squares; once k rows are
 * found, a row's sum stops when it reaches the k-th nearest so far. manhattan
 * is 1 for the sum of absolute differences, 0 for euclidean. (learn's
 * LearnKnn _nearest, step for step.) */
static ClayPluginValue matrix_nearest(ClayPluginObject self, int argc, ClayPluginValue *argv) {
    Matrix *m = matrix_of(self);
    if (!m) return CLAY_NIL;
    if (argc < 2 || !api->is_int(argv[1])) {
        api->raise("LearnNativeMatrix nearest: expected (row, k, manhattan)", "ArgumentError");
        return CLAY_NIL;
    }
    intptr_t kk = api->to_int(argv[1]);
    if (kk < 1 || (size_t)kk > m->rows) {
        api->raise("LearnNativeMatrix nearest: k must be from 1 to the number of rows", "ArgumentError");
        return CLAY_NIL;
    }
    size_t k = (size_t)kk;
    int manhattan = argc > 2 && api->is_int(argv[2]) && api->to_int(argv[2]) != 0;
    size_t d = m->cols;

    check_row(argv[0], d, 0, "LearnNativeMatrix nearest: the row must hold as many numbers as the matrix's rows");
    Cell *q = (Cell *)malloc(d * sizeof(Cell));
    float *best_d = (float *)malloc(k * sizeof(float));
    size_t *best_i = (size_t *)malloc(k * sizeof(size_t));
    if (!q || !best_d || !best_i) {
        free(q); free(best_d); free(best_i);
        api->raise("learn-native: out of memory", "RuntimeError");
        return CLAY_NIL;
    }
    fill_row(argv[0], d, q);

    size_t count = 0;
    int have_limit = 0;
    float limit = 0.0f;
    for (size_t i = 0; i < m->rows; i++) {
        const Cell *r = m->cells + i * d;
        float s = 0.0f;
        size_t j = 0;
        if (!have_limit) {
            for (; j < d; j++) s = s + term(&r[j], &q[j], manhattan);
        } else {
            for (; j < d && s < limit; j++) s = s + term(&r[j], &q[j], manhattan);
        }
        if (count < k || s < best_d[count - 1]) {
            if (count == k) count--;          /* drop the farthest */
            size_t p = count;
            count++;
            while (p > 0 && best_d[p - 1] > s) {
                best_d[p] = best_d[p - 1];
                best_i[p] = best_i[p - 1];
                p--;
            }
            best_d[p] = s;
            best_i[p] = i;
            if (count == k) { limit = best_d[k - 1]; have_limit = 1; }
        }
    }

    ClayPluginValue idx = api->array_new();
    ClayPluginValue dist = api->array_new();
    for (size_t p = 0; p < count; p++) {
        api->array_push(idx, api->make_int((intptr_t)best_i[p]));
        api->array_push(dist, api->make_float(manhattan ? best_d[p] : sqrtf(best_d[p])));
    }
    free(q); free(best_d); free(best_i);
    ClayPluginValue out = api->array_new();
    api->array_push(out, idx);
    api->array_push(out, dist);
    api->release(idx);
    api->release(dist);
    return out;
}

/* m distancesTo(row) -> for each row, the distance over the columns both
 * have, scaled up for the ones left out (sqrt(sum * cols / shared), as
 * scikit-learn's nan_euclidean does), or nil when they share none. (learn's
 * LearnKnnImputer _fillRow, step for step.) */
static ClayPluginValue matrix_distances_to(ClayPluginObject self, int argc, ClayPluginValue *argv) {
    Matrix *m = matrix_of(self);
    if (!m) return CLAY_NIL;
    size_t d = m->cols;
    if (argc < 1) {
        api->raise("LearnNativeMatrix distancesTo: expected a row", "ArgumentError");
        return CLAY_NIL;
    }
    check_row(argv[0], d, 1, "LearnNativeMatrix distancesTo: the row must hold as many numbers (or nil) as the matrix's rows");
    Cell *q = (Cell *)malloc(d * sizeof(Cell));
    size_t *present = (size_t *)malloc(d * sizeof(size_t));
    if (!q || !present) {
        free(q); free(present);
        api->raise("learn-native: out of memory", "RuntimeError");
        return CLAY_NIL;
    }
    fill_row(argv[0], d, q);
    size_t np = 0;
    for (size_t j = 0; j < d; j++) if (q[j].kind != CELL_NIL) present[np++] = j;

    ClayPluginValue out = api->array_new();
    for (size_t i = 0; i < m->rows; i++) {
        const Cell *r = m->cells + i * d;
        float s = 0.0f;
        intptr_t shared = 0;
        for (size_t p = 0; p < np; p++) {
            const Cell *b = &r[present[p]];
            if (b->kind == CELL_NIL) continue;
            s = s + term(&q[present[p]], b, 0);
            shared++;
        }
        if (shared == 0) {
            api->array_push(out, CLAY_NIL);
        } else {
            /* Clay: Math sqrt(s * d / shared), Float times Integer over Integer */
            float v = (s * (float)d) / (float)shared;
            api->array_push(out, api->make_float(sqrtf(v)));
        }
    }
    free(q); free(present);
    return out;
}

/* ---- logistic regression: learn's LearnLogistic sums, step for step ----
 *
 * The matrix holds the rows as LearnLogistic fit makes them (each column
 * standardized, then a 1 for the intercept), so a row has w = cols values
 * and theta has outs * w: output o's weights are theta[o*w .. o*w + w - 1],
 * its intercept last. y holds each row's class index (for one output, 0 or
 * 1), s each row's weight. Everything is Clay's arithmetic: 32-bit floats,
 * expf as Math exp, log in double then rounded as Math log, and every sum
 * from 0 in learn's order. */

/* learn's LearnLogistic _log1p: log(1 + x), keeping a small x's digits */
static float log1p_clay(float x) {
    if (x < 0.001f) return x * (1.0f - x * (0.5f - x / 3.0f));
    return (float)log((double)(1.0f + x));
}

/* learn's _sigmoid */
static float sigmoid_clay(float z) {
    if (z >= 0.0f) return 1.0f / (1.0f + expf(-z));
    float e = expf(z);
    return e / (1.0f + e);
}

/* theta, y and s, checked and copied, for m's rows */
typedef struct {
    size_t outs, w, np;
    float *theta, *s;
    int64_t *y;
} Logit;

static void logit_free(Logit *L) {
    free(L->theta); free(L->s); free(L->y);
}

/* Reads (theta, y, s, outs); raises (before allocating) unless they fit m */
static int logit_args(Matrix *m, int argc, ClayPluginValue *argv, const char *who, Logit *L) {
    if (argc < 4 || !api->is_int(argv[3]) || api->to_int(argv[3]) < 1) {
        api->raise(who, "ArgumentError");
        return 0;
    }
    size_t outs = (size_t)api->to_int(argv[3]);
    size_t w = m->cols, n = m->rows;
    Cell c;
    if (!api->is_array(argv[0]) || api->array_size(argv[0]) != outs * w) api->raise(who, "ArgumentError");
    for (size_t j = 0; j < outs * w; j++)
        if (!to_cell(api->array_get(argv[0], j), 0, &c)) api->raise(who, "ArgumentError");
    if (!api->is_array(argv[1]) || api->array_size(argv[1]) != n) api->raise(who, "ArgumentError");
    if (!api->is_array(argv[2]) || api->array_size(argv[2]) != n) api->raise(who, "ArgumentError");
    size_t classes = outs == 1 ? 2 : outs;
    for (size_t i = 0; i < n; i++) {
        ClayPluginValue yv = api->array_get(argv[1], i);
        if (!api->is_int(yv) || api->to_int(yv) < 0 || (size_t)api->to_int(yv) >= classes) api->raise(who, "ArgumentError");
        if (!to_cell(api->array_get(argv[2], i), 0, &c)) api->raise(who, "ArgumentError");
    }
    L->outs = outs;
    L->w = w;
    L->np = outs * w;
    L->theta = (float *)malloc(L->np * sizeof(float));
    L->s = (float *)malloc(n * sizeof(float));
    L->y = (int64_t *)malloc(n * sizeof(int64_t));
    if (!L->theta || !L->s || !L->y) {
        logit_free(L);
        api->raise("learn-native: out of memory", "RuntimeError");
        return 0;
    }
    for (size_t j = 0; j < L->np; j++) {
        to_cell(api->array_get(argv[0], j), 0, &c);
        L->theta[j] = cell_float(&c);
    }
    for (size_t i = 0; i < n; i++) {
        L->y[i] = (int64_t)api->to_int(api->array_get(argv[1], i));
        to_cell(api->array_get(argv[2], i), 0, &c);
        L->s[i] = cell_float(&c);
    }
    return 1;
}

/* output o's score for row r: z = 0, then z + theta * value, intercept last */
static float logit_score(const Logit *L, size_t o, const Cell *r) {
    const float *t = L->theta + o * L->w;
    float z = 0.0f;
    for (size_t j = 0; j < L->w; j++) z = z + t[j] * cell_float(&r[j]);
    return z;
}

/* learn's _probs for more than one output: the softmax, from the largest */
static void logit_softmax(const float *z, size_t outs, float *p) {
    float m = z[0];
    for (size_t o = 0; o < outs; o++) if (z[o] > m) m = z[o];
    float total = 0.0f;
    for (size_t o = 0; o < outs; o++) {
        p[o] = expf(z[o] - m);
        total = total + p[o];
    }
    for (size_t o = 0; o < outs; o++) p[o] = p[o] / total;
}

/* m logisticLoss(theta, y, s, outs) -> the sum over the rows of s times
 * each row's log loss (learn's LearnLogistic _objective, before / n) */
static ClayPluginValue matrix_logistic_loss(ClayPluginObject self, int argc, ClayPluginValue *argv) {
    Matrix *m = matrix_of(self);
    if (!m) return CLAY_NIL;
    Logit L;
    if (!logit_args(m, argc, argv, "LearnNativeMatrix logisticLoss: expected (theta, y, weights, outputs) fitting the rows", &L)) return CLAY_NIL;
    float *z = (float *)malloc(L.outs * sizeof(float));
    if (!z) {
        logit_free(&L);
        api->raise("learn-native: out of memory", "RuntimeError");
        return CLAY_NIL;
    }
    float loss = 0.0f;
    for (size_t i = 0; i < m->rows; i++) {
        const Cell *r = m->cells + i * L.w;
        if (L.outs == 1) {
            float zz = logit_score(&L, 0, r);
            /* log(1 + exp(-|z|)) + max(z, 0) - y z */
            float l = log1p_clay(expf(-fabsf(zz))) + (zz > 0.0f ? zz : 0.0f);
            if (L.y[i] == 1) l = l - zz;
            loss = loss + L.s[i] * l;
        } else {
            for (size_t o = 0; o < L.outs; o++) z[o] = logit_score(&L, o, r);
            size_t top = 0;
            for (size_t q = 1; q < L.outs; q++) if (z[q] > z[top]) top = q;
            float mx = z[top];
            float rest = 0.0f;
            for (size_t q = 0; q < L.outs; q++) if (q != top) rest = rest + expf(z[q] - mx);
            loss = loss + L.s[i] * (mx + log1p_clay(rest) - z[L.y[i]]);
        }
    }
    free(z);
    logit_free(&L);
    return api->make_float(loss);
}

/* m logisticSums(theta, y, s, outs) -> [gradient, Hessian]: the sums over
 * the rows of learn's LearnLogistic _sumsBinary or _sumsSoftmax, the
 * Hessian's upper triangle only (the rest 0), before learn divides by n,
 * mirrors it and adds the penalty */
static ClayPluginValue matrix_logistic_sums(ClayPluginObject self, int argc, ClayPluginValue *argv) {
    Matrix *m = matrix_of(self);
    if (!m) return CLAY_NIL;
    Logit L;
    if (!logit_args(m, argc, argv, "LearnNativeMatrix logisticSums: expected (theta, y, weights, outputs) fitting the rows", &L)) return CLAY_NIL;
    size_t np = L.np, w = L.w, outs = L.outs;
    float *g = (float *)calloc(np, sizeof(float));
    float *h = (float *)calloc(np * np, sizeof(float));
    float *z = (float *)malloc(outs * sizeof(float));
    float *p = (float *)malloc(outs * sizeof(float));
    if (!g || !h || !z || !p) {
        free(g); free(h); free(z); free(p);
        logit_free(&L);
        api->raise("learn-native: out of memory", "RuntimeError");
        return CLAY_NIL;
    }
    for (size_t i = 0; i < m->rows; i++) {
        const Cell *r = m->cells + i * w;
        float si = L.s[i];
        if (outs == 1) {
            float pp = sigmoid_clay(logit_score(&L, 0, r));
            float res = si * (pp - (float)L.y[i]);
            float c = si * pp * (1.0f - pp);
            for (size_t j = 0; j < w; j++) {
                float rj = cell_float(&r[j]);
                g[j] = g[j] + res * rj;
                float cj = c * rj;
                float *row = h + j * np;
                for (size_t q = j; q < w; q++) row[q] = row[q] + cj * cell_float(&r[q]);
            }
        } else {
            for (size_t o = 0; o < outs; o++) z[o] = logit_score(&L, o, r);
            logit_softmax(z, outs, p);
            for (size_t a = 0; a < outs; a++) {
                float pa = p[a];
                float res = si * (pa - (L.y[i] == (int64_t)a ? 1.0f : 0.0f));
                size_t base = a * w;
                for (size_t j = 0; j < w; j++) g[base + j] = g[base + j] + res * cell_float(&r[j]);
                for (size_t b = a; b < outs; b++) {
                    float c = si * pa * ((a == b ? 1.0f : 0.0f) - p[b]);
                    size_t bb = b * w;
                    for (size_t j = 0; j < w; j++) {
                        float *row = h + (base + j) * np;
                        float cj = c * cell_float(&r[j]);
                        for (size_t q = (a == b ? j : 0); q < w; q++)
                            row[bb + q] = row[bb + q] + cj * cell_float(&r[q]);
                    }
                }
            }
        }
    }
    ClayPluginValue gv = api->array_new();
    for (size_t j = 0; j < np; j++) api->array_push(gv, api->make_float(g[j]));
    ClayPluginValue hv = api->array_new();
    for (size_t a = 0; a < np; a++) {
        ClayPluginValue row = api->array_new();
        for (size_t q = 0; q < np; q++) api->array_push(row, api->make_float(h[a * np + q]));
        api->array_push(hv, row);
        api->release(row);
    }
    free(g); free(h); free(z); free(p);
    logit_free(&L);
    ClayPluginValue out = api->array_new();
    api->array_push(out, gv);
    api->array_push(out, hv);
    api->release(gv);
    api->release(hv);
    return out;
}

/* ---- k-means and the silhouette: learn's LearnKMeans and LearnMetrics,
 * step for step (the rows are Floats there; Integers are as term takes them) */

/* Raises unless v is an Array of k >= 1 rows of d numbers; returns k */
static size_t rows_arg(ClayPluginValue v, size_t d, const char *who) {
    if (!api->is_array(v) || api->array_size(v) == 0) api->raise(who, "ArgumentError");
    size_t k = api->array_size(v);
    for (size_t c = 0; c < k; c++) check_row(api->array_get(v, c), d, 0, who);
    return k;
}

/* The squared distance from row r to q: 0, plus each column's term, in order */
static float sq_dist(const Cell *r, const Cell *q, size_t d) {
    float v = 0.0f;
    for (size_t j = 0; j < d; j++) v = v + term(&r[j], &q[j], 0);
    return v;
}

/* m kmeansStep(centers) -> [labels, distances, inertia, sums, counts]: each
 * row's nearest center (the first, on a tie) and its squared distance to it,
 * their sum, and each cluster's sum of its rows and number of them (learn's
 * LearnKMeans _step) */
static ClayPluginValue matrix_kmeans_step(ClayPluginObject self, int argc, ClayPluginValue *argv) {
    Matrix *m = matrix_of(self);
    if (!m) return CLAY_NIL;
    size_t d = m->cols, n = m->rows;
    const char *who = "LearnNativeMatrix kmeansStep: expected the centers, rows of as many numbers as the matrix's";
    if (argc < 1) {
        api->raise(who, "ArgumentError");
        return CLAY_NIL;
    }
    size_t k = rows_arg(argv[0], d, who);
    Cell *ctr = (Cell *)malloc(k * d * sizeof(Cell));
    float *sums = (float *)calloc(k * d, sizeof(float));
    intptr_t *counts = (intptr_t *)calloc(k, sizeof(intptr_t));
    if (!ctr || !sums || !counts) {
        free(ctr); free(sums); free(counts);
        api->raise("learn-native: out of memory", "RuntimeError");
        return CLAY_NIL;
    }
    for (size_t c = 0; c < k; c++) fill_row(api->array_get(argv[0], c), d, ctr + c * d);

    ClayPluginValue labels = api->array_new();
    ClayPluginValue dist = api->array_new();
    float total = 0.0f;
    for (size_t i = 0; i < n; i++) {
        const Cell *r = m->cells + i * d;
        size_t best = 0;
        float bd = sq_dist(r, ctr, d);
        for (size_t c = 1; c < k; c++) {
            float v = sq_dist(r, ctr + c * d, d);
            if (v < bd) { bd = v; best = c; }
        }
        api->array_push(labels, api->make_int((intptr_t)best));
        api->array_push(dist, api->make_float(bd));
        total = total + bd;
        float *s = sums + best * d;
        for (size_t j = 0; j < d; j++) s[j] = s[j] + cell_float(&r[j]);
        counts[best]++;
    }
    ClayPluginValue sv = api->array_new();
    ClayPluginValue cv = api->array_new();
    for (size_t c = 0; c < k; c++) {
        ClayPluginValue row = api->array_new();
        for (size_t j = 0; j < d; j++) api->array_push(row, api->make_float(sums[c * d + j]));
        api->array_push(sv, row);
        api->release(row);
        api->array_push(cv, api->make_int(counts[c]));
    }
    free(ctr); free(sums); free(counts);
    ClayPluginValue out = api->array_new();
    ClayPluginValue parts[5] = { labels, dist, api->make_float(total), sv, cv };
    for (int p = 0; p < 5; p++) {
        api->array_push(out, parts[p]);
        api->release(parts[p]);
    }
    return out;
}

/* m kmeansNearer(row, closest) -> [distances, sum]: each row's squared
 * distance to row, or closest's value for it when that is no larger
 * (closest nil: none), and their sum (learn's LearnKMeans _nearer) */
static ClayPluginValue matrix_kmeans_nearer(ClayPluginObject self, int argc, ClayPluginValue *argv) {
    Matrix *m = matrix_of(self);
    if (!m) return CLAY_NIL;
    size_t d = m->cols, n = m->rows;
    const char *who = "LearnNativeMatrix kmeansNearer: expected (row, closest): a row like the matrix's, and nil or a number for each row";
    if (argc < 1) {
        api->raise(who, "ArgumentError");
        return CLAY_NIL;
    }
    check_row(argv[0], d, 0, who);
    int have = argc > 1 && !api->is_nil(argv[1]);
    Cell c;
    if (have) {
        if (!api->is_array(argv[1]) || api->array_size(argv[1]) != n) api->raise(who, "ArgumentError");
        for (size_t i = 0; i < n; i++)
            if (!to_cell(api->array_get(argv[1], i), 0, &c)) api->raise(who, "ArgumentError");
    }
    Cell *q = (Cell *)malloc(d * sizeof(Cell));
    if (!q) {
        api->raise("learn-native: out of memory", "RuntimeError");
        return CLAY_NIL;
    }
    fill_row(argv[0], d, q);
    ClayPluginValue dist = api->array_new();
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float v = sq_dist(m->cells + i * d, q, d);
        if (have) {
            to_cell(api->array_get(argv[1], i), 0, &c);
            float was = cell_float(&c);
            if (was <= v) v = was;
        }
        api->array_push(dist, api->make_float(v));
        sum = sum + v;
    }
    free(q);
    ClayPluginValue out = api->array_new();
    api->array_push(out, dist);
    api->release(dist);
    api->array_push(out, api->make_float(sum));
    return out;
}

/* m silhouetteSums(clusters, k) -> for each row, k sums: of its euclidean
 * distances to the rows of each cluster (clusters: each row's index, 0 to
 * k - 1). Each pair once, in learn's order: row i, then each later row j,
 * adding to i's sum for j's cluster and to j's for i's (learn's
 * LearnMetrics _silhouetteSums) */
static ClayPluginValue matrix_silhouette_sums(ClayPluginObject self, int argc, ClayPluginValue *argv) {
    Matrix *m = matrix_of(self);
    if (!m) return CLAY_NIL;
    size_t d = m->cols, n = m->rows;
    const char *who = "LearnNativeMatrix silhouetteSums: expected (clusters, k): a cluster from 0 to k - 1 for each row";
    if (argc < 2 || !api->is_int(argv[1]) || api->to_int(argv[1]) < 1 ||
        !api->is_array(argv[0]) || api->array_size(argv[0]) != n) {
        api->raise(who, "ArgumentError");
        return CLAY_NIL;
    }
    size_t k = (size_t)api->to_int(argv[1]);
    for (size_t i = 0; i < n; i++) {
        ClayPluginValue v = api->array_get(argv[0], i);
        if (!api->is_int(v) || api->to_int(v) < 0 || (size_t)api->to_int(v) >= k) api->raise(who, "ArgumentError");
    }
    size_t *cl = (size_t *)malloc(n * sizeof(size_t));
    float *sums = (float *)calloc(n * k, sizeof(float));
    if (!cl || !sums) {
        free(cl); free(sums);
        api->raise("learn-native: out of memory", "RuntimeError");
        return CLAY_NIL;
    }
    for (size_t i = 0; i < n; i++) cl[i] = (size_t)api->to_int(api->array_get(argv[0], i));
    for (size_t i = 0; i < n; i++) {
        const Cell *ri = m->cells + i * d;
        float *si = sums + i * k;
        for (size_t j = i + 1; j < n; j++) {
            float dist = sqrtf(sq_dist(ri, m->cells + j * d, d));
            si[cl[j]] = si[cl[j]] + dist;
            float *sj = sums + j * k;
            sj[cl[i]] = sj[cl[i]] + dist;
        }
    }
    ClayPluginValue out = api->array_new();
    for (size_t i = 0; i < n; i++) {
        ClayPluginValue row = api->array_new();
        for (size_t c = 0; c < k; c++) api->array_push(row, api->make_float(sums[i * k + c]));
        api->array_push(out, row);
        api->release(row);
    }
    free(cl); free(sums);
    return out;
}

static ClayPluginMethod methods[] = {
    { "create",        matrix_create },
    { "rows",          matrix_rows },
    { "cols",          matrix_cols },
    { "nearest",       matrix_nearest },
    { "distancesTo",   matrix_distances_to },
    { "logisticLoss",  matrix_logistic_loss },
    { "logisticSums",  matrix_logistic_sums },
    { "kmeansStep",    matrix_kmeans_step },
    { "kmeansNearer",  matrix_kmeans_nearer },
    { "silhouetteSums", matrix_silhouette_sums },
    { NULL, NULL }
};

CLAY_PLUGIN_EXPORT void learn_native_plugin_init(const ClayPluginAPI *clay_api) {
    api = clay_api;
    ClayPluginType def = { "LearnNativeMatrix", methods, matrix_free, sizeof(Matrix) };
    api->register_type(&def);
}
