/* learn_native.c -- the C kernel of the learn-native brick: the distance work
 * of the learn brick's k-nearest neighbours and k-NN imputer.
 *
 * It registers one prototype, LearnNativeMatrix: a table of rows held in C,
 * made from an Array of rows once (at fit) and searched many times.
 *
 *   m = LearnNativeMatrix create(rows)       rows of Integers, Floats and nils
 *   m nearest(row, k, manhattan)             [indices, distances] of the k nearest
 *   m distancesTo(row)                       each row's nan-euclidean distance, or nil
 *
 * The results are exactly what learn's Clay code computes, so a program gives
 * the same answers with this brick and without it. That means doing each step
 * as Clay does: an Integer minus an Integer is an exact integer, and its
 * square exact, before either meets a Float; arithmetic with a Float is done
 * in 32-bit floats; sqrt is sqrtf, as Math sqrt is. (brick.json compiles with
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

static ClayPluginMethod methods[] = {
    { "create",      matrix_create },
    { "rows",        matrix_rows },
    { "cols",        matrix_cols },
    { "nearest",     matrix_nearest },
    { "distancesTo", matrix_distances_to },
    { NULL, NULL }
};

CLAY_PLUGIN_EXPORT void learn_native_plugin_init(const ClayPluginAPI *clay_api) {
    api = clay_api;
    ClayPluginType def = { "LearnNativeMatrix", methods, matrix_free, sizeof(Matrix) };
    api->register_type(&def);
}
