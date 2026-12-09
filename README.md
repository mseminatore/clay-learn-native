# learn-native

A C kernel for the [learn](https://github.com/mseminatore/clay-learn) brick. With it imported,
learn's k-nearest neighbours, k-NN imputer, k-means and silhouette score do their distance work
in C, and its logistic regression the sums over the rows that each fitting step repeats: the
same results, to the last bit, 5 to 70 times faster. learn works without it; this brick only
makes it faster. Needs Clay 0.3.18 or later; logistic regression uses it from learn 0.2.2, and
k-means and the silhouette from learn 0.3.1.

It is a native brick: its C is compiled with your C compiler the first time it is imported (and
kept in `build/`), so it needs a C compiler on the machine. learn itself is plain Clay, which is
why the kernel is a separate brick.

```clay
import("learn")
import("learn-native")

Learn native            // true: the kernel is in use
knn = Learn knnClassifier(#{k: 5}) fit(xTrain, yTrain)
knn predict(xTest)      // as without learn-native, only faster
```

`Learn useNative(false)` goes back to the Clay code, to compare or to time the two.

## How much faster

On a table the size of the Pima diabetes data (614 training rows, 8 columns), on one machine:

| | learn alone | with learn-native |
|---|---|---|
| k-NN predictions for 154 rows | 307 ms | 13 ms |
| k-NN imputer, fit and fill 768 rows | 970 ms | 205 ms |
| a 10-setting grid search, 5-fold, imputing and scaling in each fold | 23.4 s | 2.5 s |
| logistic regression, fit 768 rows | 220 ms | 21 ms |
| logistic regression, a 4-setting grid search, 5-fold, scaling in each fold | 3.1 s | 0.84 s |
| k-means, 3 clusters, 768 rows | 186 ms | 15 ms |
| k-means, 8 clusters, 10 starts | 6.9 s | 94 ms |
| silhouette score of 768 rows | 1.2 s | 22 ms |
| choosing k from 2 to 8 by the silhouette | 11 s | 0.28 s |

The imputer gains less: only its distances are in C, and choosing each gap's neighbours stays in
Clay. So do cross-validation and grid search: around each fit, checking the rows, scaling and
scoring are Clay.

## The same results

Each step is done as learn's Clay code does it: an Integer minus an Integer is exact, and so is
its square, before it meets a Float; anything with a Float is computed in 32-bit floats, as Clay's
floats are; square roots are `sqrtf`, as `Math sqrt` is, exponentials `expf`, as `Math exp`
is, and logarithms the double `log` rounded to a float, as `Math log` is; sums run in learn's
order; neighbours at equal distances keep the earlier row first. The C is compiled with `-ffp-contract=off` on macOS and Linux, since a fused multiply-add
rounds differently (MSVC doesn't fuse them by default). The tests compare the kernel with a Clay copy of those steps on rows of Integers,
Floats and both, and expect equality.

## Using the kernel directly

`LearnNative matrix(rows)` keeps an Array of rows (numbers, or nil) in C:

| Method | Gives |
|---|---|
| `rows`, `cols` | its size |
| `nearest(row, k, manhattan)` | `[indices, distances]` of the `k` rows nearest to `row`, nearest first; `manhattan` 1 for the sum of absolute differences, 0 for euclidean |
| `distancesTo(row)` | each row's distance to `row` over the columns both have, scaled up for the ones left out (scikit-learn's nan-euclidean), or nil when they share none; `row` may hold nils |
| `logisticLoss(theta, y, weights, outputs)` | the sum over the rows of each row's weight times its log loss, for logistic regression's weights `theta` (each output's weights then its intercept, the rows ending in 1), class indices `y`, and `outputs` (1 for two classes, else one per class) |
| `logisticSums(theta, y, weights, outputs)` | `[gradient, Hessian]` of that sum: the Hessian's upper triangle, the rest 0 |
| `kmeansStep(centers)` | `[labels, distances, inertia, sums, counts]`: each row's nearest center (the first, on a tie) and its squared distance to it, their sum, and each cluster's sum of its rows and number of rows |
| `kmeansNearer(row, closest)` | `[distances, sum]`: each row's squared distance to `row`, or its value in `closest` when that is no larger (`closest` nil: none), and their sum (k-means++'s step) |
| `silhouetteSums(clusters, k)` | for each row, `k` sums of its distances to the rows of each cluster (`clusters`: each row's cluster, 0 to `k` − 1) |

```clay
m = LearnNative matrix([[1, 2], [3, 4], [0, 0]])
m nearest([0, 1], 2, 0)        // [[2, 0], [1, 1.4142135]]
m distancesTo([1, nil])        // [0, 2.828427, 1.4142135]
```

## Install

```sh
clay bricks add github.com/mseminatore/clay-learn-native learn-native
```

`clay bricks add` says that a brick runs C code and asks before going ahead.

## Develop

```sh
clay tests/test_learn_native.clay       # builds the plugin on first use
```

The plugin is cached in `build/` (not committed); delete it to force a rebuild. To debug, add
`"-g", "-O0"` to `cflags` in `brick.json` and run under `lldb` or `gdb`. For memory errors, run
the tests with a Clay built with `-fsanitize=address`: the plugin is built with the same flags.

`.github/workflows/test.yml` runs the tests on Linux, macOS and Windows for every push and pull
request, which is where a native brick's platform differences show up.
