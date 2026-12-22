# Contributing

Use a native Apple Silicon Python 3.11–3.14 environment and the Xcode
Command Line Tools. From the project root, build and test with

```sh
python -m pip install '.[test]' build
python -m unittest discover -s tests -v
python scripts/check_notebook.py
python -m build
```

Reinstall after source edits. Run the NumPy-only tests in a separate
environment with `python -m pip install .`. The optional integration test
requires pandas and scikit-learn.

## Implementation

The Python modules in `src/pyrust_ml` provide estimators and validation.
The Cython extension in `_native.pyx` connects typed buffers to native loops.
The kernels directory adapts the MIT-licensed
[PyRust ML v0.1.1](https://github.com/QsingularityAi/pyrust-ml/tree/v0.1.1)
code. The .pyr files document element operations. Their C equivalents are
included directly for source builds. Check both versions when editing
these operations. Apple libdispatch splits independent work across cores.
Keep Python object access outside regions that release the GIL.

Add regression tests covering the public estimator and relevant boundary
conditions. Report timing and quality together using the
[benchmark instructions](benchmarks/RESULTS.md). Include the CPU model
when sharing results. Avoid using timing thresholds in unit tests.

## Packaging

Build wheels with `MACOSX_DEPLOYMENT_TARGET=12.0 python -m build --wheel`
for each supported interpreter in a clean environment. Test the installed
wheels outside the source tree and verify the extension's dynamic libraries
with `otool -L`. Run `python scripts/install_manifest.py` with all four
wheels in dist before tagging. Publish those exact files to preserve the
hashes in install.txt.

## Metal testing

The extension links Apple Metal and Foundation. The Objective-C bridge in
`kernels/bridge.m` compiles the bundled `compute.metal` at runtime. The
Python wrappers in `_metal.py` own dispatch shapes and validate buffers.
Keep the argument order and byte widths synchronized across all three files.
Change selection thresholds in `backend.py` only after measuring full calls
including CPU stages and synchronization.

Run the tests on a Mac with an accessible Metal device before release.
Hardware tests skip when no GPU is available, including on some hosted
runners. Verify `python -c "import pyrust_ml as p; assert p.metal_available()"`
first. The full benchmark requires a GPU and checks each backend against CPU.

### Metal buffer lifetime

Keep command completion and readback inside the timed public call. The
shared event belongs to one scratch set. The pool lends that set to a
single dispatch until the event signals or the command has completed.
Tests cover concurrent requests, mutation between calls and independent
outputs. Each call uploads its own input unless it receives a private
`FitBuffer` for an iterative solver. Keep that object local to the fit.
Never reuse it across independent calls, even for the same array address.

A shared result owns its buffer until the final Python view is released.
Keep the output pool separate from the encoder scratch pool. Tests must
preserve a slice across other dispatches, concurrent writes and refits.
An input validation failure still has to drain the command before any
storage can be recycled.

For parity checks, exercise compact and large Newton designs, feature
counts with and without SIMD tails, repeated fits, tied labels, and
Gaussian blocks containing only one class. Compare discrete labels exactly.
Include forced Metal and CPU timings alongside auto, and report changes
in measured time separately from changes in wins against scikit-learn.

To regenerate the [Metal release comparison](benchmarks/METAL.md), run
`python benchmarks/compare_releases.py` after the benchmark in a clone
that contains the v0.2.2 tag. The script pairs rows by estimator and
dimensions, then compares each release to its own scikit-learn timings.

Run `python benchmarks/dispatch.py` for a separate latency diagnostic.
It reports 10th, 50th and 90th percentiles for 100 synchronous calls
after warmup. Each sample includes submission, input and output handling,
GPU execution and synchronization. This measures a complete operation.
It cannot isolate driver overhead. Keep these numbers separate from the
68 scikit-learn comparisons.

## PyRust Array

The build runs the bundled PyRust kernel frontend in `compiler/pyrust.py`
over `compiler/*.pyr`. Edit those sources and rebuild in a clean build
directory when changing arithmetic. The generated header under
`build/generated` feeds `kernels/array.h`. The frontend checks flat float32
loops. The Python runtime handles dimensions and broadcasting. The fitted
pipeline uses dedicated C and Metal implementations. Preserve both strict
stage rounding and the separate opt-in folded path. Keep storage owners
alive until commands complete and verify buffer dimensions before binding.
Test fixed feature widths and generic tails, concurrent submissions,
noncontiguous views and NumPy interoperability in `tests/test_array.py`.
See [array benchmarks](benchmarks/ARRAY.md) for reproduction commands.

## Reproduce the v0.2.3 diagnostics

Use a checkout with the v0.2.2 tag and the installed release wheel on an
Apple Silicon Mac with an available Metal device. Run the timing suites
one at a time. The paired benchmark is the primary comparison. The extra
runs measure repeated calls and the effect of reusing one input allocation.

```sh
python benchmarks/compare.py
python benchmarks/report.py
python benchmarks/compare_releases.py
python benchmarks/dispatch.py
python benchmarks/resident.py
python benchmarks/short_calls.py
python benchmarks/regression_report.py
```

The [resident benchmark](benchmarks/RESIDENT.md) checks the number of
input bytes directly bound to the GPU before timing. Avoid counting a
preloaded input or an amortized batch as a synchronous single-call win.
The [pipeline report](benchmarks/ARRAY.md) describes its separate v0.1.3
baseline and reproduction steps.

The [regression report](benchmarks/REGRESSIONS.md) needs both v0.2.1
and v0.2.2 tags. A change in the paired winner and a change in the
median latency of repeated calls measure different aspects of performance.

## Cross-version output checks

Run [holdout.py](benchmarks/holdout.py) twice in the same Python environment
with the same scikit-learn and NumPy versions. The examples below use
the test dependencies and a clean shell without a custom PYTHONPATH.
Both installs require access to the Metal device.

```sh
work=$(mktemp -d)
python -m pip install -r https://raw.githubusercontent.com/QsingularityAi/pyrust-ml-python/v0.2.2/install.txt
python benchmarks/holdout.py "$work/previous.npz"
python -m pip install -r install.txt
python benchmarks/holdout.py "$work/previous.npz"
```

The first run creates a reference file. The second regenerates
[holdout.json](benchmarks/holdout.json). The script uses Iris, Wine and
Digits from scikit-learn with a fixed stratified 25% test split. It
computes standardization parameters on training rows. For each dataset,
it compares binary and multiclass predictions from four classifiers, and
checks KMeans centers, training labels, test labels, inertia and iteration
count. PCA projections allow a small floating-point tolerance. The report
also records whether each result matched exactly. These checks are
independent of the 68 timing comparisons.
