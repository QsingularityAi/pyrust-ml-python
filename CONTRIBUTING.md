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
