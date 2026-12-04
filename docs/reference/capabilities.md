# Capability sources and interpretation

Look up selectors in the public method catalog. Check
`Calculator.capabilities` for the properties available to your calculation.

## Public method discovery

The generated [public method catalog](../public_methods.md) is the documentation
view of the public selector inventory. Sphinx renders it from:

- `manifests/public_methods.json` for stable native ABI/provider registrations;
- compiler-discovered DFT selectors;
- public composite selectors; and
- the automatic pinned-Libxc semilocal inventory and explicit blacklist.

The Python-free runtime exposes native registrations and generated MethodIR
compositions through separate discovery views:

```bash
generativeqc methods --libxc --json
generativeqc methods --compositions --json
```

See the [native CLI guide](../user/native_cli.md) for the scope of each view.
For built-in KS selectors resolved through the installed native catalog,
Python shares the binding used by the SDK and CLI. An explicit grid or tile
changes execution settings on that binding. See
[model binding](../developer/ks_execution.md#model-binding) for graph
validation and compatibility with older libraries.

## Execution-context capabilities

After the method, backend, basis, spin, precision, density-fitting mode, ECP,
grid, and other execution choices are fixed, `Calculator.capabilities` is the
authoritative public capability view for that calculation. Prepared batches
expose the corresponding contextual capability record.

Preparation and execution check each system's geometry, electron count,
resources, and convergence. Contextual properties can therefore be more
specific than the stable native ABI registrations.

## Low-level compiler and backend evidence

`manifests/codegen_capabilities.json` records shell/code-generation capability
evidence. `manifests/cuda_ownership/` records CUDA semantic ownership. The generated
[bulk Libxc import report](../libxc_bulk_import.md) and
[Maple importer coverage](../libxc_maple_coverage.md) describe importer state.

The [native Libxc qualification report](libxc_qualification.md) records
source-bound CPU/CUDA molecular measurements for identified methods, products,
and fixtures. CI regenerates it from retained native receipts.
