# Bundled Gaussian basis catalog

This table is generated at documentation build time from the same data the
native SDK, CLI and Python package use. Discovery lists available basis data,
not a guarantee that every method, backend, derivative or representation can
execute with it. See [local basis data and execution contracts](../user/external_basis.md).

<!-- bundled-basis-table -->

Use `generativeqc basis list --json` to query the canonical selectors in an
installed CLI. Quote selectors containing `*` or parentheses in a shell. For
example, use `--basis '6-31g**'` or `--basis '6-31g(d,p)'`.

For conventional spherical Dunning calculations, select `--representation spherical`
in the CLI or `basis_representation="spherical"` in `Calculator`.

To update the catalog, regenerate the repository-owned data from the pinned
upstream package (`basis_set_exchange==0.11`):

```bash
python tools/generate_basis_pack.py data/basis_pack.json
```
