# Generated documentation and data

## Build and check the documentation

From the repository root, with a Python virtual environment active:

```console
python -m pip install -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

Open `docs/_build/html/index.html`. The build renders the Python API and
method catalog from the source checkout.

## Generated inputs and outputs

| Path | Owner or consumer |
| --- | --- |
| `docs/public_methods.md` | `tools/render_public_methods_doc.py` fills the shell at Sphinx `source-read` from the method manifest and automatic Libxc data. |
| `docs/reference/api.md` | `tools/render_python_api_doc.py` fills the shell from the public Python modules and docstrings. |
| `manifests/codegen_capabilities.json` | Code-generation validation tooling. |
| `manifests/cuda_ownership/` | CUDA ownership and reporting tools. |
| `docs/libxc_bulk_import.md` and `docs/libxc_maple_coverage.md` | The hashed Libxc importer report and generated importer-coverage snapshot. |

`python/generativeqc/_generated_methods.py` is the runtime loader for the
public-method manifest bundled into wheels. To relocate a generated artifact,
update its producer, consumers and CI checks together.

## Public Python API documentation

`tools/render_python_api_doc.py` discovers public `generativeqc` modules from
literal `__all__` declarations and renders `docs/reference/api.md` during Sphinx
`source-read`. Private modules are not independently published.

Run `python tools/check_public_api_docstrings.py --ruff ruff` after installing
`docs/requirements.txt`. This same gate runs in Documentation CI and pre-commit.
Ruff checks module and definition docstrings in every discovered public module.
The import-free AST audit follows first-party re-exports and additionally requires
docstrings on their defining classes/functions and explicitly defined public
methods, constructors, magic methods, properties, and nested public classes.
It excludes private helpers, unrelated implementation definitions, and inherited
or generated methods; a re-export does not make its entire implementation module
public. Add member documentation at the defining source, preserving its behavior.
