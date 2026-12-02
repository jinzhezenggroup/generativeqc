# Custom XC functionals

**Available:** `generativeqc.extensions.xc` provides two versioned public
surfaces:

- **Audited component composition** (`compose`, `named`, `inspect`): combines
  already-audited XC components with exact integer/rational coefficient and
  spin identities.
- **Restricted scalar XC expressions** (`expression`, `compile_expression`,
  `compile_expression_method`): parses and compiles string-declared polynomial
  or semilocal energy-density formulas over `rho`, optional `sigma`, and
  optional `tau`; see the
  [custom XC scalar expression contract](../custom_xc_expressions.md).

A declared component, expression, or exact-exchange fraction does not itself
establish backend, grid, derivative, or molecular endpoint qualification.

**Not available:** arbitrary Python callbacks in device execution, an XC
expression decorator, unconstrained Python code evaluation, or a
custom-primitive device ABI. User-defined density formulas are restricted to
the documented expression language and domain checks. Some metadata can be
represented without being executable as a complete MethodIR composition.

Follow the [programmable extension API](../extensions.md) for the
supported composition example and the current AOT/JIT boundary, and
[custom XC scalar expressions](../custom_xc_expressions.md) for the expression
language and compilation contract. For capability interpretation, see the
[reference](../../reference/capabilities.md).
