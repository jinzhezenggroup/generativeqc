"""Canonical RCCSD denominator algebra with the original FP64 grouping.

The physical gap is checked before applying the level shift. In particular,
the doubles consumer must not sum already shifted singles: that changes the
rounding contract. Explicit supplied denominators never use this expression.
"""

from generativeqc_compiler.tensor.ir import TensorSpec, add, input_tensor
from generativeqc_compiler.tensor.program import Program
from generativeqc_compiler.tensor.scalar_cpp import emit_scalar_cpp


def canonical_denominator_program(*, doubles: bool) -> Program:
    """Return physical and shifted scalar gaps without reassociation."""
    scalar = TensorSpec((), role="input")
    ei, ea, shift = (input_tensor(name, scalar) for name in ("ei", "ea", "shift"))
    physical = add(ei, ea, coefficients=(1, -1))
    if doubles:
        ej, eb = (input_tensor(name, scalar) for name in ("ej", "eb"))
        physical = add(physical, add(ej, eb, coefficients=(1, -1)))
    return Program(
        {
            "physical": physical,
            "shifted": add(physical, shift, coefficients=(1, -2 if doubles else -1)),
        },
        provenance={"denominator": "canonical RCCSD ordered pair gaps, FP64"},
    )


def canonical_denominators_cpp() -> str:
    """One scalar IR serves host admission and fused CPU/CUDA consumers.

    Both generated core headers can be used independently. The guard publishes
    this common definition once, outside their potentially different namespaces.
    No full denominator tensor or separate reconstruction kernel is emitted.
    """
    functions = []
    for doubles in (False, True):
        name = "canonical_double" if doubles else "canonical_single"
        order = ("ei", "ea", "ej", "eb", "shift") if doubles else ("ei", "ea", "shift")
        code = emit_scalar_cpp(
            canonical_denominator_program(doubles=doubles),
            function_name=name,
            input_order=order,
            output_order=("physical", "shifted"),
            caller_owned_checks=True,
            ordered_native_sums=True,
            output_dependency_order=True,
        )
        functions.append(code.replace("inline bool", "GENERATIVEQC_CC_HD inline bool"))
    return "\n".join(
        [
            "#ifndef GENERATIVEQC_CANONICAL_DENOMINATORS_DEFINED",
            "#define GENERATIVEQC_CANONICAL_DENOMINATORS_DEFINED",
            "#if defined(__CUDACC__)",
            "#define GENERATIVEQC_CC_HD __host__ __device__",
            "#else",
            "#define GENERATIVEQC_CC_HD",
            "#endif",
            "namespace generativeqc::cc::generated {",
            *functions,
            "GENERATIVEQC_CC_HD inline double canonical_d2_at(std::size_t flat,std::size_t o,std::size_t v,const double* eps,double shift){",
            "  const auto b=flat%v; flat/=v; const auto a=flat%v; flat/=v;",
            "  const auto j=flat%o,i=flat/o; double physical,shifted;",
            "  canonical_double(eps[i],eps[o+a],eps[j],eps[o+b],shift,physical,shifted);",
            "  return shifted;",
            "}",
            "}  // namespace generativeqc::cc::generated",
            "#undef GENERATIVEQC_CC_HD",
            "#endif",
        ]
    )
