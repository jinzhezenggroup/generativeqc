"""Thin Python interface to the versioned native GENERATIVEQC ABI.

Only the core user-facing calculation, basis, batch, precision, CBS, and
harmonic-vibration interfaces are re-exported at top level. Specialist and
diagnostic APIs live in their dedicated submodules (for example
``generativeqc.dispersion``, ``generativeqc.double_hybrid``,
``generativeqc.wavefunction``, ``generativeqc.solvation``, ``generativeqc.elements``,
``generativeqc.constants``, ``generativeqc.accuracy``,
``generativeqc.resources_planning``, ``generativeqc.spin_roots``,
``generativeqc.orbital_stability``, and ``generativeqc.progressive_controller``).
"""

from generativeqc_compiler.common.resources import (
    ResourceAllocationError,
    ResourceBudget,
)
from generativeqc_compiler.dft.grid import GridPolicy, GridProfile, GridSpec

from ._cuda_runtime import install_native_loader as _install_native_loader
from ._electronic_properties import ElectronicDensity
from .basis import BasisProvenance, BasisSet, BasisShell, ElementBasis, load_basis
from .basis_capabilities import basis_capability
from .basis_import import import_bse
from .batch import BatchItemResult, BatchResult, PreparedBatch
from .calculator import (
    Atom,
    Calculator,
    CcSinglesDiagnostic,
    CorrelationResult,
    MethodCapabilities,
    Primitive,
    Result,
    Shell,
    method_capabilities,
)
from .cbs import CBSBasis, CBSComponent, CBSResult, CCSDTCBSCalculator
from .initial_guess import InitialGuessSpec
from .ks import FunctionalSpec, KsOptions
from .periodic import Cell
from .precision_policy import (
    PrecisionBudgetError,
    PrecisionCalculator,
    PrecisionError,
    PrecisionPolicy,
    PrecisionSolve,
    PrecisionValidation,
)
from .r2scan3c import load_gqc_rxn3c_basis, load_r2scan3c_basis
from .vibrations import HarmonicAnalysis, analyze_harmonic_modes

_install_native_loader()
del _install_native_loader

__all__ = [
    "Atom",
    "BasisProvenance",
    "BasisSet",
    "BasisShell",
    "BatchItemResult",
    "BatchResult",
    "CBSBasis",
    "CBSComponent",
    "CBSResult",
    "CCSDTCBSCalculator",
    "Calculator",
    "CcSinglesDiagnostic",
    "Cell",
    "CorrelationResult",
    "ElectronicDensity",
    "ElementBasis",
    "FunctionalSpec",
    "GridPolicy",
    "GridProfile",
    "GridSpec",
    "HarmonicAnalysis",
    "InitialGuessSpec",
    "KsOptions",
    "MethodCapabilities",
    "PrecisionBudgetError",
    "PrecisionCalculator",
    "PrecisionError",
    "PrecisionPolicy",
    "PrecisionSolve",
    "PrecisionValidation",
    "PreparedBatch",
    "Primitive",
    "ResourceAllocationError",
    "ResourceBudget",
    "Result",
    "Shell",
    "analyze_harmonic_modes",
    "basis_capability",
    "import_bse",
    "load_basis",
    "load_gqc_rxn3c_basis",
    "load_r2scan3c_basis",
    "method_capabilities",
]
try:
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _package_version

    __version__ = _package_version("generativeqc")
except PackageNotFoundError:
    __version__ = "0.1.1"
