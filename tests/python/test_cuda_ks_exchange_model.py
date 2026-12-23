"""Exercise the actual final-state model predicate, without a CUDA runtime.

Small record fixtures isolate admission from grid/provider numerical validators;
those validators and the full GPU state-export tests remain separate gates.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from conftest import NativeCxx

import pytest
from test_ks_point_batch_resources import (
    _configure_stationary_domains,
    _generate_host_split_hybrid_programs,
    _generate_stationary_nlc_parameters,
)

ROOT = Path(__file__).resolve().parents[2]
PREFIX = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include "dft/cosx_ks_model.hpp"
#include "dft/global_hybrid_fock.hpp"
#include "dft/host_range_program.hpp"
#include "dft/r2scan_rvv10_model.hpp"
#include "dft/xc_user_expression_ks_abi.hpp"
#include "generated_m06_2x_stationary_host.hpp"
#include "generated_mn15_stationary_host.hpp"
namespace user_expression = generativeqc::dft::user_expression;
using generativeqc::dft::cosx_ks_fock_matches;
using generativeqc::dft::public_cosx_v1_spec;
using generativeqc::dft::kCudaR2scanVariational;
using generativeqc::dft::kCudaR2scanVariationalDomain;
using generativeqc::dft::r2scan_rvv10_model_matches;
using generativeqc::dft::SemilocalFamily;
using generativeqc::dft::global_hybrid_composition;
using generativeqc::dft::cuda_global_hybrid_jk_match;
using generativeqc::dft::semilocal_family_metadata_from_code;
using generativeqc::dft::semilocal_family_domain_version;
using generativeqc::dft::semilocal_family_has_cuda_ks;
namespace generativeqc::dft::generated {
// These fixtures do not link any host range point programs.
std::span<const HostRangePoint> host_range_points() noexcept { return {}; }
}
namespace generated {
using namespace generativeqc::dft::generated;
struct SemilocalPointProgram { std::uint32_t domain_version{1}; };
struct AutomaticLibxcEntry {
 const SemilocalPointProgram* program{};
 constexpr explicit operator bool() const noexcept { return program != nullptr; }
};
AutomaticLibxcEntry automatic_libxc_entry(std::uint32_t) noexcept { return {}; }
}
namespace nlc {
using generativeqc::dft::nlc::Vv10Parameters;
enum class Vv10DensityDomain { MolecularV1 };
}
namespace scf = generativeqc::scf;
using Fock = scf::ResolvedFockBuild;
namespace generativeqc::scf {
FockCosxSpec make_cosx_v1_spec(std::size_t, std::size_t, std::size_t, unsigned,
                              double, std::array<double, 119>) {
 throw std::logic_error("COSX identity is outside this probe");
}
// Preserve the basic finite-coefficient contract of the independent validator.
void validate_resolved_fock_build(const Fock& f) {
 if(!std::isfinite(f.spec.exchange.coefficient))throw std::invalid_argument("coefficient");
}
void require_wb97mv_composition(const Fock&,const Fock&,const nlc::Vv10Parameters&) {throw std::invalid_argument("not this scope");}
void require_gqc_rxn3c_composition(const Fock&,const Fock&) {throw std::invalid_argument("not this scope");}
}
struct Grid {
 unsigned partition_iterations=3;
 bool operator==(const Grid&) const = default;
};
struct Model {unsigned version=1,functional=1,scf_domain_version=1,tile_points=257,owner=1,spins=1;
 int device=0; Grid grid;double semilocal_exchange_scale=1,semilocal_correlation_scale=1;
 std::optional<Fock> range_correction;
 std::optional<nlc::Vv10Parameters> nonlocal_correlation;
 std::optional<Grid> nonlocal_grid;
 nlc::Vv10DensityDomain nonlocal_density_domain=nlc::Vv10DensityDomain::MolecularV1;
 std::string user_expression_identity;};
struct KsFinalStateIdentity {
 Model model;
 struct {Fock model;std::vector<unsigned> occupied{1};} determinant;
};
void validate_grid_spec(Grid grid) {if(!grid.partition_iterations)throw std::invalid_argument("grid");}
"""
DRIVER = r"""
int main(int argc,char** argv) {
 if(argc!=5)return 99;
 const std::string mode=argv[1];
 const unsigned functional=std::strtoul(argv[2],nullptr,10),spins=std::strtoul(argv[3],nullptr,10);
 const bool expected=std::atoi(argv[4])!=0;
 KsFinalStateIdentity state;
 state.model.functional=functional;state.model.spins=spins;
 state.determinant.occupied.assign(spins,1);
 auto& f=state.determinant.model;
 f.backend=scf::FockBackend::Cuda;
 f.schedule=scf::FockSchedule::CudaIndependent;
 f.metric_relative_threshold=1e-10;
 f.spec.derivative_order=0;
 f.spec.spin=spins==1?scf::FockSpin::Restricted:scf::FockSpin::Unrestricted;
 f.spec.exchange.coefficient=spins==1?-0.125:-0.25;
 // Every PBE hybrid negative starts from the actual PBE0 composition.
 // Unit-scaled semilocal PBE plus 25% K is a different Hamiltonian.
 if(functional==1)state.model.semilocal_exchange_scale=0.75;
 if(mode=="no-exchange") {
   f.spec.exchange.present=false;state.model.semilocal_exchange_scale=1;
 }
 else if(mode=="unscaled-pbe-k" || mode=="unscaled-pbe-df") {
   state.model.semilocal_exchange_scale=1;
   if(mode=="unscaled-pbe-df") {
     f.spec.coulomb.approximation=scf::FockApproximation::DensityFitted;
     f.spec.exchange.approximation=scf::FockApproximation::DensityFitted;
   }
 }
 else if(mode=="cpu" || mode=="cpu-scaled") {
   f.backend=scf::FockBackend::Cpu;state.model.device=-1;
   state.model.semilocal_exchange_scale=1;
   if(mode=="cpu-scaled")state.model.semilocal_exchange_scale=0.75;
 }
 else if(mode=="df-jk") {
   f.spec.coulomb.approximation=scf::FockApproximation::DensityFitted;
   f.spec.exchange.approximation=scf::FockApproximation::DensityFitted;
 }
 else if(mode=="df-j")f.spec.coulomb.approximation=scf::FockApproximation::DensityFitted;
 else if(mode=="df-k")f.spec.exchange.approximation=scf::FockApproximation::DensityFitted;
 else if(mode=="range-k")f.spec.exchange.op=scf::FockOperator::LongRange;
 else if(mode=="range-decoration")state.model.range_correction=Fock{};
 else if(mode=="nlc-decoration")state.model.nonlocal_correlation.emplace();
 else if(mode=="scale-x")state.model.semilocal_exchange_scale=0.73;
 else if(mode=="scale-c")state.model.semilocal_correlation_scale=0.5;
 else if(mode=="pbe0")state.model.semilocal_exchange_scale=0.75;
 else if(mode.rfind("pbe0-df",0)==0) {
   state.model.semilocal_exchange_scale=0.75;
   f.spec.coulomb.approximation=scf::FockApproximation::DensityFitted;
   f.spec.exchange.approximation=scf::FockApproximation::DensityFitted;
   if(mode=="pbe0-df-wrong-k")f.spec.exchange.coefficient=-0.2;
   else if(mode=="pbe0-df-mixed-j")f.spec.coulomb.approximation=scf::FockApproximation::Exact;
   else if(mode=="pbe0-df-mixed-k")f.spec.exchange.approximation=scf::FockApproximation::Exact;
   else if(mode=="pbe0-df-range")state.model.range_correction=Fock{};
   else if(mode=="pbe0-df-nlc")state.model.nonlocal_correlation.emplace();
   else if(mode=="pbe0-df-scale-x")state.model.semilocal_exchange_scale=0.8;
   else if(mode=="pbe0-df-scale-c")state.model.semilocal_correlation_scale=0.9;
 }
 else if(mode=="pbe0-wrong-k") {
   state.model.semilocal_exchange_scale=0.75;f.spec.exchange.coefficient=-0.2;
 }
 else if(mode=="pbe0-range-decoration") {
   state.model.semilocal_exchange_scale=0.75;state.model.range_correction=Fock{};
 }
 else if(mode=="pbe0-nlc-decoration") {
   state.model.semilocal_exchange_scale=0.75;state.model.nonlocal_correlation.emplace();
 }
 else if(mode=="positive-k")f.spec.exchange.coefficient=0.25;
 else if(mode=="nan-k")f.spec.exchange.coefficient=std::nan("");
 else if(mode=="float32")f.precision=static_cast<scf::FockPrecision>(1);
 else if(mode=="wrong-device")state.model.device=-1;
 else if(mode=="derivative")f.spec.derivative_order=1;
 else if(mode=="bad-grid")state.model.grid.partition_iterations=0;
 else if(mode=="bad-spins")state.determinant.occupied.clear();
 else if(mode=="wrong-domain")state.model.scf_domain_version=2;
 if(mode.rfind("rsh",0)==0) {
   state.model.semilocal_exchange_scale=1;
   Fock correction=f;
   correction.spec.coulomb.present=false;
   correction.spec.exchange.op=scf::FockOperator::LongRange;
   correction.spec.exchange.omega=0.33;
   if(mode=="rsh-no-primary")f.spec.exchange.present=false;
   else if(mode=="rsh-wrong-spin")correction.spec.spin=spins==1?scf::FockSpin::Unrestricted:scf::FockSpin::Restricted;
   else if(mode=="rsh-cpu-correction")correction.backend=scf::FockBackend::Cpu;
   else if(mode=="rsh-derivative")correction.spec.derivative_order=1;
   else if(mode=="rsh-coulomb")correction.spec.coulomb.present=true;
   else if(mode=="rsh-missing-k")correction.spec.exchange.present=false;
   else if(mode=="rsh-full-range")correction.spec.exchange.op=scf::FockOperator::FullRange;
   else if(mode=="rsh-zero-omega")correction.spec.exchange.omega=0;
   else if(mode=="rsh-nan-omega")correction.spec.exchange.omega=std::nan("");
   else if(mode=="rsh-screening")correction.screening_tolerance=1e-8;
   else if(mode=="rsh-df")correction.spec.exchange.approximation=scf::FockApproximation::DensityFitted;
   else if(mode=="rsh-scaled")state.model.semilocal_exchange_scale=0.75;
   else if(mode=="rsh-nonlocal")state.model.nonlocal_correlation.emplace();
   state.model.range_correction=correction;
 }
 if(mode.rfind("user-",0)==0) {
   const bool cuda_user = mode.rfind("user-cuda-",0)==0;
   f.backend = cuda_user ? scf::FockBackend::Cuda : scf::FockBackend::Cpu;
   f.spec.exchange.present=false;
   state.model.device = cuda_user ? 0 : -1;
   state.model.user_expression_identity.assign(64,'a');
   if(mode!="user-builtin") {
     state.model.functional=user_expression::kFunctionalCode;
     state.model.scf_domain_version=user_expression::kDomainVersion;
   }
   if(mode=="user-missing")state.model.user_expression_identity.clear();
   else if(mode=="user-nonhex")state.model.user_expression_identity.back()='g';
   else if(mode=="user-exchange"||mode=="user-cuda-exchange")f.spec.exchange.present=true;
   else if(mode=="user-fitted"||mode=="user-cuda-fitted")
     f.spec.coulomb.approximation=scf::FockApproximation::DensityFitted;
 }
 if(valid_model(state)!=expected) {std::cerr<<mode<<" functional="<<functional<<" spins="<<spins;return 1;}
}
"""


@pytest.fixture(scope="module")
def model_probe(
    tmp_path_factory: pytest.TempPathFactory, native_cxx: NativeCxx
) -> Path:
    source = (ROOT / "src/dft/ks_final_state.cpp").read_text()
    start = source.index("bool valid_model(")
    end = source.index("bool finite_components(", start)
    directory = tmp_path_factory.mktemp("ks-exchange-model")
    _configure_stationary_domains(directory)
    _generate_host_split_hybrid_programs(directory)
    _generate_stationary_nlc_parameters(directory)
    unit, executable = directory / "probe.cpp", directory / "probe"
    unit.write_text(PREFIX + source[start:end] + DRIVER)
    native_cxx.build_executable(
        [unit],
        executable,
        compile_args=(
            "-std=c++20",
            "-O2",
            "-fsanitize=undefined",
            f"-I{directory}",
            f"-I{ROOT / 'src'}",
            f"-I{ROOT / 'include'}",
        ),
        link_args=("-fsanitize=undefined",),
        compile_timeout=30,
    )
    return executable


@pytest.mark.parametrize("spins", (1, 2))
@pytest.mark.parametrize(
    "mode,functional,accepted",
    [
        *(
            (mode, family, True)
            for mode in ("exact", "no-exchange")
            for family in (0, 1, 2)
        ),
        ("df-jk", 1, True),
        ("unscaled-pbe-k", 1, False),
        ("unscaled-pbe-df", 1, False),
        ("df-jk", 0, False),
        ("df-jk", 2, False),
        *(
            (mode, 1, False)
            for mode in (
                "df-j",
                "df-k",
                "range-k",
                "range-decoration",
                "nlc-decoration",
                "scale-x",
                "scale-c",
                "positive-k",
                "nan-k",
                "float32",
                "wrong-device",
                "derivative",
                "bad-grid",
                "bad-spins",
                "wrong-domain",
            )
        ),
        *(("exact", family, False) for family in (3, 4, 99)),
        ("pbe0", 1, True),
        ("pbe0-df", 1, True),
        ("pbe0-df", 0, False),
        ("pbe0-df", 2, False),
        *(
            (mode, 1, False)
            for mode in (
                "pbe0-df-wrong-k",
                "pbe0-df-mixed-j",
                "pbe0-df-mixed-k",
                "pbe0-df-range",
                "pbe0-df-nlc",
                "pbe0-df-scale-x",
                "pbe0-df-scale-c",
            )
        ),
        ("pbe0-wrong-k", 1, False),
        ("pbe0-range-decoration", 1, False),
        ("pbe0-nlc-decoration", 1, False),
        ("cpu", 1, True),
        ("cpu-scaled", 1, True),
        ("cpu", 0, False),
        ("cpu", 2, False),
    ],
)
def test_final_identity_matches_bounded_primary_exchange_scope(
    model_probe: Path, mode: str, functional: int, spins: int, accepted: bool
) -> None:
    result = subprocess.run(
        [str(model_probe), mode, str(functional), str(spins), str(int(accepted))],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("spins", (1, 2))
@pytest.mark.parametrize(
    "mode,accepted",
    [
        ("rsh", True),
        ("rsh-no-primary", True),
        *(
            (mode, False)
            for mode in (
                "rsh-wrong-spin",
                "rsh-cpu-correction",
                "rsh-derivative",
                "rsh-coulomb",
                "rsh-missing-k",
                "rsh-full-range",
                "rsh-zero-omega",
                "rsh-nan-omega",
                "rsh-screening",
                "rsh-df",
                "rsh-scaled",
                "rsh-nonlocal",
            )
        ),
    ],
)
def test_final_identity_binds_complete_rsh_correction(
    model_probe: Path, mode: str, spins: int, accepted: bool
) -> None:
    result = subprocess.run(
        [str(model_probe), mode, "1", str(spins), str(int(accepted))],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("spins", (1, 2))
@pytest.mark.parametrize(
    "mode,accepted",
    [
        ("user-exact", True),
        ("user-missing", False),
        ("user-nonhex", False),
        ("user-exchange", False),
        ("user-fitted", True),
        ("user-cuda-exact", True),
        ("user-cuda-fitted", True),
        ("user-cuda-exchange", False),
        ("user-builtin", False),
    ],
)
def test_final_identity_keeps_user_expression_separate_from_builtin_models(
    model_probe: Path, mode: str, spins: int, accepted: bool
) -> None:
    """Exercise the compiled gate for both the custom and built-in records."""
    result = subprocess.run(
        [str(model_probe), mode, "0", str(spins), str(int(accepted))],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stdout + result.stderr
