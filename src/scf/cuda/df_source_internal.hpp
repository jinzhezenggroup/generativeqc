#pragma once

#include <cuda_runtime_api.h>

#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "molecule/basis_geometry_identity.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/resource_cuda.cuh"
#include "scf/cuda/df_md_raw.hpp"
#include "scf/cuda/df_source_domain.hpp"
#include "scf/cuda/df_source_kernels.hpp"
#include "scf/cuda/metadata_upload.hpp"
#include "scf/cuda/packed_basis.hpp"
#include "scf/cuda_density_fitting.hpp"

namespace generativeqc::scf::cuda_execution {

/** Private DF source ownership shared by setup and replay. These allocations contain
 * metadata/transforms, independently of SCF state. */
/**
 * Device-side metadata and public-basis transforms for budgeted DF replay.
 *
 * This object is intentionally separate from the ordinary HF bucket plan:
 * the latter owns a large arena of Fock/SCF state, while this source owns only
 * the immutable basis description needed to regenerate a requested DF tile.
 */
struct CudaDensityFittingIntegralSourceImpl {
  int device_id{-1};
  // Freeze the generated schedule so a warm plan never mixes mapping policies.
  unsigned value_mapping{};
  unsigned raw_value_mapping{};
  bool automatic_value_mapping{};
  CudaDfMdRaw* raw_hermite{};  // optional immutable prepared E, charged below
  unsigned value_math{};   // Frozen with mapping; only qualified generated math for auxiliary g.
  bool has_auxiliary_g{};  // Immutable basis domain; auxiliary g uses explicit polynomial
  bool has_auxiliary_h{};
  // value/response lowering.
  std::size_t batch_size{};
  std::size_t public_nbf{};
  std::size_t public_naux{};
  std::size_t cartesian_nbf{};
  std::size_t cartesian_naux{};
  std::size_t dummy_index{};
  std::size_t orbital_shells{}, auxiliary_shells{}, basis_primitives{};
  DeviceBatch batch{};
  const DfPublicAoExpansion* orbital_to_cartesian{};
  const DfPublicAoExpansion* auxiliary_to_cartesian{};
  // Host mirror used only to translate a public per-system derivative index;
  // the packed DeviceBatch pointer cannot be dereferenced by host code.
  std::vector<std::int64_t> host_atom_offsets;
  std::vector<molecule::BasisGeometryIdentity> orbital_identities;
  std::vector<molecule::BasisGeometryIdentity> auxiliary_identities;
  std::vector<void*> allocations;
  std::size_t device_bytes{};
  std::size_t host_bytes{};
  std::size_t host_peak_bytes{};
  std::atomic<std::uint64_t> generated_value_bytes{0};
  std::atomic<std::uint64_t> generated_value_tiles{0};

  ~CudaDensityFittingIntegralSourceImpl() {
    std::optional<runtime::CudaDeviceScope> device_scope;
    if (device_id >= 0) device_scope.emplace(device_id, std::nothrow);
    destroy_cuda_df_md_raw(raw_hermite);
    for (void* pointer : allocations) (void)runtime::resource_cuda_free(pointer);
  }
};

/** Build a source transactionally and return its current metric; ownership transfers only on
 * success. */
generativeqc_status create_cuda_density_fitting_integral_source_impl(
    int device_id, const std::vector<core::System>& orbital_systems,
    const std::vector<core::System>& auxiliary_systems,
    CudaDensityFittingIntegralSourceImpl** source, std::vector<double>& metrics, std::size_t& nbf,
    std::size_t& naux, std::string& detail, const CudaDfSourcePolicy& policy);

}  // namespace generativeqc::scf::cuda_execution
