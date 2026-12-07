#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dft/ao_grid.hpp"
#include "dft/ao_selection_work.hpp"
#include "dft/cuda_xc_point_program.hpp"
#include "dft/cuda_xc_tile.hpp"
#include "dft/grid.hpp"
#include "dft/xc_capabilities.hpp"
#include "runtime/bounded_workspace.hpp"
#include "runtime/lowering_binding.hpp"
#include "tensor/cuda_panel_product.hpp"
#include "tensor/cuda_symmetric_product.hpp"

namespace generativeqc::dft {

/** Three published XC/electron totals plus three private reduction low words. */
inline constexpr std::size_t kCudaXcTotalStorageElements = 6;

/** Exact explicit storage request for ordinary-stream semilocal XC. The
 * method's ResourcePlan supplies one arena of device_bytes. Optional lowering
 * resources have a separate reservation within that same resource plan.
 * Host quadrature is prepared separately and uploaded once. Tiles retain
 * only the AO jets and density-product panels required by the functional. */
enum class CudaXcAoPrecision : std::uint8_t {
  Fp64 = 0,
  Fp32ComputeFp64Storage = 1,
};

/** Prepared density product entry. Shapes and mapped AO lifetimes are owned
 * by CudaXcPlan; this launcher has no policy, search, allocation or CUDA state. */
using CudaXcDensityLauncher = void (*)(cudaStream_t, const double*, const double*, std::int64_t,
                                       std::int64_t, std::int64_t, std::int64_t, double*, int*,
                                       const std::size_t*, std::int64_t);

struct CudaXcDensityBinding {
  CudaXcDensityLauncher launch{};
  generativeqc::runtime::NativeLoweringCandidate candidate;
  generativeqc::runtime::NativeLoweringPrecision precision;
  bool retained_incumbent{};
};

/** Compiler-owned bounded panel residency plan. No device descriptors, point
 * gathers, or per-evaluation allocations are needed. A one-tile plan is the
 * allocation-free incumbent; optional bytes include all retained AO panels. */
struct CudaXcPointBatchPlan {
  std::size_t tiles{1}, ao_elements{}, feature_elements{}, total_elements{}, device_bytes{};
  /** Optional mapped contraction scratch; no full-basis AO tensor is restored. */
  std::size_t work_elements{}, potential_elements{}, descriptor_bytes{};
  bool compact{};
  /** Actual eligible groups/tiles; heterogeneous groups retain the incumbent. */
  std::size_t compact_groups{}, compact_tiles{}, compact_nonempty_tiles{};
  /** Ragged contraction groups admitted by launch dimensions and arena bytes. */
  bool ragged{};
  /** Prepared nonempty domains above the incumbent 128-AO admission. */
  std::size_t compact_large_tiles{};
};

/** Compiler-emitted facts for one resolved point program. Runtime schedulers
 * consume these facts instead of inferring arithmetic support from functional
 * ordinals or method names. */
struct CudaXcPointCapabilities {
  bool local_ao_selection{}, mixed_density_contraction{};
};

struct CudaXcLayout {
  std::size_t natom{}, nprimitive{}, nao{}, npoint{}, tile_points{}, spins{}, jets{};
  std::size_t work_jets{}, feature_terms{}, packed_elements{}, device_bytes{};
  /** Stable point-program transport code; capabilities are resolved separately. */
  std::uint32_t functional{};
  /** Independent semilocal X/C weights resolved by MethodIR. Exact exchange is
   * owned by the prepared Fock provider and is never folded into these scales. */
  double exchange_scale{1.0}, correlation_scale{1.0};
  bool response{};
  CudaXcAoPrecision ao_precision{CudaXcAoPrecision::Fp64};
  /** Admitted compact products: FP32 shared panels and inner sums;
   * global storage and potential scatter across point tiles stay FP64.
   * Unsupported compact groups retain the typed single-tile schedule. */
  bool fp32_contractions{};
  /** Point-total precision is independent of matrix products. Only the
   * existing mixed-point warmup lowers these sums; ordinary point programs
   * retain their compensated FP64 reduction with mixed matrix products. */
  bool fp32_point_totals{};
  /** Full-grid points/weights are borrowed from an immutable MolecularGrid
   * device owner instead of occupying this arena. */
  bool borrowed_grid{};
  /** Borrowed from the enclosing immutable owner; absent for AOT plans. */
  const CudaXcPointProgram* user_program{};
  /** Explicit local maps are optional; their device indices and retained host
   * offsets are charged separately. Full-capacity AO scratch remains bounded
   * by nao, never by the mean selected column count. */
  bool local_ao{};
  std::size_t ao_map_entries{}, host_ao_map_bytes{};
  // Prepared contraction metadata is separate from the exact numeric arena.
  static constexpr std::size_t lowering_host_bytes =
      tensor::PreparedSymmetricProduct::host_reservation;
  /** Discovery capability is not inferred from the consumer's evaluated jets. */
  int map_derivative_order{-1};
  /** Immutable admission facts resolved from the point program, never its display name. */
  CudaXcFastPathCapabilities fast_paths{};
};

/** Same-stream canonical frame that produced this exact density generation.
 * Explicit experimental callers must own the accepted structured density
 * proposal and its same-stream frame. Production KS supplies one only for
 * admitted provisional initializer frames; imported, held, mixed and response
 * densities remain dense.
 * Coefficients are column-major nao-by-nao frames, one per spin. This is an
 * ownership/generation witness, not equality between the stored rounded Gram
 * and a reassociated orbital contraction. The generated consumer must certify
 * each point or fall back to this same live stored density. Exact mode requires
 * bitwise-identical original-D features. Provisional mode instead lends bounded
 * initializer features to an SCF owner which must independently certify the
 * strict stored-D target; it is not a point-functional sensitivity contract. */
struct CudaXcOccupiedDensity {
  const double* density{};
  const double* coefficients{};
  std::size_t nao{}, spins{}, occupations[2]{};
  std::uint64_t generation{};
  /** Bounded SCF initializer only, never an energy/residual/force certificate.
   * StrictAudit rejects this mode. The owner must retire provisional operators
   * and rebuild the original stored-D target before publishing convergence. */
  bool provisional{};

#if defined(__CUDACC__)
  __host__ __device__
#endif
      std::size_t rank() const noexcept {
    return occupations[0] > occupations[1] ? occupations[0] : occupations[1];
  }
  /** Cheap work/scratch admission, not a numerical or convergence certificate. */
#if defined(__CUDACC__)
  __host__ __device__
#endif
      bool projection_fits(std::size_t active, std::size_t jets,
                           std::size_t work_jets) const noexcept {
    // GGA projects C^T*phi, then reconstructs C*(C^T*phi) during the feature
    // reduction. Both contractions must beat one D*phi; only the rank-sized
    // value panel occupies dead work storage. LDA needs no reconstruction.
    if (!rank() || !active ||
        !((jets == 1 && work_jets == 1) || (jets == 4 && (work_jets == 1 || work_jets == 4))))
      return false;
    if (provisional) return rank() <= (active - 1) / (jets == 4 && work_jets == 1 ? 2 : 1);
    // The exact certificate still has the five-feature, two-panel contract.
    return jets == 4 && work_jets == 4 && rank() <= active / 2;
  }
  bool matches(const double* current_density, std::size_t current_nao, std::size_t current_spins,
               std::uint64_t current_generation) const noexcept {
    return density && density == current_density && coefficients && nao == current_nao &&
           spins == current_spins && (spins == 1 || spins == 2) && generation &&
           generation == current_generation && rank() && rank() <= nao &&
           (spins == 2 || occupations[1] == 0);
  }
};

/** Layout-owned execution facts consumed by higher-level schedulers. These
 * facts deliberately exclude method names and unrelated Fock-provider policy:
 * local-AO legality belongs to the physical XC layout, while density precision
 * is a separate arithmetic capability. These execution facts do not replace
 * the fast-path qualification census. */
struct CudaXcExecutionCapabilities {
  bool local_ao_selection{}, mixed_density_contraction{};
};

CudaXcExecutionCapabilities cuda_xc_execution_capabilities(const CudaXcLayout& layout);

/** Explicit CSR maps for the immutable point-tile sequence. Every local map
 * is sorted, unique, and in range; empty tiles are legal. These indices define
 * the caller's selected scientific domain, not an error-certified cutoff. */
struct CudaXcAoTiles {
  std::vector<std::size_t> offsets, indices;
  /** Complete through-order support supplied by this map's producer; unknown
   * maps cannot certify an indexed consumer merely by matching dimensions. */
  int derivative_order{-1};
};

/** Discovery schedule only: both routes sample the same generated AO jets.
 * DeviceChunks compacts sorted IDs on the plan stream and downloads offsets
 * at bounded chunk boundaries. HostTiles is the retained qualification control.
 */
enum class CudaXcAoDiscovery { HostTiles, DeviceChunks };

/** Worst-case admission for sampled-jet discovery. The device bound includes
 * the dense arena and one global-capacity map per tile; host peak includes
 * offsets/launchers and only the current tile's indices/flags. No mean AO count enters
 * admission. Discovery borrows the already charged AO/work scratch. */
struct CudaXcAoSelectionResources {
  std::size_t device_bytes{}, host_peak_bytes{}, max_entries{}, tiles{};
};
CudaXcAoSelectionResources cuda_xc_ao_selection_resources(const CudaXcLayout& dense);

/** Validate maps and charge their storage on top of the ordinary dense layout.
 * Only physical FP64 execution is admitted; response retains its dense route.
 * No discovery, screening threshold, CUDA allocation or GPU work occurs here. */
CudaXcLayout cuda_xc_local_ao_layout(CudaXcLayout dense, const CudaXcAoTiles& maps);

/** Charge a map produced and validated incrementally on the plan stream.
 * The producer must establish sorted, unique, in-range indices and tile
 * offsets; this helper validates only shape, derivative capability and capacity.
 */
CudaXcLayout cuda_xc_local_ao_layout_shape(CudaXcLayout dense, std::size_t entries,
                                           int derivative_order);

CudaXcFastPathCapabilities cuda_xc_fast_path_capabilities(std::uint32_t functional) noexcept;

CudaXcLayout cuda_xc_layout(const AoBasis& basis, const MolecularGrid& grid,
                            std::uint32_t functional, bool unrestricted,
                            std::size_t tile_points = 256,
                            CudaXcAoPrecision ao_precision = CudaXcAoPrecision::Fp64,
                            double exchange_scale = 1.0, double correlation_scale = 1.0,
                            bool borrow_resident_grid = false,
                            const CudaXcPointProgram* user_program = nullptr);

/** Metadata-only counterpart of the same layout: does not construct a grid,
 * normalize basis data, initialize CUDA or allocate any numerical buffer. */
CudaXcLayout cuda_xc_layout_shape(std::size_t atoms, std::size_t primitives, std::size_t nao,
                                  std::size_t points, std::uint32_t functional, bool unrestricted,
                                  std::size_t tile_points = 256, bool response = false,
                                  CudaXcAoPrecision ao_precision = CudaXcAoPrecision::Fp64,
                                  double exchange_scale = 1.0, double correlation_scale = 1.0,
                                  bool borrow_resident_grid = false,
                                  const CudaXcPointProgram* user_program = nullptr);

struct CudaXcTransfers {
  std::uint64_t setup_h2d_bytes{}, output_d2h_bytes{}, synchronizations{}, evaluations{};
  /** Semantic symmetric products in physically submitted semilocal bodies.
   * Counts exclude graph recording and count two products per upper-triangle
   * element/reduction term, regardless of the selected implementation. */
  std::uint64_t potential_calls{}, potential_summands{};
};

/** Borrowed current result on the plan's stream. potential is row-major
 * [spin,AO,AO]; restricted input/output uses total D and one potential.
 * totals is [E_xc,N_alpha,N_beta]. error==0 means numerically valid only after
 * the stream reaches this result. A later enqueue invalidates every view. */
struct CudaXcView {
  std::uint64_t generation{};
  std::size_t nao{}, spins{};
  const double *potential{}, *totals{};
  const int* error{};
  cudaStream_t stream{};
};

struct CudaXcScalars {
  double energy{};
  std::array<double, 2> electrons{};
  int error{};
};

struct CudaXcGridView {
  const double *points{}, *weights{};
  std::size_t point_count{};
  cudaStream_t stream{};
};

/** Immutable geometry/basis/grid/functional owner with borrowed device arena
 * and stream. Both must outlive this object; destruction drains the stream.
 * Input density remains caller-owned and must survive the enqueued work.
 * Concurrent access is not supported; independent plans isolate failures.
 * Every enqueue fully rebuilds features/E/V from a strictly newer density
 * generation. Only explicit scalar/output access performs D2H or a fence. */
class CudaXcPlan {
 public:
  CudaXcPlan(const AoBasis& basis, const MolecularGrid& grid, std::uint32_t functional,
             bool unrestricted, std::size_t tile_points, void* arena, std::size_t arena_bytes,
             cudaStream_t stream, CudaXcAoPrecision ao_precision = CudaXcAoPrecision::Fp64,
             double exchange_scale = 1.0, double correlation_scale = 1.0,
             bool borrow_resident_grid = false);
  /** Private explicit-source constructor for a validated native snapshot.
   * The caller proves packed basis/quadrature identity; setup copies them into
   * the same bounded arena used by SCF. No grid is regenerated for response. */
  CudaXcPlan(CudaXcLayout layout, const std::vector<double>& packed_basis,
             const std::vector<double>& points, const std::vector<double>& weights, void* arena,
             std::size_t arena_bytes, cudaStream_t stream, CudaMolecularGridView borrowed_grid = {},
             const CudaXcAoTiles* ao_maps = nullptr);
  ~CudaXcPlan();
  CudaXcPlan(const CudaXcPlan&) = delete;
  CudaXcPlan& operator=(const CudaXcPlan&) = delete;

  const CudaXcLayout& layout() const noexcept { return layout_; }
  /** Immutable automatic AOT identity, or null for the legacy curated provider.
   * This is diagnostic/execution provenance, not public capability admission. */
  const CudaXcPointProgram* point_program() const noexcept {
    return point_binding_.automatic_program;
  }
  const CudaXcTransfers& transfers() const noexcept { return transfers_; }
  /** Prepare bounded PBE correlation, optional AO and tiled-product lowering.
   * Application admission or experimental ablations select the components;
   * strict refinement/audit always restores FP64 for all of them. */
  void prepare_mixed_pbe_points(bool mixed_ao = false, bool mixed_contractions = false);
  /** Select shared FP32 density/potential products independently of point XC.
   * Storage and inter-tile accumulation remain FP64. Shape admission covers
   * nonempty indexed/tail tiles within CUDA launch bounds; strict audit
   * restores all FP64 products. Unsupported shapes retain the strict binding.
   * Call only during preparation, before evaluation or stream capture. */
  void prepare_mixed_matrix_contractions();
  /** Prepare after maps and before evaluation/capture. Rejection/OOM preserves
   * the incumbent. Compact contraction batching is an explicit qualification
   * candidate; response, mixed arithmetic and optional providers do not use it. */
  void prepare_point_batches(std::size_t requested_tiles, std::size_t device_budget,
                             bool compact = false, bool ragged = false);
  const CudaXcPointBatchPlan& point_batch_plan() const noexcept { return point_batch_plan_; }
  bool has_point_batch_launcher() const noexcept { return point_binding_.launch_batch != nullptr; }
  /** Store selected FP64 AO panels on this immutable basis and quadrature.
   * The supplied optional capacity covers the complete table. */
  void prepare_resident_ao(std::size_t device_budget);
  /** Release optional resident AO panels after draining the stream. */
  std::size_t retire_resident_ao();
  std::size_t resident_ao_bytes() const noexcept { return resident_ao_bytes_; }
  /** Setup-only provider preparation within an explicit additional allowance.
   * Zero retains the generated incumbent. The allowance is separate from the
   * numeric arena and covers opaque provider storage plus any compact-output
   * cache, reported separately by the binding. Discover maps before preparing
   * optional resources; a dense preparation does not qualify indexed scatter.
   * The compiler adapter owns hardware/workload qualification; the method only
   * supplies its admitted budget and expected reuse. Unknown costs preserve the
   * existing qualified profile, without probing kernels or cold autotuning. */
  void prepare_potential(std::size_t provider_budget = 0, std::uint64_t expected_replays = 1,
                         bool compact_indexed_potential = false);
  const tensor::SymmetricProductDiagnostic& potential_lowering() const noexcept {
    return potential_binding_->diagnostic();
  }
  /** Setup-only binding of scientifically admitted arithmetic. Full/tail
   * entries and strict audit entries are immutable after the first evaluation.
   * Mixed admission requires executable physical-layout support and a Qualified
   * entry in the resolved point-program census; local maps remain strict FP64.
   * A nonzero provider_budget also requires the caller to reserve the separate
   * PreparedPanelProduct::host_reservation; diagnostics report actual charges.
   * Before evaluation, generated/disabled bindings may be replaced. With an
   * enabled provider, another nonzero-budget preparation is rejected before
   * binding/provider setup; use zero budget to release it transactionally first.
   * A failed preparation preserves the previous tables and provider. Indexed
   * GEMM qualification belongs to the compiler; automatic capacity is separate
   * from the ordinary resource quote. Compiler
   * admission checks hardware, workload and precision; budgets do not force GEMM. */
  void prepare_density(generativeqc::runtime::PrecisionDirective admitted,
                       std::uint64_t expected_replays = 1, std::size_t provider_budget = 0,
                       std::size_t automatic_provider_budget = 0);
  const CudaXcDensityBinding& density_binding(generativeqc::runtime::PrecisionPhase phase) const;
  /** Release optional density storage after its caller drains the stream and
   * invalidates every captured execution region that borrowed the provider.
   * Generated strict/admitted bindings and published XC output stay valid.
   * A failed checked release disables provider execution but retains its owner
   * and original charges; a later handoff must finish this retirement. */
  void retire_density_provider();
  bool density_provider_retirement_pending() const noexcept;
  /** Optional owner charges are separate from the ordinary arena. A positive
   * device allowance alone does not qualify a new endpoint/provider profile. */
  const tensor::PanelProductDiagnostic* density_provider_diagnostic() const noexcept {
    return density_provider_ ? &density_provider_->diagnostic() : nullptr;
  }

  /** Explicit setup-only policy; no density work or external oracle is used.
   * Returns false without discovery if either numeric budget is insufficient.
   * A successful selection is immutable for the lifetime of this geometry
   * owner. A positive sampled-jet cutoff requires endpoint qualification. */
  bool select_local_ao(double cutoff, std::size_t max_host_bytes,
                       CudaXcAoDiscovery schedule = CudaXcAoDiscovery::HostTiles);
  const CudaXcAoSelectionWork& ao_selection_work() const noexcept { return ao_selection_work_; }
  /** Setup-only exact point permutation, before maps/providers/capture. Only
   * a matching borrowed MolecularGrid can supply the canonical source. The
   * caller reserves separate temporary host and retained device allowances;
   * insufficient capacity/device OOM retains the original order. This opt-in
   * path is qualified for semilocal SCF; nonlocal consumers stay canonical. */
  bool prepare_spatial_grid(const MolecularGrid& grid, std::size_t host_budget,
                            std::size_t device_budget);
  /** Explicit alternative to center grouping: recursive spatial cuts align to
   * this owner's execution tile. Shares the same resource/lifetime contract;
   * the original overload and its default schedule remain unchanged. */
  bool prepare_spatial_grid(const MolecularGrid& grid, std::size_t host_budget,
                            std::size_t device_budget, bool recursive_bisection);
  std::size_t spatial_grid_device_bytes() const noexcept { return spatial_grid_bytes_; }
  /** Canonical atom/radial/angular order for moving-grid force consumers.
   * Spatial SCF execution keeps a separate exact permutation of these values;
   * atomic measures and owner indexing always refer to this canonical view. */
  CudaXcGridView canonical_grid_view() const;
  /** Borrow immutable device quadrature owned by this plan. */
  CudaXcGridView grid_view() const;
  /** Borrow the immutable validated AoBasis records on the plan's current
   * device. Extents are in layout(); lifetime is that of this XC owner. A
   * stationary consumer must additionally authenticate its live KS token. */
  const double* packed_basis() const;
  void enqueue(const double* density, std::size_t elements, std::uint64_t generation,
               generativeqc::runtime::PrecisionPhase phase =
                   generativeqc::runtime::PrecisionPhase::StrictAudit,
               CudaXcOccupiedDensity occupied = {});
  /** Enqueue only the stable device body for a shared replay region. The caller
   * must publish exactly one logical generation per physically submitted body
   * after the runtime chooses warmup/capture/replay/fallback. */
  CudaXcView enqueue_replay_body(const double* density, std::size_t elements,
                                 generativeqc::runtime::PrecisionPhase phase =
                                     generativeqc::runtime::PrecisionPhase::StrictAudit);
  /** Replay-runtime counterpart that also exports total rho/grad-rho for a
   * resident nonlocal consumer. Logical generation publication remains owned
   * by publish_submitted_generation() after the runtime selects physical work. */
  CudaXcView enqueue_replay_density_features(
      const double* density, std::size_t elements, double* total_density, double* total_gradient,
      generativeqc::runtime::PrecisionPhase phase =
          generativeqc::runtime::PrecisionPhase::StrictAudit);
  /** Execute the ordinary physical XC evaluation while also publishing total
   * rho and grad-rho to caller-owned full-grid device buffers. This adds no
   * plan-owned storage and is admitted only for GGA/meta-GGA ingredient sets.
   * The caller propagates its physical precision phase; independent consumers
   * retain the strict default rather than implicitly opting into FP32 work. */
  void enqueue_density_features(const double* density, std::size_t elements,
                                std::uint64_t generation, double* total_density,
                                double* total_gradient,
                                generativeqc::runtime::PrecisionPhase phase =
                                    generativeqc::runtime::PrecisionPhase::StrictAudit);
  /** Accumulate a total-density nonlocal contribution into the already
   * submitted physical XC potential/totals for the same generation. All
   * inputs are caller-owned full-grid device arrays/scalars. An optional
   * disjoint, zeroed potential receives only the nonlocal matrix; the caller
   * must merge it before consuming the physical Fock. Energy and numerical
   * status still accumulate in this plan's own outputs. */
  void enqueue_nonlocal_potential(std::uint64_t generation, const double* effective_weights,
                                  const double* total_gradient, const double* vrho,
                                  const double* vsigma, const double* nonlocal_energy,
                                  double* separate_potential = nullptr);
  /** Replay-runtime counterpart for the same nonlocal AO assembly. It mutates
   * the current semilocal potential/totals but performs no generation
   * publication; the surrounding SolverRegion publishes the physical body once. */
  void enqueue_replay_nonlocal_potential(const double* effective_weights,
                                         const double* total_gradient, const double* vrho,
                                         const double* vsigma, const double* nonlocal_energy);
  /** Differentiate the fixed native density on GPU, including AO/feature and
   * matrix assembly. Signed directions use the same input layout as density. */
  void enqueue_response(const double* density, const double* direction, std::size_t elements,
                        std::uint64_t generation);
  /** Publish host generation/accounting after a replay-runtime body has been
   * physically submitted. This performs no numerical launch or transfer. */
  void publish_submitted_generation(std::uint64_t generation);
  CudaXcView view(std::uint64_t generation) const;
  CudaXcScalars read_scalars(std::uint64_t generation);
  /** Explicit user/reference matrix export, never called by enqueue. */
  std::vector<double> download_potential(std::uint64_t generation);

 private:
  void check_device() const;
  void publish_potential_work();
  void enqueue_impl(const double* density, const double* direction, std::size_t elements,
                    std::uint64_t generation, generativeqc::runtime::PrecisionPhase phase,
                    double* total_density = nullptr, double* total_gradient = nullptr,
                    bool publish_generation = true, CudaXcOccupiedDensity occupied = {});
  void enqueue_nonlocal_potential_impl(std::uint64_t generation, bool publish_generation,
                                       const double* effective_weights,
                                       const double* total_gradient, const double* vrho,
                                       const double* vsigma, const double* nonlocal_energy,
                                       double* separate_potential = nullptr);
  CudaXcLayout layout_;
  CudaXcPointBinding point_binding_{};
  bool mixed_pbe_points_{};
  bool mixed_pbe_ao_{};
  bool mixed_matrix_contractions_{};
  CudaXcPointBatchLauncher point_batch_launcher_{};
  CudaXcPointBatchPlan point_batch_plan_;
  double* point_batch_arena_{};
  double* resident_ao_{};
  std::size_t resident_ao_bytes_{};
  std::unique_ptr<tensor::PreparedSymmetricProduct> potential_binding_;
  // Fixed full/tail slots avoid storage proportional to dense grid size.
  std::array<CudaXcDensityBinding, 2> strict_density_, admitted_density_;
  std::unique_ptr<tensor::PreparedPanelProduct> density_provider_;
  std::unique_ptr<CudaXcDensityBinding> provider_density_binding_;
  const tensor::PreparedPanelProduct* density_execution_provider(
      generativeqc::runtime::PrecisionPhase phase) const;
  // Local maps require one immutable launcher per tile, charged with host maps.
  std::vector<CudaXcDensityLauncher> local_density_launchers_;

  CudaXcTransfers transfers_;
  CudaXcAoSelectionWork ao_selection_work_;
  bool evaluation_started_{};
  int device_{};
  void* arena_{};
  std::size_t arena_bytes_{};
  cudaStream_t stream_{};
  std::shared_ptr<const void> grid_lifetime_;
  const double *canonical_points_{}, *canonical_weights_{};
  double* spatial_grid_{};
  std::size_t spatial_grid_bytes_{};
  generativeqc::runtime::AsyncGeneration generations_;
  double *basis_{}, *points_{}, *weights_{}, *ao_{}, *work_{}, *features_{}, *coefficients_{},
      *point_totals_{}, *potential_{}, *totals_{}, *delta_features_{};
  int* error_{};
  std::size_t* ao_ids_{};
  // Immutable host offsets determine launch shapes and survive graph capture.
  // Only offsets are retained here; device indices live in the caller's arena.
  std::vector<std::size_t> ao_offsets_;
};

namespace cuda_xc_detail {
/** Compiler-owned small-contraction legality for one original point batch. */
bool compact_point_batch_admitted(const CudaXcLayout& layout,
                                  const std::vector<std::size_t>& ao_offsets,
                                  std::size_t first_tile, std::size_t end_tile, bool ragged);
std::unique_ptr<tensor::PreparedSymmetricProduct> prepare_potential(
    const CudaXcLayout& layout, cudaStream_t stream, std::size_t provider_budget,
    std::uint64_t expected_replays = 1, bool compact_indexed_potential = false);
/** Compiler-emitted bounded selection; no CUDA calls and no runtime probing. */
CudaXcDensityBinding prepare_density_binding(std::int64_t n, std::int64_t count, std::int64_t spins,
                                             std::int64_t work_jets,
                                             generativeqc::runtime::PrecisionDirective admitted,
                                             std::uint64_t expected_replays);
std::unique_ptr<tensor::PreparedPanelProduct> prepare_density_provider(
    const CudaXcLayout& layout, cudaStream_t stream, std::size_t provider_budget,
    std::size_t automatic_budget, std::uint64_t expected_replays);

/** Populate one host flag per global AO from all actual jets in a point tile.
 * The caller lends full-capacity panels and owns stream/error lifetimes. */
void select_ao(const CudaXcLayout& layout, cudaStream_t stream, const double* basis,
               const double* points, std::size_t count, double cutoff, double* ao, double* work,
               int* error, unsigned* host_flags);
void populate_selected_ao(const CudaXcLayout& layout, cudaStream_t stream, const double* basis,
                          const double* points, const std::vector<std::size_t>& offsets,
                          const std::size_t* ids, double* output, int* error);
/** Discover a bounded chunk using the existing AO predicate. Scratch consists
 * of the dense AO/work panels and at most 3*tile_points offsets in point_totals.
 * The only host publication is tile_count absolute CSR offsets after one fence;
 * errors drain the stream before releasing borrowed host output storage.
 */
void select_ao_chunk(const CudaXcLayout& layout, cudaStream_t stream, const double* basis,
                     const double* points, std::size_t first_tile, std::size_t tile_count,
                     double cutoff, double* ao, double* work, double* point_totals, int* error,
                     std::size_t* indices, std::size_t capacity, std::size_t initial_offset,
                     std::size_t* host_offsets);
/** Emitted finite admission selector; performs no CUDA calls or allocation. */
CudaXcPointBinding resolve_point_binding(std::uint32_t functional, bool response);
CudaXcPointLauncher mixed_pbe_point_launcher();
CudaXcPointBatchLauncher mixed_pbe_point_batch_launcher();
/** Pure launch-shape admission for shared FP32 products, independent of XC. */
bool mixed_matrix_contractions_supported(const CudaXcLayout& layout);
/** Pure compiler-emitted resource qualification, with no device-model policy. */
CudaXcPointBatchPlan prepare_point_batch_plan(const CudaXcLayout& layout,
                                              const std::vector<std::size_t>& ao_offsets,
                                              std::size_t requested_tiles,
                                              std::size_t device_budget, bool compact, bool ragged);
/** Emitted capability selector for the same finite point-program registry. */
CudaXcPointCapabilities resolve_point_capabilities(std::uint32_t functional, bool response);
/** Allocation-free launch adapter compiled with the existing generated AO
 * policy. Scientific AO/ingredient arithmetic has one shared generator. */
void enqueue(const CudaXcLayout& layout, CudaXcPointLauncher point_launcher, cudaStream_t stream,
             const double* basis, const double* points, const double* weights,
             const double* density, double* ao, double* work, double* features,
             double* coefficients, double* point_totals, double* potential, double* totals,
             int* error, const std::array<CudaXcDensityBinding, 2>& density_bindings,
             const std::vector<CudaXcDensityLauncher>& local_density_launchers,
             const double* direction = nullptr, double* delta_features = nullptr,
             double* total_density = nullptr, double* total_gradient = nullptr,
             const std::vector<std::size_t>& ao_offsets = {}, const std::size_t* ao_ids = nullptr,
             const tensor::PreparedPanelProduct* density_provider = nullptr,
             const tensor::PreparedSymmetricProduct* potential_binding = nullptr,
             const CudaXcPointBatchPlan& point_batch_plan = {},
             CudaXcPointBatchLauncher point_batch_launcher = nullptr,
             double* point_batch_arena = nullptr, CudaXcOccupiedDensity occupied = {},
             const double* resident_ao = nullptr);
void enqueue_nonlocal_potential(const CudaXcLayout& layout, cudaStream_t stream,
                                const double* basis, const double* points,
                                const double* effective_weights, const double* total_gradient,
                                const double* vrho, const double* vsigma,
                                const double* nonlocal_energy, double* ao, double* coefficients,
                                double* potential, double* totals, int* error, double* work,
                                const std::vector<std::size_t>& ao_offsets = {},
                                const std::size_t* ao_ids = nullptr);
}  // namespace cuda_xc_detail
}  // namespace generativeqc::dft
