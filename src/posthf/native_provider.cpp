#include "posthf/native_provider.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "core/work_budget.hpp"
#include "df_mo_source_generated.hpp"
#include "integrals/density_fitting_metric.hpp"
#include "integrals/s_integrals.hpp"
#include "posthf/cuda_transform.hpp"
#include "posthf/df_interaction_source.hpp"
#include "posthf/source_reuse_schedule_generated.hpp"
#include "runtime/df_progress_trace.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::posthf {
void NativeBlockProvider::bind_borrowed_blocks(std::span<const BorrowedMOBlock> blocks) {
  const auto occupied = reference().nocc;
  const auto virtuals = nbf_ - occupied;
  if (!occupied || !virtuals || blocks.empty())
    throw std::invalid_argument("borrowed MO blocks require a complete restricted frame");
  for (const auto& block : blocks) {
    std::size_t elements = 1;
    for (bool axis : block.virtual_axes)
      elements = checked_mul(elements, axis ? virtuals : occupied);
    if (block.values.size() != elements ||
        !std::all_of(block.values.begin(), block.values.end(),
                     [](double value) { return std::isfinite(value); }))
      throw std::invalid_argument("borrowed MO block shape or values are invalid");
  }
  constexpr std::array<std::array<unsigned, 4>, 8> permutations{{
      {0, 1, 2, 3},
      {1, 0, 2, 3},
      {0, 1, 3, 2},
      {1, 0, 3, 2},
      {2, 3, 0, 1},
      {3, 2, 0, 1},
      {2, 3, 1, 0},
      {3, 2, 1, 0},
  }};
  std::array<BorrowedRoute, 16> routes{};
  for (unsigned mask = 0; mask < routes.size(); ++mask) {
    bool found = false;
    for (const auto& block : blocks) {
      for (const auto& permutation : permutations) {
        bool match = true;
        for (unsigned axis = 0; axis < 4; ++axis)
          match = match && block.virtual_axes[axis] == bool((mask >> permutation[axis]) & 1);
        if (!match) continue;
        auto& route = routes[mask];
        route.values = block.values;
        route.permutation = permutation;
        for (unsigned axis = 0; axis < 4; ++axis)
          route.shape[axis] = block.virtual_axes[axis] ? virtuals : occupied;
        found = true;
        break;
      }
      if (found) break;
    }
    if (!found) throw std::invalid_argument("borrowed MO blocks do not cover ERI symmetry");
  }
  borrowed_routes_ = routes;
  borrowed_blocks_bound_ = true;
}

NativeBlockProvider::NativeBlockProvider(const integrals::ElectronInteractionSource& source,
                                         const hf::PhysicalReference& reference, std::size_t budget,
                                         unsigned axis_tile, AOTileDomain tile_domain)
    : source_(source),
      restricted_ref_(&reference),
      reference_view_(reference.electronic_reference()),
      nbf_(reference.nbf),
      budget_(budget),
      source_bytes_(source.retained_numeric_bytes()),
      reference_bytes_(checked_mul(
          8,
          checked_add(checked_mul(5, checked_mul(reference.nbf, reference.nbf)), reference.nbf))) {
  if (!source_.supports(integrals::ElectronInteractionOperator::eri))
    throw std::invalid_argument("native MO provider requires AO ERI source capability");
  if (!axis_tile || nbf_ != source_.nbf() || reference.coefficients.size() != nbf_ * nbf_)
    throw std::invalid_argument("native MO provider/reference dimensions mismatch");
  std::size_t largest_shell = 0;
  for (const auto& shell : source_.orbital().shells) {
    const auto l = shell.angular_momentum;
    const auto count = source_.orbital().basis_representation == GENERATIVEQC_BASIS_SPHERICAL
                           ? 2 * l + 1
                           : (l + 1) * (l + 2) / 2;
    largest_shell = std::max(largest_shell, static_cast<std::size_t>(count));
  }
  // Source reads already accept arbitrary public-AO ranges. Cross-shell tiles
  // avoid repeating a full MO-output transformation for each shell-sized tile;
  // the existing checked block/batch plans charge their larger intermediates.
  const auto maximum = tile_domain == AOTileDomain::Basis ? nbf_ : largest_shell;
  tile_.fill(std::min<std::size_t>(axis_tile, maximum));
  if (!tile_[0]) throw std::invalid_argument("empty native AO source");
}

NativeBlockProvider::NativeBlockProvider(const integrals::ElectronInteractionSource& source,
                                         const hf::UnrestrictedPhysicalReference& reference,
                                         std::size_t budget, unsigned axis_tile,
                                         AOTileDomain tile_domain)
    : source_(source),
      reference_view_(reference.electronic_reference()),
      nbf_(reference.nbf),
      budget_(budget),
      source_bytes_(source.retained_numeric_bytes()),
      reference_bytes_(checked_add(
          checked_mul(8, checked_add(checked_mul(9, checked_mul(reference.nbf, reference.nbf)),
                                     checked_mul(2, reference.nbf))),
          reference.source_identity ? reference.source_identity->storage_bytes() : 0)) {
  if (!source_.supports(integrals::ElectronInteractionOperator::eri) || !axis_tile ||
      nbf_ != source_.nbf() || reference_view_.spin_channels != 2 ||
      !core::electronic_reference_shape_valid(reference_view_))
    throw std::invalid_argument("native unrestricted MO provider/source mismatch");
  const auto& system = source_.orbital();
  if (!reference.source_identity || !reference.source_identity->matches(system) ||
      reference.source_charge != system.charge ||
      reference.source_electrons != system.electron_count ||
      reference.source_multiplicity != system.multiplicity)
    throw std::invalid_argument("native unrestricted MO provider/source identity mismatch");
  std::size_t largest_shell = 0;
  for (const auto& shell : source_.orbital().shells) {
    const auto l = shell.angular_momentum;
    const auto count = source_.orbital().basis_representation == GENERATIVEQC_BASIS_SPHERICAL
                           ? 2 * l + 1
                           : (l + 1) * (l + 2) / 2;
    largest_shell = std::max(largest_shell, static_cast<std::size_t>(count));
  }
  const auto maximum = tile_domain == AOTileDomain::Basis ? nbf_ : largest_shell;
  tile_.fill(std::min<std::size_t>(axis_tile, maximum));
  if (!tile_[0]) throw std::invalid_argument("empty native AO source");
}

const hf::PhysicalReference& NativeBlockProvider::reference() const {
  if (!restricted_ref_)
    throw std::logic_error("unrestricted native MO provider has no RHF reference");
  return *restricted_ref_;
}

std::size_t NativeBlockProvider::common_host_bytes() const {
  std::size_t tile_elements = 1;
  for (const auto extent : tile_) tile_elements = checked_mul(tile_elements, extent);
  return checked_add(checked_add(checked_add(reference_bytes_, source_bytes_), 8388608ULL),
                     checked_mul(32ULL, tile_elements));
}

NumericBlockPlan NativeBlockProvider::plan(const std::array<std::size_t, 4>& shape,
                                           bool cuda) const {
  for (auto n : shape)
    if (!n || n > nbf_) throw std::invalid_argument("native MO block shape out of bounds");
  if (const auto* fitted = dynamic_cast<const DensityFittedInteractionSource*>(&source_)) {
    fitted->validate_frame(reference_view_);
    const auto output =
        checked_mul(checked_mul(shape[0], shape[1]), checked_mul(shape[2], shape[3]));
    const auto bytes = checked_add(checked_add(source_bytes_, reference_bytes_),
                                   fitted->block_capacity(shape, cuda));
    if (bytes > budget_) throw std::length_error("DF factor block exceeds memory budget");
    return {output, 0, 0, output, bytes, 0, 0, 0};
  }
  auto p = numeric_block_plan(nbf_, reference_bytes_, source_bytes_, shape, tile_, cuda);
  if (cuda && p.stage_elements > INT32_MAX)
    throw std::length_error("MO stage exceeds cuBLAS int32 range");
  if (checked_add(p.host_bytes, p.device_bytes) > budget_)
    throw std::length_error("native MO block exceeds memory budget");
  return p;
}

std::size_t NativeBlockProvider::batch_bytes(const std::array<std::size_t, 4>& shape,
                                             std::size_t requests, bool cuda) const {
  if (const auto* fitted = dynamic_cast<const DensityFittedInteractionSource*>(&source_)) {
    const auto base = checked_add(source_bytes_, reference_bytes_);
    if (requests) (void)plan(shape, cuda);
    return checked_add(base, checked_mul(requests, fitted->block_capacity(shape, cuda)));
  }
  if (!requests && !cuda) return common_host_bytes();
  const auto p = plan(shape, cuda);
  const auto host_common = common_host_bytes();
  if (p.host_bytes < host_common)
    throw std::logic_error("native MO batch host accounting underflow");

  auto common = host_common;
  auto per_request = p.host_bytes - host_common;
  if (cuda) {
    if (p.device_bytes < p.aligned_numeric)
      throw std::logic_error("native MO batch device accounting underflow");
    common = checked_add(common, p.device_bytes - p.aligned_numeric);
    per_request = checked_add(per_request, p.aligned_numeric);
  }
  return checked_add(common, checked_mul(requests, per_request));
}

std::size_t NativeBlockProvider::batch_capacity(const std::array<std::size_t, 4>& shape,
                                                bool cuda) const {
  const auto common = batch_bytes(shape, 0, cuda);
  const auto one = batch_bytes(shape, 1, cuda);
  if (one < common) throw std::logic_error("native MO batch accounting underflow");
  const auto per_request = one - common;
  if (!per_request || budget_ <= common) return 0;
  return (budget_ - common) / per_request;
}

std::size_t NativeBlockProvider::batch_bytes(std::span<const std::array<std::size_t, 4>> shapes,
                                             bool cuda) const {
  if (const auto* fitted = dynamic_cast<const DensityFittedInteractionSource*>(&source_)) {
    auto bytes = checked_add(source_bytes_, reference_bytes_);
    for (const auto& shape : shapes) {
      (void)plan(shape, cuda);
      bytes = checked_add(bytes, fitted->block_capacity(shape, cuda));
    }
    return bytes;
  }
  const auto host_common = common_host_bytes();
  auto bytes = host_common;
  std::size_t device_common = 0;
  for (std::size_t index = 0; index < shapes.size(); ++index) {
    const auto block = plan(shapes[index], cuda);
    if (block.host_bytes < host_common || (cuda && block.device_bytes < block.aligned_numeric))
      throw std::logic_error("native MO batch accounting underflow");
    bytes = checked_add(bytes, block.host_bytes - host_common);
    if (cuda) {
      const auto fixed = block.device_bytes - block.aligned_numeric;
      if (index == 0) {
        device_common = fixed;
        bytes = checked_add(bytes, fixed);
      } else if (fixed != device_common) {
        throw std::logic_error("native MO batch fixed device allowance changed by request shape");
      }
      bytes = checked_add(bytes, block.aligned_numeric);
    }
  }
  return bytes;
}

std::vector<std::vector<double>> NativeBlockProvider::get_many(
    const std::vector<MOSlots>& requests, bool cuda, int device,
    generativeqc_tensor::Metrics* metrics, ProviderWork* work) const {
  if (reference_view_.spin_channels != 1)
    throw std::invalid_argument("unrestricted MO requests require four explicit spin owners");
  std::vector<SpinMORequestView> views;
  views.reserve(requests.size());
  for (const auto& slots : requests) views.push_back({&slots, {0, 0, 0, 0}});
  return get_many_impl(views, cuda, device, metrics, work);
}

std::vector<std::vector<double>> NativeBlockProvider::get_many_spin(
    const std::vector<SpinMOSlots>& requests, ProviderWork* work, bool cuda, int device) const {
  if (reference_view_.spin_channels != 2)
    throw std::invalid_argument("spin-owned MO requests require a UHF reference");
  std::vector<SpinMORequestView> views;
  views.reserve(requests.size());
  for (const auto& request : requests) views.push_back({&request.slots, request.spins});
  return get_many_impl(views, cuda, device, nullptr, work);
}

std::vector<double> NativeBlockProvider::get_spin(const SpinMOSlots& request, ProviderWork* work,
                                                  bool cuda, int device) const {
  if (reference_view_.spin_channels != 2)
    throw std::invalid_argument("spin-owned MO request requires a UHF reference");
  auto values = get_many_impl({{&request.slots, request.spins}}, cuda, device, nullptr, work);
  return std::move(values.front());
}

std::vector<std::vector<double>> NativeBlockProvider::get_many_impl(
    const std::vector<SpinMORequestView>& requests, bool cuda, int device,
    generativeqc_tensor::Metrics* metrics, ProviderWork* work) const {
  if (requests.empty()) return {};
  runtime::df_progress::Scope trace("native_mo_blocks", cuda ? "cuda" : "host");
  ProviderWork observed_work;
  if (trace.enabled() && !work) work = &observed_work;
  const auto prior_work = trace.enabled() ? *work : ProviderWork{};
  const auto provider_started = std::chrono::steady_clock::now();

  if (const auto* fitted = dynamic_cast<const DensityFittedInteractionSource*>(&source_)) {
    fitted->validate_frame(reference_view_);
    const auto base = checked_add(source_bytes_, reference_bytes_);
    auto capacity = base;
    for (const auto& request : requests) {
      std::array<std::size_t, 4> shape{};
      for (unsigned axis = 0; axis < 4; ++axis) shape[axis] = (*request.slots)[axis].size();
      (void)plan(shape, cuda);
      capacity = checked_add(capacity, fitted->block_capacity(shape, cuda));
    }
    if (capacity > budget_) throw std::length_error("DF factor batch exceeds memory budget");
    std::vector<std::vector<double>> outputs;
    for (const auto& request : requests)
      outputs.push_back(fitted->factor_block({*request.slots, request.spins}, cuda, device,
                                             budget_ - base, work));
    if (trace.enabled()) {
      runtime::df_progress::number("factor_cache_reuses", requests.size());
      runtime::df_progress::number("source_scans", 0);
      runtime::df_progress::number("source_reads", 0);
      runtime::df_progress::number("source_values", 0);
      runtime::df_progress::number("transform_fmas",
                                   work->transform_fmas - prior_work.transform_fmas);
      runtime::df_progress::number("h2d_bytes", work->h2d_bytes - prior_work.h2d_bytes);
      runtime::df_progress::number("d2h_bytes", work->d2h_bytes - prior_work.d2h_bytes);
    }
    if (work)
      work->provider_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - provider_started)
              .count();
    return outputs;
  }

  std::vector<std::array<std::size_t, 4>> shapes;
  std::vector<NumericBlockPlan> plans;
  shapes.reserve(requests.size());
  plans.reserve(requests.size());
  for (const auto& request : requests) {
    std::array<std::size_t, 4> shape{};
    for (unsigned k = 0; k < 4; ++k) {
      if (request.spins[k] >= reference_view_.spin_channels)
        throw std::invalid_argument("native MO slot spin owner out of range");
      shape[k] = (*request.slots)[k].size();
    }
    shapes.push_back(shape);
    plans.push_back(plan(shape, cuda));
  }
  if (batch_bytes(shapes, cuda) > budget_)
    throw std::length_error("native MO batch exceeds memory budget");

  std::vector<std::array<std::size_t, 4>> prefix_keys(requests.size());
  std::vector<std::pair<std::vector<std::size_t>, unsigned>> slot_keys;
  for (std::size_t request = 0; request < requests.size(); ++request) {
    for (unsigned axis = 0; axis < 4; ++axis) {
      std::size_t key = 0;
      const auto wanted =
          std::pair{(*requests[request].slots)[axis], requests[request].spins[axis]};
      while (key < slot_keys.size() && slot_keys[key] != wanted) ++key;
      if (key == slot_keys.size()) slot_keys.push_back(wanted);
      prefix_keys[request][axis] = key;
    }
  }
  const auto prefix_reuse = generated::ordered_prefix_reuse_plan(prefix_keys);

  struct State {
    std::array<std::size_t, 4> shape{};
    NumericBlockPlan plan{};
    std::array<std::vector<double>, 4> coefficients;
    std::vector<double> output;
    std::vector<double> first;
    std::vector<double> second;
  };
  std::vector<State> states;
  states.reserve(requests.size());
  for (std::size_t request = 0; request < requests.size(); ++request) {
    State state;
    state.shape = shapes[request];
    state.plan = plans[request];
    const auto& slots = *requests[request].slots;
    for (unsigned k = 0; k < 4; ++k) {
      auto& c = state.coefficients[k];
      c.resize(nbf_ * state.shape[k]);
      const auto owner = requests[request].spins[k];
      const auto coefficients = reference_view_.channels[owner].coefficients;
      for (std::size_t mo = 0; mo < state.shape[k]; ++mo) {
        const auto column = slots[k][mo];
        if (column != padded_mo && column >= nbf_)
          throw std::invalid_argument("native MO index out of range");
        if (column == padded_mo) continue;
        if (std::find(slots[k].begin(), slots[k].begin() + mo, column) != slots[k].begin() + mo)
          throw std::invalid_argument("native MO slots require unique real columns");
        for (std::size_t mu = 0; mu < nbf_; ++mu) {
          const auto value = coefficients[mu * nbf_ + column];
          if (!std::isfinite(value)) throw std::invalid_argument("nonfinite MO coefficient");
          c[mu * state.shape[k] + mo] = value;
        }
      }
    }
    state.output.assign(state.plan.output_elements, 0.0);
    if (!cuda) {
      state.first.resize(state.plan.stage_elements);
      state.second.resize(state.plan.stage_elements);
    }
    states.push_back(std::move(state));
  }

  struct DeviceBatch {
    void* pointer{};
    ~DeviceBatch() {
#if GENERATIVEQC_HAS_CUDA
      if (pointer) posthf_cuda_batch_destroy_v1(pointer);
#endif
    }
  } device_batch;
#if GENERATIVEQC_HAS_CUDA
  char error[2048]{};
  auto check = [&](int status) {
    if (status == 2) throw std::bad_alloc();
    if (status) throw std::runtime_error(error);
  };
#endif
  if (cuda) {
#if GENERATIVEQC_HAS_CUDA
    std::vector<std::size_t> batch_shapes;
    std::vector<std::size_t> prefix_leaders;
    std::vector<double> panels;
    batch_shapes.reserve(4 * states.size());
    prefix_leaders.reserve(4 * states.size());
    std::size_t coefficient_elements = 0;
    std::size_t maximum_allocation_bytes = 0;
    for (const auto& state : states) {
      batch_shapes.insert(batch_shapes.end(), state.shape.begin(), state.shape.end());
      coefficient_elements = checked_add(coefficient_elements, state.plan.coefficient_elements);
      maximum_allocation_bytes = checked_add(maximum_allocation_bytes, state.plan.allocation_bytes);
    }
    for (const auto& leaders : prefix_reuse.leaders)
      prefix_leaders.insert(prefix_leaders.end(), leaders.begin(), leaders.end());
    panels.reserve(coefficient_elements);
    for (const auto& state : states)
      for (const auto& panel : state.coefficients)
        panels.insert(panels.end(), panel.begin(), panel.end());
    if (panels.size() != coefficient_elements)
      throw std::logic_error("native MO batch coefficient accounting mismatch");
    check(posthf_cuda_batch_create_v1(
        device, nbf_, states.size(), batch_shapes.data(), prefix_leaders.data(), tile_.data(),
        panels.data(), maximum_allocation_bytes, &device_batch.pointer, error, sizeof(error)));
    if (work)
      work->h2d_bytes = core::checked_work_add(
          work->h2d_bytes, core::checked_work_mul(coefficient_elements, sizeof(double)));
#else
    (void)device;
    throw std::runtime_error("CUDA MO provider is not compiled");
#endif
  }

  std::size_t raw_elements = 1;
  for (const auto extent : tile_) raw_elements = checked_mul(raw_elements, extent);
  const bool device_source =
      cuda && source_.supports_device_read(integrals::ElectronInteractionOperator::eri, device);
  const bool host_source = source_.supports_host_read(integrals::ElectronInteractionOperator::eri);
  if (!device_source && !host_source)
    throw std::invalid_argument(
        "native MO provider has no readable AO ERI source for this backend");
  std::vector<double> raw(device_source ? 0 : raw_elements);
  if (work) {
    work->source_scans = core::checked_work_add(work->source_scans, 1);
    work->mo_blocks = core::checked_work_add(work->mo_blocks, requests.size());
  }
  for (std::size_t u = 0; u < nbf_; u += tile_[0])
    for (std::size_t v = 0; v < nbf_; v += tile_[1])
      for (std::size_t w = 0; w < nbf_; w += tile_[2])
        for (std::size_t x = 0; x < nbf_; x += tile_[3]) {
          const std::array<std::size_t, 4> begin{u, v, w, x};
          std::array<std::size_t, 4> current{};
          std::size_t elements = 1;
          for (unsigned k = 0; k < 4; ++k) {
            current[k] = std::min(tile_[k], nbf_ - begin[k]);
            elements = checked_mul(elements, current[k]);
          }
          const auto source_started = std::chrono::steady_clock::now();
          if (device_source) {
#if GENERATIVEQC_HAS_CUDA
            double* device_values = nullptr;
            void* stream = nullptr;
            int source_device = -1;
            std::size_t capacity = 0;
            check(posthf_cuda_batch_input_v1(device_batch.pointer, &device_values, &stream,
                                             &source_device, &capacity, error, sizeof(error)));
            if (source_device != device || capacity < elements)
              throw std::logic_error("native MO device-source tile binding mismatch");
            source_.read_device(integrals::ElectronInteractionOperator::eri, begin, current,
                                {source_device, stream, device_values, capacity}, elements);
#else
            throw std::logic_error("device interaction source selected without CUDA support");
#endif
          } else {
            source_.read(integrals::ElectronInteractionOperator::eri, begin, current, raw.data(),
                         elements);
          }
          if (work) {
            work->source_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - source_started)
                    .count();
            work->source_reads = core::checked_work_add(work->source_reads, 1);
            if (device_source)
              work->device_source_reads = core::checked_work_add(work->device_source_reads, 1);
            work->source_values = core::checked_work_add(work->source_values, elements);
            for (std::size_t request = 0; request < states.size(); ++request) {
              const auto& state = states[request];
              auto work_shape = current;
              auto work_elements = elements;
              for (unsigned k = 0; k < 4; ++k) {
                const auto ao = work_shape[0];
                const auto rest = work_elements / ao;
                const auto columns = state.shape[k];
                if (!cuda || prefix_reuse.leaders[request][k] == request) {
                  work->transform_fmas = core::checked_work_add(
                      work->transform_fmas,
                      core::checked_work_mul(core::checked_work_mul(rest, ao), columns));
                  work->transform_stages = core::checked_work_add(work->transform_stages, 1);
                }
                work_elements = checked_mul(rest, columns);
                for (unsigned j = 0; j < 3; ++j) work_shape[j] = work_shape[j + 1];
                work_shape[3] = columns;
              }
            }
          }
          if (cuda) {
#if GENERATIVEQC_HAS_CUDA
            if (work) {
              work->cuda_transform_calls =
                  core::checked_work_add(work->cuda_transform_calls, states.size());
              work->cuda_batch_calls = core::checked_work_add(work->cuda_batch_calls, 1);
              if (!device_source)
                work->h2d_bytes = core::checked_work_add(
                    work->h2d_bytes, core::checked_work_mul(elements, sizeof(double)));
            }
            if (device_source)
              check(posthf_cuda_batch_add_device_v1(device_batch.pointer, begin.data(),
                                                    current.data(), error, sizeof(error)));
            else
              check(posthf_cuda_batch_add_v1(device_batch.pointer, raw.data(), begin.data(),
                                             current.data(), error, sizeof(error)));
#endif
            continue;
          }

          for (auto& state : states) {
            auto transformed_shape = current;
            auto transformed_elements = elements;
            const double* input = raw.data();
            bool write_first = true;
            for (unsigned k = 0; k < 4; ++k) {
              auto& output = write_first ? state.first : state.second;
              const auto ao = transformed_shape[0];
              const auto rest = transformed_elements / ao;
              const auto columns = state.shape[k];
              std::fill_n(output.begin(), rest * columns, 0.0);
              // Identical cyclic order to CG10 transform_tile and cuBLAS:
              // input[AO,rest]^T @ C[AO,MO] -> output[rest,MO].
              for (std::size_t r = 0; r < rest; ++r)
                for (std::size_t a = 0; a < ao; ++a)
                  for (std::size_t m = 0; m < columns; ++m)
                    output[r * columns + m] +=
                        input[a * rest + r] * state.coefficients[k][(begin[k] + a) * columns + m];
              transformed_elements = rest * columns;
              for (unsigned j = 0; j < 3; ++j) transformed_shape[j] = transformed_shape[j + 1];
              transformed_shape[3] = columns;
              input = output.data();
              write_first = !write_first;
            }
            for (std::size_t q = 0; q < state.output.size(); ++q) {
              state.output[q] += input[q];
              if (!std::isfinite(state.output[q]))
                throw std::runtime_error("nonfinite native MO transformation");
            }
          }
        }

  if (cuda) {
#if GENERATIVEQC_HAS_CUDA
    std::vector<double*> output_pointers;
    std::vector<std::size_t> output_sizes;
    output_pointers.reserve(states.size());
    output_sizes.reserve(states.size());
    for (auto& state : states) {
      output_pointers.push_back(state.output.data());
      output_sizes.push_back(state.output.size());
      if (work)
        work->d2h_bytes = core::checked_work_add(
            work->d2h_bytes, core::checked_work_mul(state.output.size(), sizeof(double)));
    }
    check(posthf_cuda_batch_download_v1(device_batch.pointer, output_pointers.data(),
                                        output_sizes.data(), output_sizes.size(), error,
                                        sizeof(error)));
    if (metrics) {
      generativeqc_tensor::Metrics measured{};
      check(posthf_cuda_batch_metrics_v1(device_batch.pointer, &measured, error, sizeof(error)));
      metrics->input_ms += measured.input_ms;
      metrics->output_ms += measured.output_ms;
      metrics->library_ms += measured.library_ms;
      metrics->kernel_ms += measured.kernel_ms;
      metrics->owned_device_bytes = std::max<decltype(metrics->owned_device_bytes)>(
          metrics->owned_device_bytes, measured.owned_device_bytes);
      metrics->provider_retained_bytes = std::max<decltype(metrics->provider_retained_bytes)>(
          metrics->provider_retained_bytes, measured.provider_retained_bytes);
    }
#else
    (void)metrics;
#endif
  }

  std::vector<std::vector<double>> outputs;
  outputs.reserve(states.size());
  for (auto& state : states) outputs.push_back(std::move(state.output));
  if (trace.enabled()) {
    // Per-call deltas keep an accumulated caller ledger from being counted
    // again. These counters describe completed source/transform work, not a
    // device-only timing or an inference from the planned numeric peak.
    runtime::df_progress::Scope::number("source_scans",
                                        work->source_scans - prior_work.source_scans);
    runtime::df_progress::Scope::number("source_reads",
                                        work->source_reads - prior_work.source_reads);
    runtime::df_progress::Scope::number("device_source_reads",
                                        work->device_source_reads - prior_work.device_source_reads);
    runtime::df_progress::Scope::number("source_values",
                                        work->source_values - prior_work.source_values);
    runtime::df_progress::Scope::number("transform_fmas",
                                        work->transform_fmas - prior_work.transform_fmas);
    runtime::df_progress::Scope::number("transform_stages",
                                        work->transform_stages - prior_work.transform_stages);
    runtime::df_progress::Scope::number("h2d_bytes", work->h2d_bytes - prior_work.h2d_bytes);
    runtime::df_progress::Scope::number("d2h_bytes", work->d2h_bytes - prior_work.d2h_bytes);
  }
  if (work)
    work->provider_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - provider_started).count();
  return outputs;
}

std::vector<double> NativeBlockProvider::get(const MOSlots& slots, bool cuda, int device,
                                             generativeqc_tensor::Metrics* metrics,
                                             ProviderWork* work) const {
  if (borrowed_blocks_bound_) {
    if (cuda && device < 0) throw std::invalid_argument("invalid borrowed MO CUDA device");
#if !GENERATIVEQC_HAS_CUDA
    if (cuda) throw std::runtime_error("CUDA MO provider is not compiled");
#endif
    std::array<std::size_t, 4> shape{};
    std::size_t elements = 1;
    for (unsigned axis = 0; axis < 4; ++axis) {
      shape[axis] = slots[axis].size();
      elements = checked_mul(elements, shape[axis]);
      for (const auto orbital : slots[axis])
        if (orbital != padded_mo && orbital >= nbf_)
          throw std::invalid_argument("borrowed MO slot is out of bounds");
    }
    (void)plan(shape, cuda);
    runtime::df_progress::Scope trace("borrowed_mo_blocks");
    std::vector<double> output(elements);
    const auto occupied = reference().nocc;
    for (std::size_t element = 0; element < elements; ++element) {
      auto remaining = element;
      std::array<std::size_t, 4> orbitals{};
      unsigned mask = 0;
      bool padded = false;
      for (unsigned reverse = 4; reverse > 0; --reverse) {
        const auto axis = reverse - 1;
        orbitals[axis] = slots[axis][remaining % shape[axis]];
        remaining /= shape[axis];
        padded = padded || orbitals[axis] == padded_mo;
        if (orbitals[axis] >= occupied) mask |= 1U << axis;
      }
      if (padded) continue;
      const auto& route = borrowed_routes_[mask];
      std::size_t offset = 0;
      for (unsigned axis = 0; axis < 4; ++axis) {
        const auto orbital = orbitals[route.permutation[axis]];
        const auto local = orbital >= occupied ? orbital - occupied : orbital;
        offset = checked_add(checked_mul(offset, route.shape[axis]), local);
      }
      output[element] = route.values[offset];
    }
    if (work) work->mo_blocks = core::checked_work_add(work->mo_blocks, 1);
    if (metrics)
      metrics->provider_retained_bytes =
          std::max(metrics->provider_retained_bytes, static_cast<std::uint64_t>(provider_bytes()));
    runtime::df_progress::Scope::number("mo_block_reuses", 1);
    return output;
  }
  std::vector<MOSlots> requests{slots};
  auto outputs = get_many(requests, cuda, device, metrics, work);
  return std::move(outputs.front());
}

DensityFittedBlockProvider::DensityFittedBlockProvider(const RawSource& source,
                                                       const hf::PhysicalReference& reference,
                                                       std::size_t budget,
                                                       double relative_threshold)
    : source_(source),
      ref_(reference),
      budget_(budget),
      n_(reference.nbf),
      naux_(source.naux()),
      relative_threshold_(relative_threshold) {
  if (!n_ || !ref_.nocc || ref_.nocc >= n_ || source_.nbf() != n_ || !naux_ ||
      ref_.coefficients.size() != checked_mul(n_, n_) || !budget_ ||
      !std::isfinite(relative_threshold_) || relative_threshold_ <= 0.0 ||
      relative_threshold_ >= 1.0)
    throw std::invalid_argument("invalid density-fitted MO provider request");

  // This bound includes source owners, value generation/factorization and the
  // returned RI-MP2 value state. Preflight it before any dense factor is built.
  const auto preparation_peak = ri_mp2_capacity(source_.orbital(), source_.auxiliary(), ref_.nocc);
  if (preparation_peak > budget_)
    throw std::length_error("density-fitted MO provider exceeds memory budget");

  auto raw =
      integrals::build_density_fitting_integrals(source_.orbital(), source_.auxiliary(), false);
  if (raw.nbf != n_ || raw.naux != naux_ || raw.metric.size() != checked_mul(naux_, naux_) ||
      raw.three_center.size() != checked_mul(checked_mul(n_, n_), naux_))
    throw std::runtime_error("density-fitted MO provider integral dimensions changed");
  const auto factor =
      integrals::factor_density_fitting_metric(raw.metric, naux_, relative_threshold_);
  metric_ = std::move(raw.metric);
  inverse_square_root_ = factor.inverse_square_root;

  const auto pair_count = checked_mul(n_, n_);
  const auto three_center_elements = checked_mul(pair_count, naux_);
  transformed_.assign(three_center_elements, 0.0);
  whitened_.assign(three_center_elements, 0.0);
  // The compiler shares the first orbital projection instead of expanding
  // both orbital sums for each output pair. Borrow whitened_ as that temporary;
  // its projection is dead before the final metric contraction overwrites it.
  // Thus the staged N^3*Q transform needs no additional retained-sized buffer.
  generated::transform_df_mo_source(
      n_, naux_, ref_.coefficients.data(), inverse_square_root_.data(), whitened_.data(),
      transformed_.data(),
      [&](std::size_t mu) { return raw.three_center.data() + mu * n_ * naux_; },
      [](char ta, char tb, std::size_t m, std::size_t n, std::size_t k, const double* a,
         const double* b, double* c) {
        // A column-major product is its reversed row-major transpose. Both
        // backends execute the same packed schedule, including non-symmetric M.
        tensor::cpu_gemm(tb, ta, n, m, k, b, a, c);
      });

  const auto reference_elements = checked_add(checked_mul(5, pair_count), n_);
  auto bytes =
      checked_add(source_capacity(source_.orbital()), source_capacity(source_.auxiliary()));
  bytes = checked_add(bytes, checked_mul(reference_elements, sizeof(double)));
  bytes = checked_add(bytes, checked_mul(metric_.size(), sizeof(double)));
  bytes = checked_add(bytes, checked_mul(inverse_square_root_.size(), sizeof(double)));
  bytes = checked_add(bytes, checked_mul(transformed_.size(), sizeof(double)));
  bytes = checked_add(bytes, checked_mul(whitened_.size(), sizeof(double)));
  provider_bytes_ = bytes;
  if (provider_bytes_ > budget_)
    throw std::length_error("density-fitted MO provider retained state exceeds memory budget");

  auto finite = [](const std::vector<double>& values) {
    return std::all_of(values.begin(), values.end(),
                       [](double value) { return std::isfinite(value); });
  };
  if (!finite(metric_) || !finite(inverse_square_root_) || !finite(transformed_) ||
      !finite(whitened_))
    throw std::runtime_error("density-fitted MO provider produced nonfinite state");
}

std::vector<double> DensityFittedBlockProvider::get(const MOSlots& slots, bool cuda, int device,
                                                    generativeqc_tensor::Metrics* metrics) const {
  (void)device;
  (void)metrics;
  if (cuda) throw std::runtime_error("CUDA density-fitted MO block execution is not implemented");
  std::array<std::size_t, 4> shape{};
  std::size_t output_elements = 1;
  for (unsigned axis = 0; axis < 4; ++axis) {
    shape[axis] = slots[axis].size();
    if (!shape[axis]) throw std::invalid_argument("density-fitted MO block has an empty axis");
    output_elements = checked_mul(output_elements, shape[axis]);
    for (std::size_t item = 0; item < shape[axis]; ++item) {
      const auto orbital = slots[axis][item];
      if (orbital != padded_mo && orbital >= n_)
        throw std::invalid_argument("density-fitted MO index out of range");
      if (orbital != padded_mo && std::find(slots[axis].begin(), slots[axis].begin() + item,
                                            orbital) != slots[axis].begin() + item)
        throw std::invalid_argument("density-fitted MO slots require unique real columns");
    }
  }
  const auto output_bytes = checked_mul(output_elements, sizeof(double));
  if (checked_add(provider_bytes_, output_bytes) > budget_)
    throw std::length_error("density-fitted MO block exceeds memory budget");

  std::vector<double> output(output_elements, 0.0);
  if (naux_ == 0) return output;
  const std::size_t m_left = checked_mul(shape[0], shape[1]);
  const std::size_t m_right = checked_mul(shape[2], shape[3]);
  auto pair_offset = [this](std::size_t p, std::size_t q) { return (p * n_ + q) * naux_; };
  auto pack_pairs = [&](const std::vector<std::size_t>& axis0,
                        const std::vector<std::size_t>& axis1, std::size_t start_pair,
                        std::size_t pair_count, double* dst) {
    const std::size_t n1 = axis1.size();
    for (std::size_t idx = 0; idx < pair_count; ++idx) {
      const std::size_t flat = start_pair + idx;
      const std::size_t p = axis0[flat / n1];
      const std::size_t q = axis1[flat % n1];
      double* row = dst + idx * naux_;
      if (p == padded_mo || q == padded_mo) {
        std::fill_n(row, naux_, 0.0);
      } else {
        std::copy_n(whitened_.data() + pair_offset(p, q), naux_, row);
      }
    }
  };

  auto run_scalar_fallback = [&]() {
    std::size_t out = 0;
    for (const auto p : slots[0])
      for (const auto q : slots[1])
        for (const auto r : slots[2])
          for (const auto s : slots[3]) {
            if (p == padded_mo || q == padded_mo || r == padded_mo || s == padded_mo) {
              ++out;
              continue;
            }
            const auto left = pair_offset(p, q), right = pair_offset(r, s);
            double value = 0.0;
            for (std::size_t aux = 0; aux < naux_; ++aux)
              value += whitened_[left + aux] * whitened_[right + aux];
            output[out++] = value;
          }
  };

  // Use bounded-scratch BLAS3 cpu_gemm (L * R^T) whenever the remaining memory
  // headroom fits at least one left and one right row; fall back to zero-scratch
  // scalar dot products under exact-byte budget ceilings.
  const std::size_t headroom = budget_ - checked_add(provider_bytes_, output_bytes);
  const std::size_t row_bytes = checked_mul(naux_, sizeof(double));
  if (headroom >= checked_mul(2, row_bytes)) {
    const std::size_t pack_budget = std::min(headroom, std::size_t{4ULL << 20});
    const std::size_t right_bytes = checked_mul(m_right, row_bytes);
    if (right_bytes + row_bytes <= pack_budget) {
      // Right panel fits intact: write GEMM slices directly into output.
      const std::size_t tile_l = std::min(m_left, (pack_budget - right_bytes) / row_bytes);
      std::vector<double> r_buf(checked_mul(m_right, naux_));
      std::vector<double> l_buf(checked_mul(tile_l, naux_));
      pack_pairs(slots[2], slots[3], 0, m_right, r_buf.data());
      for (std::size_t u0 = 0; u0 < m_left; u0 += tile_l) {
        const std::size_t len_l = std::min(tile_l, m_left - u0);
        pack_pairs(slots[0], slots[1], u0, len_l, l_buf.data());
        tensor::cpu_gemm('N', 'T', len_l, m_right, naux_, l_buf.data(), r_buf.data(),
                         output.data() + u0 * m_right);
      }
    } else {
      // Tile both left and right panels within pack_budget, reserving scratch
      // for the (tile_l x tile_r) GEMM output tile as well.
      std::size_t tile_r =
          std::min(m_right, std::max<std::size_t>(1, (pack_budget / 3) / row_bytes));
      std::size_t tile_l =
          std::min(m_left, std::max<std::size_t>(1, (pack_budget / 3) / row_bytes));
      while (tile_l > 1 &&
             checked_add(checked_mul(checked_add(tile_l, tile_r), row_bytes),
                         checked_mul(checked_mul(tile_l, tile_r), sizeof(double))) > pack_budget) {
        tile_l = std::max<std::size_t>(1, tile_l / 2);
      }
      while (tile_r > 1 &&
             checked_add(checked_mul(checked_add(tile_l, tile_r), row_bytes),
                         checked_mul(checked_mul(tile_l, tile_r), sizeof(double))) > pack_budget) {
        tile_r = std::max<std::size_t>(1, tile_r / 2);
      }
      if (checked_add(checked_mul(checked_add(tile_l, tile_r), row_bytes),
                      checked_mul(checked_mul(tile_l, tile_r), sizeof(double))) <= pack_budget) {
        std::vector<double> l_buf(checked_mul(tile_l, naux_));
        std::vector<double> r_buf(checked_mul(tile_r, naux_));
        std::vector<double> c_buf(checked_mul(tile_l, tile_r));
        for (std::size_t u0 = 0; u0 < m_left; u0 += tile_l) {
          const std::size_t len_l = std::min(tile_l, m_left - u0);
          pack_pairs(slots[0], slots[1], u0, len_l, l_buf.data());
          for (std::size_t v0 = 0; v0 < m_right; v0 += tile_r) {
            const std::size_t len_r = std::min(tile_r, m_right - v0);
            pack_pairs(slots[2], slots[3], v0, len_r, r_buf.data());
            tensor::cpu_gemm('N', 'T', len_l, len_r, naux_, l_buf.data(), r_buf.data(),
                             c_buf.data());
            for (std::size_t li = 0; li < len_l; ++li) {
              std::copy_n(c_buf.data() + li * len_r, len_r,
                          output.data() + (u0 + li) * m_right + v0);
            }
          }
        }
      } else {
        run_scalar_fallback();
      }
    }
  } else {
    run_scalar_fallback();
  }
  if (!std::all_of(output.begin(), output.end(), [](double value) { return std::isfinite(value); }))
    throw std::runtime_error("nonfinite density-fitted MO block");
  return output;
}

}  // namespace generativeqc::posthf
