#include "cc/uccsd_force.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>

#include "cc/uccsd_executor.hpp"
#include "core/work_budget.hpp"
#include "generated_uccsd_response.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "molecule/nuclear_gradient.hpp"
#include "posthf/capacity.hpp"
#include "posthf/cuda_derivative.hpp"
#include "posthf/df_interaction_source.hpp"
#include "posthf/native_provider.hpp"
#include "posthf/ump2_energy.hpp"
#include "response/solve.hpp"
#include "runtime/df_progress_trace.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::cc {
namespace {
namespace graph = ucc_generated;
using Values = graph::ResponseFeeds;
using Shape = std::array<std::size_t, 4>;
constexpr std::array<const char*, 5> amplitudes{"t1a", "t1b", "t2aa", "t2ab", "t2bb"};
constexpr std::array<const char*, 5> residuals{"r1a", "r1b", "r2aa", "r2ab", "r2bb"};

std::size_t add(std::size_t left, std::size_t right) { return posthf::checked_add(left, right); }
std::size_t mul(std::size_t left, std::size_t right) { return posthf::checked_mul(left, right); }
bool finite(std::span<const double> values) {
  return std::all_of(values.begin(), values.end(),
                     [](double value) { return std::isfinite(value); });
}
Shape coordinates(std::size_t flat, const Shape& shape, unsigned rank) {
  Shape result{};
  for (unsigned axis = rank; axis > 0; --axis) {
    result[axis - 1] = flat % shape[axis - 1];
    flat /= shape[axis - 1];
  }
  return result;
}
std::size_t offset(const Shape& indices, const Shape& shape, unsigned rank) {
  std::size_t result = 0;
  for (unsigned axis = 0; axis < rank; ++axis) result = result * shape[axis] + indices[axis];
  return result;
}
Shape shape(const graph::FeedSpec& spec, const Shape& sizes) {
  Shape result{1, 1, 1, 1};
  for (unsigned axis = 0; axis < spec.rank; ++axis) result[axis] = sizes[spec.axes[axis]];
  return result;
}

/** One bounded arena, with detached outputs before its next use. Input shape
 * checks and semantic work admission precede every generated program action. */
class Runtime {
 public:
  Runtime(std::size_t nbf, std::size_t alpha, std::size_t beta)
      : sizes{alpha, beta, nbf - alpha, nbf - beta}, nbf(nbf) {}

  graph::ResponseSizes input_sizes(const std::string& program) const {
    return graph::response_inputs(program, sizes[0], sizes[1], sizes[2], sizes[3], nbf, nbf, 1);
  }
  graph::ResponseSizes output_sizes(const std::string& program) const {
    return graph::response_outputs(program, sizes[0], sizes[1], sizes[2], sizes[3], nbf, nbf, 1);
  }
  std::size_t required(const std::string& program) const {
    return graph::response_required(program, sizes[0], sizes[1], sizes[2], sizes[3], nbf, nbf, 1);
  }
  std::size_t work(const std::string& program) const {
    return graph::response_work(program, sizes[0], sizes[1], sizes[2], sizes[3], nbf, nbf, 1);
  }
  Values zero_inputs(const std::string& program) const {
    Values result;
    for (const auto& [name, count] : input_sizes(program)) result[name].resize(count);
    return result;
  }
  struct PreparedProgram {
    std::string program;
    std::string phase;
    std::string admit_label;
    std::uint64_t program_work{};
    std::size_t arena_required{};
    std::vector<std::pair<std::string, std::size_t>> input_specs;
    std::vector<std::pair<std::string, std::size_t>> output_specs;
  };

  PreparedProgram prepare(const std::string& program) const {
    PreparedProgram prepared;
    prepared.program = program;
    prepared.phase = "uccsd_graph/" + program;
    prepared.admit_label = "uccsd_response/" + program;
    prepared.program_work = work(program);
    prepared.arena_required = required(program);
    const auto ins = input_sizes(program);
    prepared.input_specs.assign(ins.begin(), ins.end());
    const auto outs = output_sizes(program);
    prepared.output_specs.assign(outs.begin(), outs.end());
    return prepared;
  }

  // Evaluate a pre-resolved program without rebuilding input/output size maps
  // or copying arena views into heap-allocated Values maps on CPU host runs.
  // The callback receives either arena-backed views (CPU) or owned executor
  // outputs (CUDA) and must finish reading before the next Runtime call.
  template <class Callback>
  void run_prepared(
      const PreparedProgram& prepared, const Values& inputs,
      const std::vector<std::pair<const std::vector<double>*, std::size_t>>& bound_inputs,
      Callback&& consume, unsigned phase_iteration_ceiling = 0) {
    runtime::df_progress::Scope trace(prepared.phase.c_str(), cuda ? "cuda" : "host");
    executed_work = core::checked_work_add(executed_work, prepared.program_work);
    core::admit_correlation_work(
        prepared.admit_label, executed_work, numeric_capacity_bytes, nbf, sizes[0], sizes[1],
        phase_iteration_ceiling ? phase_iteration_ceiling : iteration_ceiling);
    for (std::size_t idx = 0; idx < bound_inputs.size(); ++idx) {
      const auto* vec = bound_inputs[idx].first;
      const auto count = bound_inputs[idx].second;
      if (!vec || vec->size() != count || !finite(*vec))
        throw std::invalid_argument("invalid native unrestricted response input: " +
                                    prepared.input_specs[idx].first);
    }
    if (executor) {
      const auto owned = executor->evaluate(prepared.program, inputs);
      consume([&](const std::string& name) -> const double* { return owned.at(name).data(); });
      return;
    }
    if (arena.size() < prepared.arena_required) arena.resize(prepared.arena_required);
    const auto views =
        graph::response_evaluate(prepared.program, sizes[0], sizes[1], sizes[2], sizes[3], nbf, nbf,
                                 1, inputs, arena.data(), arena.size());
    for (const auto& [name, count] : prepared.output_specs) {
      if (count && !finite(std::span<const double>(views.at(name), count)))
        throw std::runtime_error("nonfinite unrestricted response output");
    }
    consume([&](const std::string& name) -> const double* { return views.at(name); });
  }

  Values run(const std::string& program, const Values& inputs,
             unsigned phase_iteration_ceiling = 0) {
    const auto phase = "uccsd_graph/" + program;
    runtime::df_progress::Scope trace(phase.c_str(), cuda ? "cuda" : "host");
    executed_work = core::checked_work_add(executed_work, work(program));
    core::admit_correlation_work(
        "uccsd_response/" + program, executed_work, numeric_capacity_bytes, nbf, sizes[0], sizes[1],
        phase_iteration_ceiling ? phase_iteration_ceiling : iteration_ceiling);
    for (const auto& [name, count] : input_sizes(program)) {
      const auto found = inputs.find(name);
      if (found == inputs.end() || found->second.size() != count || !finite(found->second))
        throw std::invalid_argument("invalid native unrestricted response input: " + name);
    }
    if (executor) return executor->evaluate(program, inputs);
    arena.resize(required(program));
    const auto views = graph::response_evaluate(program, sizes[0], sizes[1], sizes[2], sizes[3],
                                                nbf, nbf, 1, inputs, arena.data(), arena.size());
    Values result;
    for (const auto& [name, count] : output_sizes(program)) {
      auto& values = result[name];
      if (count) values.assign(views.at(name), views.at(name) + count);
      if (!finite(values)) throw std::runtime_error("nonfinite unrestricted response output");
    }
    return result;
  }

  Shape sizes;
  std::size_t nbf{};
  std::uint64_t executed_work{};
  std::size_t numeric_capacity_bytes{};
  unsigned iteration_ceiling{};
  std::vector<double> arena;
  bool cuda{};
  int device{};
  std::unique_ptr<UnrestrictedCudaExecutor> executor;
};

struct Excitation {
  unsigned block{}, rank{};
  Shape indices{}, shape{};
};

std::vector<Excitation> excitations(const Runtime& runtime) {
  std::vector<Excitation> result;
  for (unsigned block = 0; block < amplitudes.size(); ++block) {
    const auto spec =
        std::find_if(graph::kFeeds.begin(), graph::kFeeds.end(),
                     [&](const auto& item) { return std::string(item.name) == amplitudes[block]; });
    const auto dimensions = shape(*spec, runtime.sizes);
    const auto count =
        graph::checked_product({dimensions[0], dimensions[1], dimensions[2], dimensions[3]});
    for (std::size_t flat = 0; flat < count; ++flat) {
      const auto indices = coordinates(flat, dimensions, spec->rank);
      if ((block == 2 || block == 4) && (indices[0] >= indices[1] || indices[2] >= indices[3]))
        continue;
      result.push_back({block, spec->rank, indices, dimensions});
    }
  }
  return result;
}

/** Pull back with U*, not by choosing one same-spin tensor entry. The dual
 * residual lift below includes its distinct 1/4 Frobenius multiplicity. */
std::vector<double> pullback(const Values& bars, const std::vector<Excitation>& entries) {
  std::vector<double> result(entries.size());
  for (std::size_t slot = 0; slot < entries.size(); ++slot) {
    const auto& entry = entries[slot];
    const auto& values = bars.at("bar_" + std::string(amplitudes[entry.block]));
    auto indices = entry.indices;
    result[slot] = values[offset(indices, entry.shape, entry.rank)];
    if (entry.block != 2 && entry.block != 4) continue;
    std::swap(indices[0], indices[1]);
    result[slot] -= values[offset(indices, entry.shape, 4)];
    std::swap(indices[2], indices[3]);
    result[slot] += values[offset(indices, entry.shape, 4)];
    std::swap(indices[0], indices[1]);
    result[slot] -= values[offset(indices, entry.shape, 4)];
  }
  return result;
}
void lift(Values& inputs, std::span<const double> packed, const std::vector<Excitation>& entries) {
  for (const auto* name : residuals) {
    auto& values = inputs.at("bar_" + std::string(name));
    std::fill(values.begin(), values.end(), 0.0);
  }
  for (std::size_t slot = 0; slot < entries.size(); ++slot) {
    const auto& entry = entries[slot];
    auto& values = inputs.at("bar_" + std::string(residuals[entry.block]));
    auto indices = entry.indices;
    const double value = packed[slot] / ((entry.block == 2 || entry.block == 4) ? 4.0 : 1.0);
    values[offset(indices, entry.shape, entry.rank)] = value;
    if (entry.block != 2 && entry.block != 4) continue;
    std::swap(indices[0], indices[1]);
    values[offset(indices, entry.shape, 4)] = -value;
    std::swap(indices[2], indices[3]);
    values[offset(indices, entry.shape, 4)] = value;
    std::swap(indices[0], indices[1]);
    values[offset(indices, entry.shape, 4)] = -value;
  }
}
void accumulate(Values& destination, const Values& source) {
  for (const auto& [name, values] : source) {
    auto& target = destination.at(name);
    if (target.size() != values.size())
      throw std::invalid_argument("unrestricted cotangent shape mismatch");
    for (std::size_t item = 0; item < values.size(); ++item) target[item] += values[item];
    if (!finite(target)) throw std::runtime_error("nonfinite unrestricted accumulated cotangent");
  }
}

Values raw_inputs(Runtime& runtime, const hf::UnrestrictedPhysicalReference& reference,
                  const integrals::ElectronInteractionSource& source, std::size_t budget,
                  const integrals::ElectronInteractionSource* independent_reference) {
  auto inputs = runtime.zero_inputs(independent_reference ? "raw_separate" : "raw");
  std::vector<double> scratch(mul(runtime.nbf, runtime.nbf));
  for (unsigned spin = 0; spin < 2; ++spin) {
    const std::string suffix = spin ? "b" : "a";
    tensor::cpu_congruence('T', runtime.nbf, reference.coefficients[spin].data(),
                           reference.hcore.data(), inputs.at("h_" + suffix).data(), scratch.data());
    auto& rotation = inputs.at("rotation_" + suffix);
    for (std::size_t orbital = 0; orbital < runtime.nbf; ++orbital)
      rotation[orbital * runtime.nbf + orbital] = 1.0;
  }
  posthf::NativeBlockProvider provider(
      source, reference, budget, runtime.cuda ? 8 : 2,
      runtime.cuda ? posthf::AOTileDomain::Basis : posthf::AOTileDomain::Shell);
  std::vector<std::size_t> all(runtime.nbf);
  std::iota(all.begin(), all.end(), 0);
  for (const auto& pair : std::array<std::string, 3>{"aa", "ab", "bb"}) {
    const auto left = pair[0] == 'a' ? 0U : 1U, right = pair[1] == 'a' ? 0U : 1U;
    inputs.at("g_" + pair) = provider.get_spin({{all, all, all, all}, {left, left, right, right}},
                                               nullptr, runtime.cuda, runtime.device);
  }
  if (independent_reference) {
    posthf::NativeBlockProvider reference_provider(
        *independent_reference, reference, budget, runtime.cuda ? 8 : 2,
        runtime.cuda ? posthf::AOTileDomain::Basis : posthf::AOTileDomain::Shell);
    for (const auto& pair : std::array<std::string, 3>{"aa", "ab", "bb"}) {
      const auto left = pair[0] == 'a' ? 0U : 1U, right = pair[1] == 'a' ? 0U : 1U;
      inputs.at("reference_g_" + pair) =
          reference_provider.get_spin({{all, all, all, all}, {left, left, right, right}}, nullptr,
                                      runtime.cuda, runtime.device);
    }
  }
  return inputs;
}

bool repeated(const std::array<std::size_t, 6>& selected, const std::array<unsigned, 3>& spins) {
  for (unsigned first = 0; first < 3; ++first)
    for (unsigned second = first + 1; second < 3; ++second)
      if (spins[first] == spins[second] &&
          (selected[first] == selected[second] || selected[first + 3] == selected[second + 3]))
        return true;
  return false;
}

/** Bounded singleton reverse tiles plus paired X/Y pages. Off-diagonal Fock
 * bars are generated at exactly the same parent amplitudes as diagonal bars. */
template <class Bindings>
double triples_response(const std::string& channel, const std::array<unsigned, 3>& spins,
                        const Bindings& bindings, Runtime& runtime,
                        const hf::UnrestrictedPhysicalReference& reference, const Values& feeds,
                        Values& parameter_seeds, Values& amplitude_bars) {
  std::array<std::size_t, 6> dimensions{};
  std::size_t count = 1;
  for (unsigned axis = 0; axis < 6; ++axis) {
    dimensions[axis] = runtime.sizes[spins[axis % 3] + (axis < 3 ? 0 : 2)];
    count = mul(count, dimensions[axis]);
  }
  const auto alpha = static_cast<unsigned>(std::count(spins.begin(), spins.end(), 0));
  if (runtime.sizes[0] < alpha || runtime.sizes[1] < 3 - alpha || runtime.sizes[2] < alpha ||
      runtime.sizes[3] < 3 - alpha)
    return 0.0;
  const auto select = [&](std::size_t flat, const auto& extents) {
    std::array<std::size_t, 6> selected{};
    for (unsigned axis = 6; axis > 0; --axis) {
      selected[axis - 1] = flat % extents[axis - 1];
      flat /= extents[axis - 1];
    }
    return selected;
  };
  // Pre-resolve feed metadata, source strides, owning loop level, target pointers,
  // and reusable input buffers once per channel instead of repeating linear FeedSpec
  // lookups, coordinates()/offset() div/mod arithmetic, and map allocations per 6-tuple.
  constexpr std::string_view kExternalLabels = "ijkabc";
  struct ResolvedBinding {
    bool is_eps{};
    std::size_t eps_pos{};
    unsigned eps_spin{};
    unsigned rank{};
    unsigned owner_level{};
    std::array<unsigned, 4> axes{};
    std::array<std::size_t, 4> ext_pos{};
    Shape dimensions{};
    Shape src_strides{};
    Shape tile_shape{1, 1, 1, 1};
    std::size_t tile_size{1};
    // External (ext_pos, src_stride) terms for O(1) base offset calculation.
    unsigned ext_count{};
    std::array<std::size_t, 4> ext_term_pos{};
    std::array<std::size_t, 4> ext_term_stride{};
    // Internal axis layout: 0 (scalar), 1 (1D linear walk), or >1 (general fallback).
    unsigned internal_count{};
    std::size_t internal_len{1};
    std::size_t internal_stride{0};
    const std::vector<double>* feed{};
    std::vector<double>* bar_target{};
    std::vector<double>* input_buf{};
    std::string bar_name;
  };
  Values reusable_inputs;
  std::vector<ResolvedBinding> resolved;
  resolved.reserve(std::size(bindings));
  for (const auto& binding : bindings) {
    ResolvedBinding rb;
    rb.bar_name = "bar_" + std::string(binding.name);
    rb.input_buf = &reusable_inputs[binding.name];
    if (std::string_view(binding.source).starts_with("eps_")) {
      rb.is_eps = true;
      rb.eps_pos = kExternalLabels.find(binding.labels[0]);
      if (rb.eps_pos >= 6)
        throw std::invalid_argument("unknown unrestricted triples orbital label");
      rb.eps_spin = spins[rb.eps_pos % 3];
      rb.owner_level = static_cast<unsigned>(rb.eps_pos);
      rb.input_buf->resize(1);
    } else {
      const auto spec = std::find_if(
          graph::kFeeds.begin(), graph::kFeeds.end(),
          [&](const auto& item) { return std::string_view(item.name) == binding.source; });
      if (spec == graph::kFeeds.end())
        throw std::invalid_argument("unknown unrestricted triples source");
      rb.rank = binding.rank;
      rb.dimensions = shape(*spec, runtime.sizes);
      // Compute row-major strides in the source feed tensor.
      std::size_t stride = 1;
      for (unsigned axis = rb.rank; axis > 0; --axis) {
        rb.src_strides[axis - 1] = stride;
        stride *= rb.dimensions[axis - 1];
      }
      unsigned max_ext = 0;
      for (unsigned axis = 0; axis < binding.rank; ++axis) {
        rb.axes[axis] = binding.axes[axis];
        rb.ext_pos[axis] = kExternalLabels.find(binding.labels[axis]);
        const std::size_t axis_stride = rb.src_strides[binding.axes[axis]];
        if (rb.ext_pos[axis] < 6) {
          rb.ext_term_pos[rb.ext_count] = rb.ext_pos[axis];
          rb.ext_term_stride[rb.ext_count] = axis_stride;
          ++rb.ext_count;
          max_ext = std::max(max_ext, static_cast<unsigned>(rb.ext_pos[axis]));
        } else if (binding.labels[axis] == 'm' || binding.labels[axis] == 'e') {
          rb.tile_shape[axis] = rb.dimensions[binding.axes[axis]];
          ++rb.internal_count;
          rb.internal_len = rb.tile_shape[axis];
          rb.internal_stride = axis_stride;
        }
      }
      rb.owner_level = max_ext;
      rb.tile_size = graph::checked_product(
          {rb.tile_shape[0], rb.tile_shape[1], rb.tile_shape[2], rb.tile_shape[3]});
      rb.input_buf->resize(rb.tile_size);
      rb.feed = &feeds.at(binding.source);
      const std::string src_name(binding.source);
      rb.bar_target = src_name.starts_with('t') ? &amplitude_bars.at("bar_" + src_name)
                                                : &parameter_seeds.at("bar_" + src_name);
    }
    resolved.push_back(std::move(rb));
  }
  // Keep bar_triples_energy permanently present so node pointers stay stable
  // and the hot 6-tuple loop performs zero std::map insert/erase allocations.
  reusable_inputs["bar_triples_energy"] = {1.0};

  // Group bindings by owning loop level so bindings independent of inner
  // virtual indices (a, b, c) are gathered once per outer index change.
  std::array<std::vector<std::size_t>, 6> level_bindings;
  for (std::size_t idx = 0; idx < resolved.size(); ++idx)
    level_bindings[resolved[idx].owner_level].push_back(idx);

  const auto binding_base_offset = [](const ResolvedBinding& rb,
                                      const std::array<std::size_t, 6>& selected) -> std::size_t {
    std::size_t base = 0;
    for (unsigned term = 0; term < rb.ext_count; ++term)
      base += selected[rb.ext_term_pos[term]] * rb.ext_term_stride[term];
    return base;
  };
  const auto gather_binding = [&](ResolvedBinding& rb, const std::array<std::size_t, 6>& selected) {
    if (rb.is_eps) {
      (*rb.input_buf)[0] =
          reference
              .orbital_energies[rb.eps_spin][selected[rb.eps_pos] +
                                             (rb.eps_pos < 3 ? 0 : reference.nocc[rb.eps_spin])];
      return;
    }
    const double* src = rb.feed->data();
    double* dst = rb.input_buf->data();
    if (rb.internal_count <= 1) {
      const std::size_t base = binding_base_offset(rb, selected);
      if (rb.tile_size == 1) {
        dst[0] = src[base];
      } else if (rb.internal_stride == 1) {
        std::memcpy(dst, src + base, rb.internal_len * sizeof(double));
      } else {
        for (std::size_t t = 0; t < rb.internal_len; ++t)
          dst[t] = src[base + t * rb.internal_stride];
      }
      return;
    }
    for (std::size_t flat = 0; flat < rb.tile_size; ++flat) {
      const auto indices = coordinates(flat, rb.tile_shape, rb.rank);
      Shape source_indices{};
      for (unsigned axis = 0; axis < rb.rank; ++axis) {
        source_indices[rb.axes[axis]] =
            rb.ext_pos[axis] < 6 ? selected[rb.ext_pos[axis]] : indices[axis];
      }
      dst[flat] = src[offset(source_indices, rb.dimensions, rb.rank)];
    }
  };
  const auto scatter_binding = [&](const ResolvedBinding& rb,
                                   const std::array<std::size_t, 6>& selected,
                                   const double* bar_vals) {
    double* target = rb.bar_target->data();
    if (rb.internal_count <= 1) {
      const std::size_t base = binding_base_offset(rb, selected);
      if (rb.tile_size == 1) {
        target[base] += bar_vals[0];
      } else if (rb.internal_stride == 1) {
        for (std::size_t t = 0; t < rb.internal_len; ++t) target[base + t] += bar_vals[t];
      } else {
        for (std::size_t t = 0; t < rb.internal_len; ++t)
          target[base + t * rb.internal_stride] += bar_vals[t];
      }
      return;
    }
    for (std::size_t tflat = 0; tflat < rb.tile_size; ++tflat) {
      const auto indices = coordinates(tflat, rb.tile_shape, rb.rank);
      Shape source_indices{};
      for (unsigned axis = 0; axis < rb.rank; ++axis) {
        source_indices[rb.axes[axis]] =
            rb.ext_pos[axis] < 6 ? selected[rb.ext_pos[axis]] : indices[axis];
      }
      target[offset(source_indices, rb.dimensions, rb.rank)] += bar_vals[tflat];
    }
  };
  auto fill_inputs = [&](const std::array<std::size_t, 6>& selected) {
    for (auto& rb : resolved) gather_binding(rb, selected);
  };
  const auto bind_inputs = [](const Runtime::PreparedProgram& prepared, const Values& map) {
    std::vector<std::pair<const std::vector<double>*, std::size_t>> bound;
    bound.reserve(prepared.input_specs.size());
    for (const auto& [name, expected] : prepared.input_specs) {
      const auto found = map.find(name);
      bound.emplace_back(found == map.end() ? nullptr : &found->second, expected);
    }
    return bound;
  };
  // Cache (x, y) from Loop 1 (<= 32 MiB) so the 6 off-diagonal Fock moment passes reuse
  // them directly instead of re-evaluating "vectors_<channel>" 6 extra times per 6-tuple.
  constexpr std::size_t kMaxXyCacheTuples = 2u * 1024u * 1024u;
  const bool cache_xy = count <= kMaxXyCacheTuples;
  std::vector<double> x_cache(cache_xy ? count : 0, 0.0);
  std::vector<double> y_cache(cache_xy ? count : 0, 0.0);
  std::array<std::size_t, 6> strides{};
  strides[5] = 1;
  for (unsigned axis = 5; axis > 0; --axis) strides[axis - 1] = strides[axis] * dimensions[axis];

  const auto vec_prepared = runtime.prepare("vectors_" + channel);
  const auto bar_prepared = runtime.prepare("bars_" + channel);
  const auto vec_bound = bind_inputs(vec_prepared, reusable_inputs);
  const auto bar_bound = bind_inputs(bar_prepared, reusable_inputs);
  const std::string key_triples_energy = "triples_energy";
  const std::string key_x = "x";
  const std::string key_y = "y";
  const bool s01 = spins[0] == spins[1];
  const bool s02 = spins[0] == spins[2];
  const bool s12 = spins[1] == spins[2];
  double energy = 0.0;
  std::array<std::size_t, 6> selected{};
  for (std::size_t i = 0; i < dimensions[0]; ++i) {
    selected[0] = i;
    for (std::size_t idx : level_bindings[0]) gather_binding(resolved[idx], selected);
    const std::size_t flat0 = i * strides[0];
    for (std::size_t j = 0; j < dimensions[1]; ++j) {
      if (s01 && i == j) continue;
      selected[1] = j;
      for (std::size_t idx : level_bindings[1]) gather_binding(resolved[idx], selected);
      const std::size_t flat1 = flat0 + j * strides[1];
      for (std::size_t k = 0; k < dimensions[2]; ++k) {
        if ((s02 && i == k) || (s12 && j == k)) continue;
        selected[2] = k;
        for (std::size_t idx : level_bindings[2]) gather_binding(resolved[idx], selected);
        const std::size_t flat2 = flat1 + k * strides[2];
        for (std::size_t a = 0; a < dimensions[3]; ++a) {
          selected[3] = a;
          for (std::size_t idx : level_bindings[3]) gather_binding(resolved[idx], selected);
          const std::size_t flat3 = flat2 + a * strides[3];
          for (std::size_t b = 0; b < dimensions[4]; ++b) {
            if (s01 && a == b) continue;
            selected[4] = b;
            for (std::size_t idx : level_bindings[4]) gather_binding(resolved[idx], selected);
            const std::size_t flat4 = flat3 + b * strides[4];
            for (std::size_t c = 0; c < dimensions[5]; ++c) {
              if ((s02 && a == c) || (s12 && b == c)) continue;
              selected[5] = c;
              for (std::size_t idx : level_bindings[5]) gather_binding(resolved[idx], selected);
              const std::size_t flat = flat4 + c;
              runtime.run_prepared(vec_prepared, reusable_inputs, vec_bound, [&](const auto& get) {
                energy += get(key_triples_energy)[0];
                if (cache_xy) {
                  x_cache[flat] = get(key_x)[0];
                  y_cache[flat] = get(key_y)[0];
                }
              });
              runtime.run_prepared(bar_prepared, reusable_inputs, bar_bound, [&](const auto& get) {
                for (const auto& rb : resolved) {
                  if (rb.is_eps) continue;
                  scatter_binding(rb, selected, get(rb.bar_name));
                }
              });
            }
          }
        }
      }
    }
  }
  for (unsigned axis = 0; axis < 6; ++axis) {
    auto extents = dimensions;
    extents[axis] = 1;
    const auto others = count / dimensions[axis];
    std::vector<double> numerators(dimensions[axis]), resolvents(dimensions[axis]);
    const auto moment_prepared = runtime.prepare("moment_" + channel + "_" + std::to_string(axis));
    const auto spin = spins[axis % 3];
    const std::string name = std::string(axis < 3 ? "foo_" : "fvv_") + (spin ? "bb" : "aa");
    auto& target = parameter_seeds.at("bar_" + name);
    Values moment_inputs{
        {"x_left", {0.0}}, {"y_left", {0.0}}, {"x_right", {0.0}}, {"y_right", {0.0}}};
    const auto moment_bound = bind_inputs(moment_prepared, moment_inputs);
    double& x_left = moment_inputs["x_left"][0];
    double& y_left = moment_inputs["y_left"][0];
    double& x_right = moment_inputs["x_right"][0];
    double& y_right = moment_inputs["y_right"][0];
    for (std::size_t flat = 0; flat < others; ++flat) {
      auto selected = select(flat, extents);
      std::size_t base_flat = 0;
      if (cache_xy) {
        for (unsigned a = 0; a < 6; ++a) base_flat += selected[a] * strides[a];
      }
      for (std::size_t orbital = 0; orbital < dimensions[axis]; ++orbital) {
        if (cache_xy) {
          const std::size_t full_flat = base_flat + orbital * strides[axis];
          numerators[orbital] = x_cache[full_flat];
          resolvents[orbital] = y_cache[full_flat];
        } else {
          selected[axis] = orbital;
          numerators[orbital] = resolvents[orbital] = 0.0;
          if (repeated(selected, spins)) continue;
          fill_inputs(selected);
          runtime.run_prepared(vec_prepared, reusable_inputs, vec_bound, [&](const auto& get) {
            numerators[orbital] = get(key_x)[0];
            resolvents[orbital] = get(key_y)[0];
          });
        }
      }
      for (std::size_t left = 0; left < dimensions[axis]; ++left) {
        x_left = numerators[left];
        y_left = resolvents[left];
        for (std::size_t right = left; right < dimensions[axis]; ++right) {
          x_right = numerators[right];
          y_right = resolvents[right];
          double value = 0.0;
          runtime.run_prepared(moment_prepared, moment_inputs, moment_bound,
                               [&](const auto& get) { value = get(name)[0]; });
          target[left * dimensions[axis] + right] += value;
          if (left != right) target[right * dimensions[axis] + left] += value;
        }
      }
    }
  }
  return energy;
}

/** Four O(N^5) staged transforms keep each spin's physical frame on its own
 * chemists' slots. The AO weight is contracted shell-locally, not differentiated
 * by materializing coordinate-major ERI derivative tensors. */
std::vector<double> derivative(const hf::UnrestrictedPhysicalReference& reference,
                               const core::System& system, const Values& weights, bool cuda,
                               int device, std::size_t budget,
                               const posthf::DensityFittedInteractionSource* fitted,
                               bool separate_reference,
                               const integrals::CorrelationIntegralBackend& backend) {
  const auto nbf = reference.nbf, n2 = mul(nbf, nbf), n4 = mul(n2, n2);
  std::vector<double> one(n2), overlap(n2), temporary(n2), scratch(n2);
  for (unsigned spin = 0; spin < 2; ++spin) {
    const std::string suffix = spin ? "b" : "a";
    for (const auto& item : std::array<std::string, 2>{"h_", "overlap_"}) {
      tensor::cpu_congruence('N', nbf, reference.coefficients[spin].data(),
                             weights.at(item + suffix).data(), temporary.data(), scratch.data());
      auto& target = item == "h_" ? one : overlap;
      for (std::size_t flat = 0; flat < n2; ++flat) target[flat] += temporary[flat];
    }
  }
  std::vector<double> gradient;
  if (cuda) {
#if GENERATIVEQC_HAS_CUDA
    if (!backend.one_electron_gradient)
      throw std::invalid_argument("unrestricted CUDA forces require an explicit integral backend");
    gradient = backend.one_electron_gradient(device, system, overlap, one, budget);
    molecule::add_nuclear_repulsion_gradient(system, gradient);
#else
    throw std::invalid_argument("unrestricted CUDA force requires a CUDA build");
#endif
  } else
    gradient = integrals::contract_weighted_one_electron_derivative(system, overlap, one, true);
  if (fitted) {
    fitted->validate_frame(reference.electronic_reference());
    const auto naux = fitted->naux();
    const auto factor_count = fitted->spin_factors(0).size();
    std::array<std::vector<double>, 2> seeds{std::vector<double>(factor_count),
                                             std::vector<double>(factor_count)};
    // Exact BLAS3 contraction for the DF Gram pair cotangent:
    //   seeds[left][pq, P]  += sum_{rs} cotangent[pq, rs] * B[right][rs, P]
    //   seeds[right][rs, P] += sum_{pq} cotangent[pq, rs] * B[left][pq, P]
    for (const auto& pair : std::array<std::string, 3>{"aa", "ab", "bb"}) {
      const auto left = pair[0] == 'a' ? 0U : 1U, right = pair[1] == 'a' ? 0U : 1U;
      const auto& cotangent = weights.at("g_" + pair);
      if (cotangent.size() != n4 || !finite(cotangent))
        throw std::invalid_argument("invalid DF Gram pair cotangent");
      if (n2 > 0 && naux > 0) {
        const auto& factors_left = fitted->spin_factors(left);
        const auto& factors_right = fitted->spin_factors(right);
        tensor::cpu_gemm('N', 'N', n2, naux, n2, cotangent.data(), factors_right.data(),
                         seeds[left].data(), 1.0, 1.0);
        tensor::cpu_gemm('T', 'N', n2, naux, n2, cotangent.data(), factors_left.data(),
                         seeds[right].data(), 1.0, 1.0);
      }
    }
    std::vector<double> raw(factor_count), root(mul(fitted->naux(), fitted->naux()));
    for (unsigned spin = 0; spin < 2; ++spin) {
      const auto bars = fitted->pullback_factors(spin, seeds[spin]);
      for (std::size_t index = 0; index < raw.size(); ++index)
        raw[index] += bars.three_center[index];
      for (std::size_t index = 0; index < root.size(); ++index)
        root[index] += bars.inverse_root[index];
    }
    const auto fitted_gradient = fitted->nuclear_derivative(raw, root);
    for (std::size_t coordinate = 0; coordinate < gradient.size(); ++coordinate)
      gradient[coordinate] += fitted_gradient.at(coordinate);
    if (!separate_reference) {
      if (!finite(gradient)) throw std::runtime_error("nonfinite unrestricted fitted force");
      for (auto& value : gradient) value = -value;
      return gradient;
    }
  }
#if GENERATIVEQC_HAS_CUDA
  std::unique_ptr<posthf::CudaEriDerivativeBatch> cuda_derivative;
  if (cuda)
    cuda_derivative = std::make_unique<posthf::CudaEriDerivativeBatch>(device, system, budget);
#endif
  std::vector<double> ao(n4), first(n4), second(n4);
  const auto transform = [&](const std::string& prefix) {
    std::fill(ao.begin(), ao.end(), 0.0);
    for (const auto& pair : std::array<std::string, 3>{"aa", "ab", "bb"}) {
      first = weights.at(prefix + pair);
      for (unsigned axis = 0; axis < 4; ++axis) {
        const auto spin = pair[axis / 2] == 'a' ? 0U : 1U;
        const auto& coefficients = reference.coefficients[spin];
        const auto rest = n4 / nbf;
        // second[flat * nbf + row] = sum_orb first[orb * rest + flat] * coefficients[row * nbf +
        // orb] i.e. second = first^T * coefficients^T.
        tensor::cpu_gemm('T', 'T', rest, nbf, nbf, first.data(), coefficients.data(),
                         second.data());
        first.swap(second);
      }
      for (std::size_t flat = 0; flat < n4; ++flat) ao[flat] += first[flat];
    }
  };
  transform(fitted ? "reference_g_" : "g_");
  std::vector<std::size_t> offsets{0};
  for (const auto& shell : system.shells)
    offsets.push_back(
        add(offsets.back(), system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL
                                ? 2 * shell.angular_momentum + 1
                                : molecule::cartesian_count(shell.angular_momentum)));
  if (offsets.back() != nbf)
    throw std::invalid_argument("unrestricted derivative shell/frame mismatch");
  const auto shells = fitted && !separate_reference ? 0 : system.shells.size();
  for (std::size_t first_shell = 0; first_shell < shells; ++first_shell)
    for (std::size_t second_shell = 0; second_shell < shells; ++second_shell)
      for (std::size_t third_shell = 0; third_shell < shells; ++third_shell)
        for (std::size_t fourth_shell = 0; fourth_shell < shells; ++fourth_shell) {
          const std::array<std::size_t, 4> selected{first_shell, second_shell, third_shell,
                                                    fourth_shell};
          Shape extents{};
          for (unsigned axis = 0; axis < 4; ++axis)
            extents[axis] = offsets[selected[axis] + 1] - offsets[selected[axis]];
          std::vector<double> tile(
              graph::checked_product({extents[0], extents[1], extents[2], extents[3]}));
          const std::size_t o0 = offsets[first_shell];
          const std::size_t o1 = offsets[second_shell];
          const std::size_t o2 = offsets[third_shell];
          const std::size_t o3 = offsets[fourth_shell];
          double* dst = tile.data();
          for (std::size_t p = 0; p < extents[0]; ++p) {
            const std::size_t base0 = (o0 + p) * nbf;
            for (std::size_t q = 0; q < extents[1]; ++q) {
              const std::size_t base1 = (base0 + o1 + q) * nbf;
              for (std::size_t r = 0; r < extents[2]; ++r) {
                const std::size_t src_off = (base1 + o2 + r) * nbf + o3;
                std::memcpy(dst, ao.data() + src_off, extents[3] * sizeof(double));
                dst += extents[3];
              }
            }
          }
          if (cuda) {
#if GENERATIVEQC_HAS_CUDA
            cuda_derivative->append(selected, tile, gradient);
            continue;
#endif
          }
          const auto values =
              integrals::contract_weighted_eri_shell_derivative(system, selected, tile);
          for (unsigned slot = 0; slot < 4; ++slot)
            for (unsigned axis = 0; axis < 3; ++axis)
              gradient[3 * system.shells[selected[slot]].atom_index + axis] +=
                  values[3 * slot + axis];
        }
#if GENERATIVEQC_HAS_CUDA
  if (cuda_derivative) cuda_derivative->finish(gradient);
#endif
  for (auto& value : gradient) value = -value;
  if (!finite(gradient)) throw std::runtime_error("nonfinite unrestricted analytic force");
  return gradient;
}

}  // namespace

std::size_t unrestricted_force_capacity(std::size_t nbf, std::size_t alpha, std::size_t beta,
                                        const SolverOptions& options, bool triples,
                                        std::size_t reference_capacity, bool separate_reference,
                                        std::size_t derivative_capacity) {
  const auto primal = unrestricted_capacity(nbf, alpha, beta, options, triples, reference_capacity);
  Runtime runtime(nbf, alpha, beta);
  const std::string suffix = separate_reference ? "_separate" : "";
  std::vector<std::string> programs{"lambda", "raw" + suffix, "physical" + suffix,
                                    "correction" + suffix};
  if (triples)
    for (const auto& channel : std::array<std::string, 4>{"aaa", "aab", "abb", "bbb"}) {
      programs.push_back("vectors_" + channel);
      programs.push_back("bars_" + channel);
      for (unsigned axis = 0; axis < 6; ++axis)
        programs.push_back("moment_" + channel + "_" + std::to_string(axis));
    }
  std::size_t arena = 0, retained = 0;
  for (const auto& program : programs) {
    arena = std::max(arena, runtime.required(program));
    for (const auto& [name, count] : runtime.input_sizes(program)) retained = add(retained, count);
    for (const auto& [name, count] : runtime.output_sizes(program)) retained = add(retained, count);
  }
  // Bound all detached frames, canonical seeds, map copies, derivative buffers
  // and callback results simultaneously, including overallocated arena capacity.
  auto count =
      add(mul(4, retained), add(mul(2, arena), graph::checked_product({16, nbf, nbf, nbf, nbf})));
  const auto pairs = [](std::size_t count) { return count < 2 ? 0 : mul(count, count - 1) / 2; };
  const auto dimension =
      add(add(mul(alpha, nbf - alpha), mul(beta, nbf - beta)),
          add(add(mul(pairs(alpha), pairs(nbf - alpha)), mul(pairs(beta), pairs(nbf - beta))),
              graph::checked_product({alpha, beta, nbf - alpha, nbf - beta})));
  const auto orbital_dimension = add(mul(alpha, nbf - alpha), mul(beta, nbf - beta));
  response::GmresOptions controls;
  controls.absolute_tolerance = 1e-11;
  controls.max_workspace_bytes = options.max_bytes;
  auto peak = add(primal, add(mul(count, sizeof(double)),
                              std::max(derivative_capacity, posthf::source_scratch_bytes)));
  if (dimension) peak = add(peak, response::prepare_gmres(dimension, controls).workspace_bytes);
  if (orbital_dimension)
    peak = add(peak, response::prepare_gmres(orbital_dimension, controls).workspace_bytes);
  if (peak > options.max_bytes)
    throw std::length_error(
        "complete native unrestricted force endpoint exceeds numeric memory budget");
  return peak;
}

UnrestrictedForce unrestricted_force(
    const hf::UnrestrictedPhysicalReference& reference,
    const integrals::ElectronInteractionSource& source, const UnrestrictedSolve& parent,
    const SolverOptions& options, bool triples, std::size_t reference_capacity,
    const response::LinearResponseProblem* orbital_problem, bool cuda, int device,
    const posthf::DensityFittedInteractionSource* fitted,
    const integrals::ElectronInteractionSource* independent_reference,
    const integrals::CorrelationIntegralBackend& backend) {
  const std::string suffix = independent_reference ? "_separate" : "";
  const auto derivative_capacity = cuda ? posthf::one_electron_response_capacity(source.orbital())
                                        : posthf::source_scratch_bytes;
  UnrestrictedForce result;
  result.numeric_capacity_bytes = unrestricted_force_capacity(
      reference.nbf, reference.nocc[0], reference.nocc[1], options, triples, reference_capacity,
      independent_reference != nullptr, derivative_capacity);
  mp2::validate_unrestricted_energy_input(reference, source, options.denominator_threshold);
  if (!parent.converged || reference.commutator_residual > 1e-8 ||
      std::max(parent.replay_singles_residual, parent.replay_doubles_residual) >
          options.residual_tolerance)
    throw std::invalid_argument("unrestricted force requires a freshly qualified physical parent");
  Runtime runtime(reference.nbf, reference.nocc[0], reference.nocc[1]);
  runtime.cuda = cuda;
  runtime.device = device;
  if (cuda) {
#if GENERATIVEQC_HAS_CUDA
    runtime.executor =
        make_unrestricted_cuda_executor(reference.nbf, reference.nocc[0], reference.nocc[1], device,
                                        options.max_bytes - result.numeric_capacity_bytes, true);
    posthf::NativeBlockProvider provider(source, reference, options.max_bytes, 8,
                                         posthf::AOTileDomain::Basis);
    result.numeric_capacity_bytes =
        add(result.numeric_capacity_bytes,
            add(runtime.executor->numeric_capacity_bytes(),
                provider.batch_bytes({reference.nbf, reference.nbf, reference.nbf, reference.nbf},
                                     1, true)));
    if (result.numeric_capacity_bytes > options.max_bytes)
      throw std::length_error("complete unrestricted CUDA force exceeds numeric memory budget");
#else
    throw std::invalid_argument("unrestricted CUDA force requires a CUDA build");
#endif
  }
  auto raw = raw_inputs(runtime, reference, source, options.max_bytes, independent_reference);
  runtime.numeric_capacity_bytes = result.numeric_capacity_bytes;
  runtime.iteration_ceiling = options.max_iterations;
  auto fields = runtime.run("raw" + suffix, raw);
  const auto n2 = mul(reference.nbf, reference.nbf);
  double electronic = 0.0;
  for (unsigned spin = 0; spin < 2; ++spin)
    for (std::size_t flat = 0; flat < n2; ++flat)
      electronic += 0.5 * reference.density[spin][flat] *
                    (reference.hcore[flat] + reference.fock[spin][flat]);
  if (!std::isfinite(fields.at("reference_electronic_energy")[0]) || !std::isfinite(electronic) ||
      std::abs(fields.at("reference_electronic_energy")[0] - electronic) > 1e-8)
    throw std::runtime_error("unrestricted response raw-Hamiltonian/reference mismatch");
  for (unsigned block = 0; block < amplitudes.size(); ++block)
    fields[amplitudes[block]] = parent.amplitudes[block];
  const auto replay = runtime.run("cc", fields);
  double residual = 0;
  for (const auto* name : residuals)
    for (double value : replay.at(name)) {
      if (!std::isfinite(value))
        throw std::runtime_error("unrestricted response failed fresh physical CC replay");
      residual = std::max(residual, std::abs(value));
    }
  const double replay_energy = replay.at("correlation_energy")[0];
  if (!std::isfinite(replay_energy) ||
      std::abs(replay_energy - parent.correlation_energy) > 1e-10 ||
      residual > options.residual_tolerance)
    throw std::runtime_error("unrestricted response failed fresh physical CC replay");
  auto lambda_inputs = runtime.zero_inputs("lambda");
  for (auto& [name, values] : lambda_inputs)
    if (const auto found = fields.find(name); found != fields.end()) values = found->second;
  lambda_inputs.at("bar_correlation_energy")[0] = 1.0;
  auto parameter_seeds = runtime.zero_inputs("correction" + suffix);
  for (auto& [name, values] : parameter_seeds)
    if (const auto found = raw.find(name); found != raw.end()) values = found->second;
  Values amplitude_bars;
  for (unsigned block = 0; block < amplitudes.size(); ++block)
    amplitude_bars["bar_" + std::string(amplitudes[block])].resize(parent.amplitudes[block].size());
  if (triples) {
    runtime::df_progress::Scope trace("uccsd_triples_response", cuda ? "cuda" : "host");
    double energy = 0;
    energy += triples_response("aaa", {0, 0, 0}, graph::kBindings_aaa, runtime, reference, fields,
                               parameter_seeds, amplitude_bars);
    energy += triples_response("aab", {0, 0, 1}, graph::kBindings_aab, runtime, reference, fields,
                               parameter_seeds, amplitude_bars);
    energy += triples_response("abb", {0, 1, 1}, graph::kBindings_abb, runtime, reference, fields,
                               parameter_seeds, amplitude_bars);
    energy += triples_response("bbb", {1, 1, 1}, graph::kBindings_bbb, runtime, reference, fields,
                               parameter_seeds, amplitude_bars);
    if (!std::isfinite(energy) || std::abs(energy - parent.triples_energy) > 1e-10)
      throw std::runtime_error("unrestricted triples response/energy replay mismatch");
  }
  std::optional<runtime::df_progress::Scope> lambda_trace;
  lambda_trace.emplace("uccsd_lambda", cuda ? "cuda" : "host");
  response::GmresOptions controls;
  controls.absolute_tolerance = 1e-11;
  controls.relative_tolerance = 1e-11;
  controls.max_iterations = 300;
  controls.max_workspace_bytes = options.max_bytes;
  auto bars = runtime.run("lambda", lambda_inputs, controls.max_iterations);
  accumulate(bars, amplitude_bars);
  const auto entries = excitations(runtime);
  auto rhs = pullback(bars, entries);
  for (auto& value : rhs) value = -value;
  const auto action = [&](std::span<const double> input, std::span<double> output) {
    lambda_inputs.at("bar_correlation_energy")[0] = 0.0;
    lift(lambda_inputs, input, entries);
    const auto values =
        pullback(runtime.run("lambda", lambda_inputs, controls.max_iterations), entries);
    std::copy(values.begin(), values.end(), output.begin());
  };
  result.lambda.status = response::GmresStatus::initial_residual;
  if (!entries.empty()) {
    std::vector<double> lambda_diagonal;
    lambda_diagonal.reserve(entries.size());
    const auto& eps_a = reference.orbital_energies[0];
    const auto& eps_b = reference.orbital_energies[1];
    const auto na = reference.nocc[0];
    const auto nb = reference.nocc[1];
    for (const auto& entry : entries) {
      double d = 1.0;
      if (entry.block == 0) {
        d = eps_a[na + entry.indices[1]] - eps_a[entry.indices[0]];
      } else if (entry.block == 1) {
        d = eps_b[nb + entry.indices[1]] - eps_b[entry.indices[0]];
      } else if (entry.block == 2) {
        d = eps_a[na + entry.indices[2]] + eps_a[na + entry.indices[3]] - eps_a[entry.indices[0]] -
            eps_a[entry.indices[1]];
      } else if (entry.block == 3) {
        d = eps_a[na + entry.indices[2]] + eps_b[nb + entry.indices[3]] - eps_a[entry.indices[0]] -
            eps_b[entry.indices[1]];
      } else {
        d = eps_b[nb + entry.indices[2]] + eps_b[nb + entry.indices[3]] - eps_b[entry.indices[0]] -
            eps_b[entry.indices[1]];
      }
      lambda_diagonal.push_back(d);
    }
    const response::LinearResponseProblem lambda_problem(entries.size(), action);
    const auto lambda_plan = response::prepare_response(lambda_problem, controls);
    result.lambda = response::solve_response(lambda_plan, lambda_problem, rhs, {}, lambda_diagonal);
    if (!result.lambda.converged())
      throw std::runtime_error("unrestricted corrected Lambda did not converge");
  }
  lambda_inputs.at("bar_correlation_energy")[0] = 1.0;
  lift(lambda_inputs, result.lambda.solution, entries);
  bars = runtime.run("lambda", lambda_inputs, controls.max_iterations);
  accumulate(bars, amplitude_bars);
  const double lambda_stationarity = response::stable_norm(pullback(bars, entries));
  if (!std::isfinite(lambda_stationarity) || lambda_stationarity > 1e-9)
    throw std::runtime_error("fresh unrestricted Lagrangian amplitude stationarity failed");
  lambda_trace.reset();
  auto physical = runtime.zero_inputs("physical" + suffix);
  for (auto& [name, values] : physical) {
    if (const auto found = raw.find(name); found != raw.end()) values = found->second;
    if (const auto found = lambda_inputs.find(name); found != lambda_inputs.end())
      values = found->second;
  }
  const auto correction = runtime.run("correction" + suffix, parameter_seeds);
  auto weights = runtime.run("physical" + suffix, physical);
  accumulate(weights, correction);
  std::vector<double> orbital_rhs, diagonal;
  for (unsigned spin = 0; spin < 2; ++spin) {
    const auto& values = weights.at(spin ? "orbital_rhs_b" : "orbital_rhs_a");
    orbital_rhs.insert(orbital_rhs.end(), values.begin(), values.end());
    for (std::size_t occupied = 0; occupied < reference.nocc[spin]; ++occupied)
      for (std::size_t virtual_orbital = reference.nocc[spin]; virtual_orbital < reference.nbf;
           ++virtual_orbital)
        diagonal.push_back(reference.orbital_energies[spin][virtual_orbital] -
                           reference.orbital_energies[spin][occupied]);
  }
  result.orbital.status = response::GmresStatus::initial_residual;
  if (!orbital_rhs.empty()) {
    runtime::df_progress::Scope trace("uccsd_orbital_response", cuda ? "cuda" : "host");
    if (!orbital_problem || orbital_problem->dimension() != orbital_rhs.size())
      throw std::invalid_argument("unrestricted force orbital owner/dimension mismatch");
    const auto plan = response::prepare_response(*orbital_problem, controls);
    result.orbital = response::solve_response(plan, *orbital_problem, orbital_rhs, {}, diagonal);
    if (!result.orbital.converged())
      throw std::runtime_error("unrestricted UHF adjoint did not converge");
  }
  physical.at("bar_reference_electronic_energy")[0] = 1.0;
  std::size_t position = 0;
  for (const auto* name : {"bar_fov_aa", "bar_fov_bb"})
    for (auto& value : physical.at(name)) value = result.orbital.solution[position++];
  weights = runtime.run("physical" + suffix, physical);
  accumulate(weights, correction);
  for (const auto* name : {"stationarity_a", "stationarity_b"})
    for (double value : weights.at(name)) {
      if (!std::isfinite(value))
        throw std::runtime_error("fresh unrestricted full orbital stationarity failed");
      result.stationarity_residual = std::max(result.stationarity_residual, std::abs(value));
    }
  if (!std::isfinite(result.stationarity_residual) || result.stationarity_residual > 1e-7)
    throw std::runtime_error("fresh unrestricted full orbital stationarity failed");
  if (fitted) {
    std::size_t nonzero_seeds = 0;
    for (const auto* name : {"g_aa", "g_ab", "g_bb"}) {
      const auto& values = weights.at(name);
      nonzero_seeds =
          add(nonzero_seeds,
              static_cast<std::size_t>(std::count_if(values.begin(), values.end(),
                                                     [](double value) { return value != 0; })));
    }
    // Each Gram seed updates both factor legs with one FMA per auxiliary.
    // Admit cumulatively before derivative() can start traversing the seeds.
    runtime.executed_work = core::checked_work_add(
        runtime.executed_work,
        core::checked_work_mul(core::checked_work_mul(2, fitted->naux()), nonzero_seeds));
    core::admit_correlation_work("uccsd_response/df_pair_cotangent", runtime.executed_work,
                                 result.numeric_capacity_bytes, reference.nbf, reference.nocc[0],
                                 reference.nocc[1], options.max_iterations);
  }
  runtime::df_progress::Scope derivative_trace("uccsd_nuclear_response", cuda ? "cuda" : "host");
  result.forces =
      derivative(reference, source.orbital(), weights, cuda, device, derivative_capacity, fitted,
                 independent_reference != nullptr, backend);
  return result;
}

}  // namespace generativeqc::cc
