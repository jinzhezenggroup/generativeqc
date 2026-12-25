#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>

#include "generated_df_ccsd_hoisted_cpu.hpp"

namespace generativeqc::cc {

// Complete per-evaluation DF storage/work choice. The caller adds histories,
// inputs, replay arena and retained host state before allocation. A rejected
// fast candidate can be replanned with allow_hoisting=false under the same
// budget, without materializing any omitted four-index virtual block.
struct DFIterationPlan {
  bool hoisted{};
  std::size_t iteration{}, auxiliary{}, preparation{}, accumulation{};
  std::size_t preparation_terms{}, auxiliary_terms{}, core_terms{};
  /** Compiler layout admitted before allocating or preparing any provider.
   * Dimensions are retained for binding, not a vendor/algorithm selection.
   * A missing layout is the complete bounded ordered-graph fallback.
   */
  struct ContractionLayout {
    std::size_t occupied, virtuals, auxiliary;
  };
  std::optional<ContractionLayout> contractions{};
  std::size_t auxiliary_batch_size{1};
  bool mixed_auxiliary{};
  std::size_t strict_auxiliary_batch_size{1};
};

inline DFIterationPlan df_ordered_iteration_plan(std::size_t o, std::size_t v, std::size_t q,
                                                 bool cuda, bool allow_hoisting) {
  using generated::df::checked_add;
  using generated::df::checked_mul;
  namespace fast = generated::dfhoist;
  const auto n1 = checked_mul(o, v), n2 = checked_mul(n1, n1);
  const auto old_terms = cuda ? fast::fallback_virtual_cuda_contraction_terms(o, v)
                              : fast::fallback_virtual_cpu_contraction_terms(o, v);
  DFIterationPlan plan{false,
                       generated::dfcore::iteration_arena_elements(o, v),
                       cuda ? generated::df::virtual_cuda_arena_elements(o, v)
                            : generated::df::virtual_cpu_arena_elements(o, v),
                       0,
                       checked_add(n1, n2),
                       0,
                       old_terms,
                       fast::fallback_core_contraction_terms(o, v)};
  if (!allow_hoisting) return plan;
  const auto prepare_work = fast::prepare_contraction_terms(o, v);
  const auto q_work = fast::auxiliary_contraction_terms(o, v);
  const auto core_work = fast::iteration_contraction_terms(o, v);
  const auto old_work = checked_add(checked_mul(q, old_terms), plan.core_terms);
  const auto new_work = checked_add(prepare_work, checked_add(checked_mul(q, q_work), core_work));
  if (new_work >= old_work) return plan;
  plan.hoisted = true;
  plan.iteration = fast::iteration_arena_elements(o, v);
  // Independent convergence replay still uses the original expanded one-Q
  // action. Its arena can be reused because all accumulated outputs are owned.
  plan.auxiliary = std::max(plan.auxiliary, fast::auxiliary_arena_elements(o, v));
  plan.preparation = fast::prepare_arena_elements(o, v);
  plan.accumulation =
      checked_add(plan.accumulation, checked_add(checked_mul(3, n2), checked_mul(v, v)));
  plan.preparation_terms = prepare_work;
  plan.auxiliary_terms = q_work;
  plan.core_terms = core_work;
  return plan;
}

/** Admit compiler contraction layouts from shapes, never a method selector.
 * The enclosing owner charges the complete arena and provider allowance and
 * may retain df_ordered_iteration_plan on budget or preparation refusal.
 */
inline DFIterationPlan df_iteration_plan(std::size_t o, std::size_t v, std::size_t q, bool cuda,
                                         bool allow_hoisting, std::size_t auxiliary_batch_size = 1,
                                         bool mixed_auxiliary = false) {
  using generated::df::checked_add;
  namespace fast = generated::dfhoist;
  auto plan = df_ordered_iteration_plan(o, v, q, cuda, allow_hoisting);
  if (cuda && plan.hoisted && fast::prepare_packed_dimensions_fit(o, v) &&
      fast::auxiliary_packed_dimensions_fit(o, v) && fast::iteration_packed_dimensions_fit(o, v)) {
    plan.contractions.emplace(DFIterationPlan::ContractionLayout{o, v, q});
    plan.mixed_auxiliary = mixed_auxiliary;
    plan.iteration = fast::iteration_packed_arena_elements(o, v);
    plan.auxiliary = std::max(plan.auxiliary, fast::auxiliary_packed_arena_elements(o, v));
    plan.preparation = fast::prepare_packed_arena_elements(o, v);
    plan.preparation_terms = fast::prepare_packed_contraction_terms(o, v);
    plan.auxiliary_terms = fast::auxiliary_packed_contraction_terms(o, v);
    plan.core_terms = fast::iteration_packed_contraction_terms(o, v);
    if (auxiliary_batch_size > 1) {
      plan.auxiliary_batch_size = auxiliary_batch_size;
      // Retain one-Q capacity for an uneven tail and independent replay.
      auto batched = fast::auxiliary_batched_arena_elements(o, v, auxiliary_batch_size);
      // Uniform FP32 warmup has identical slot geometry at half the byte
      // width. Strict polishing borrows this lease, never a second arena.
      if (mixed_auxiliary) batched = checked_add(batched, 1) / 2;
      plan.auxiliary = std::max(plan.auxiliary, batched);
    }
    plan.strict_auxiliary_batch_size = mixed_auxiliary
                                           ? std::max<std::size_t>(1, plan.auxiliary_batch_size / 2)
                                           : plan.auxiliary_batch_size;
    // Fixed, Q-independent slots make half-width Q8 slightly smaller than
    // FP64 Q4. Include those slots rather than shrinking polishing to Q2.
    if (mixed_auxiliary && plan.strict_auxiliary_batch_size > 1)
      plan.auxiliary = std::max(plan.auxiliary, fast::auxiliary_batched_arena_elements(
                                                    o, v, plan.strict_auxiliary_batch_size));
  }
  return plan;
}

}  // namespace generativeqc::cc
