#pragma once

#include <cstdint>
#include <limits>

namespace generativeqc::scf {

/** The execution plan maps a whole bucket to the CUDA grid's batch axis. */
inline constexpr std::uint64_t cuda_df_max_batch = 65535;

/** The CUDA matrix provider indexes a complete AO matrix with signed int32. */
constexpr bool cuda_df_ao_matrix_indexable(std::uint64_t nao) noexcept {
  return nao && nao <= std::numeric_limits<std::int32_t>::max() / nao;
}

}  // namespace generativeqc::scf
