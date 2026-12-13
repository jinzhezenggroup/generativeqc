#ifndef GENERATIVEQC_METHODS_XTB_METHOD_HPP
#define GENERATIVEQC_METHODS_XTB_METHOD_HPP

#include <memory>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "methods/method.hpp"

namespace generativeqc::methods::detail {

generativeqc_status validate_xtb_system(generativeqc_method method, const core::System& system,
                                        std::string& detail);

std::unique_ptr<PreparedCalculation> prepare_xtb_calculation(
    const Capabilities& capabilities, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor,
    const core::System* auxiliary_basis = nullptr);

std::unique_ptr<PreparedBatch> prepare_xtb_batch(const Capabilities& capabilities,
                                                 core::ContextState& context,
                                                 std::vector<core::System> systems,
                                                 const generativeqc_method_descriptor& descriptor,
                                                 generativeqc_batch_flags flags,
                                                 const core::System* auxiliary_basis = nullptr);

}  // namespace generativeqc::methods::detail

#endif
