#include "host_factorized_second.hpp"
#include "integrals/host_factorized_primitives.hpp"

namespace generativeqc::integrals {

bool full_range_primitive_mixed_cpu(const unsigned* angular, unsigned component,
                                    const double* record, const double* direction, double* output) {
  return scf::factorized_second::primitive(0, 0, angular, component, record, direction, output);
}

}  // namespace generativeqc::integrals
