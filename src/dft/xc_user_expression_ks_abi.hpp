#pragma once

namespace generativeqc::dft {

/** LDA derivatives in polarized coordinates: energy, a, b, aa, ab, bb.
 * A false result denotes domain or arithmetic failure, with no published output. */
using UserLdaResponse = bool (*)(const double rho[2], double derivatives[6]) noexcept;

}  // namespace generativeqc::dft

namespace generativeqc::dft::user_expression {

// Not a Libxc identifier or a curated family receipt.
inline constexpr unsigned kFunctionalCode = 0x58435531;
inline constexpr unsigned kDomainVersion = 6;
inline constexpr char kScfDomain[] = "user-expression/physical-semilocal-v1";

}  // namespace generativeqc::dft::user_expression
