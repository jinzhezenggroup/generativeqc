#ifndef GENERATIVEQC_TENSOR_CUDA_OZAKI_II_HPP
#define GENERATIVEQC_TENSOR_CUDA_OZAKI_II_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "core/finite_reductions.hpp"
#include "tensor/cuda_ozaki_int8.hpp"

#if defined(__CUDACC__)
#define GQC_OZ2_HD __host__ __device__
#else
#define GQC_OZ2_HD
#endif

namespace generativeqc::tensor::ozaki_ii {

inline constexpr int kMinModuli = 14;
inline constexpr int kMaxModuli = 16;
inline constexpr int kNumTables = kMaxModuli - kMinModuli + 1;
inline constexpr std::size_t kHardMaxKTile = 32768;  // 32768 * 128^2 = 2^29 << INT32_MAX
inline constexpr int kExtremeExpLimit = 900;         // |e| > 900 => transparent cuBLAS fallback

/** Maximal pairwise-coprime moduli <= 256 (s = 14..16, log2(M) = 110.27 / 117.89 / 125.48 bits).
 *  Centered residues lie strictly in [-128, 127] and fit in signed int8_t without loss. */
inline constexpr int kModuli[kMaxModuli] = {256, 253, 251, 247, 245, 243, 241, 239,
                                            233, 229, 227, 223, 211, 199, 197, 193};

inline constexpr int kHalfMod[kMaxModuli] = {127, 126, 125, 123, 122, 121, 120, 119,
                                             116, 114, 113, 111, 105, 99,  98,  96};

/** Unsigned 32-bit Barrett multipliers floor(2^32 / m_p) for p >= 1 (0 for m_0 = 256).
 *  Guarantees 0 <= x - __umulhi(x, b) * m_p < 2 * m_p for all uint32_t x (1 conditional sub). */
inline constexpr std::uint32_t kBarrettU32[kMaxModuli] = {
    0U,        16976155U, 17111423U, 17388531U, 17530478U, 17674762U, 17821441U, 17970574U,
    18433336U, 18755315U, 18920560U, 19259943U, 20355295U, 21582750U, 21801864U, 22253716U};

/** Precomputed 2^32 mod m_p for zero-division 64-bit modular reduction. */
inline constexpr std::uint32_t kPow2_32Mod[kMaxModuli] = {
    0U, 81U, 123U, 139U, 186U, 130U, 15U, 110U, 8U, 161U, 176U, 7U, 51U, 46U, 88U, 108U};

/** Binary32 reciprocals 1 / m_p for exact integer quotient estimation q = round(sum r_p / m_p). */
inline constexpr float kInvModF32[kMaxModuli] = {
    3.906250000e-03f, 3.952569328e-03f, 3.984063864e-03f, 4.048583098e-03f,
    4.081632476e-03f, 4.115226213e-03f, 4.149377812e-03f, 4.184100311e-03f,
    4.291845486e-03f, 4.366812296e-03f, 4.405286163e-03f, 4.484305158e-03f,
    4.739336669e-03f, 5.025125574e-03f, 5.076142028e-03f, 5.181347020e-03f};

struct CrtTable {
  int s;
  std::uint64_t M_lo;
  std::uint64_t M_hi;
  std::uint64_t half_M_lo;
  std::uint64_t half_M_hi;
  std::uint64_t Mp_lo[kMaxModuli];
  std::uint64_t Mp_hi[kMaxModuli];
  std::uint16_t yp[kMaxModuli];
  double L_gemm;
};

/** Exact compile-time 128-bit CRT reconstruction tables for s = 14, 15, 16. */
inline constexpr CrtTable kCrtTables[kNumTables] = {
    // s = 14: log2(M) = 110.27 bits
    {
        14,
        0x7461497da8062500ULL,
        0x00004cfe73237fc4ULL,
        0x3a30a4bed4031280ULL,
        0x0000267f3991bfe2ULL,
        {0xc47461497da80625ULL, 0x1dcdcaa97a164900ULL, 0xc13a85e700ab5f00ULL, 0x2d09b8c88a86c300ULL,
         0x0e0f0691c0f27100ULL, 0x1f07c65c2be28700ULL, 0xa3017746a1187500ULL, 0xb8b8a430ba022b00ULL,
         0xc0c62f8f5f35dd00ULL, 0xf9cd005227dc4100ULL, 0x2ec0258a23b35700ULL, 0xd3c0263684c57b00ULL,
         0x3ac9dd29d8c22700ULL, 0xf501c67ad7adb300ULL, 0ULL, 0ULL},
        {0x0000004cfe73237fULL, 0x0000004de82ba673ULL, 0x0000004e87169465ULL, 0x0000004fcca4efefULL,
         0x000000507368a27bULL, 0x000000511ceb137dULL, 0x00000051c93dc1dbULL, 0x000000527872c268ULL,
         0x00000054981dd14dULL, 0x000000561263a601ULL, 0x00000056d4865be9ULL, 0x00000058633e2674ULL,
         0x0000005d6a19a59cULL, 0x000000630c280ecaULL, 0ULL, 0ULL},
        {173, 63, 83, 184, 181, 65, 161, 200, 60, 51, 135, 125, 110, 66, 0, 0},
        2.75238569286164640e+16,
    },
    // s = 15: log2(M) = 117.89 bits
    {
        15,
        0x8edd8db24cba7900ULL,
        0x003b3fce9a51522dULL,
        0xc76ec6d9265d3c80ULL,
        0x001d9fe74d28a916ULL,
        {0x2d8edd8db24cba79ULL, 0xef5cf46af3262d00ULL, 0xb2090ac383e01b00ULL, 0xa87b325299b40f00ULL,
         0xd1900e297a90f500ULL, 0xe0fba4edc551e300ULL, 0x7020c959f7d20900ULL, 0x2616597f23ab1700ULL,
         0x5882995444731100ULL, 0x3ac13f38ac7e0500ULL, 0xf9dce34d7901f300ULL, 0xf2dd67f42bf7a700ULL,
         0x3d573133cd680300ULL, 0x8a5dbc87f8aabf00ULL, 0x7461497da8062500ULL, 0ULL},
        {0x00003b3fce9a5152ULL, 0x00003bf3a9971695ULL, 0x00003c6df460324dULL, 0x00003d687aeca30dULL,
         0x00003de8cf8508b1ULL, 0x00003e6b40e5ff48ULL, 0x00003eefdc862e04ULL, 0x00003f76b04f9a96ULL,
         0x000041190ef210d5ULL, 0x0000423c26aebf85ULL, 0x000042d18b64ba70ULL, 0x000044045ed397e6ULL,
         0x000047e2a5bc7139ULL, 0x00004c385ad3622eULL, 0x00004cfe73237fc4ULL, 0ULL},
        {201, 157, 31, 105, 83, 25, 199, 18, 76, 163, 109, 141, 173, 166, 177, 0},
        3.86315741259282496e+17,
    },
    // s = 16: log2(M) = 125.48 bits
    {
        16,
        0xb507d36bd8953900ULL,
        0x2cab1ac2574ef458ULL,
        0x5a83e9b5ec4a9c80ULL,
        0x16558d612ba77a2cULL,
        {0x58b507d36bd89539ULL, 0x751444a14fc7ed00ULL, 0x38d11d666bf45b00ULL, 0x04e0f045e0bf4f00ULL,
         0xfd9aad456748b500ULL, 0x9db75741c2bc2300ULL, 0x88b7ccd3d558c900ULL, 0xb6d978d9e3fc5700ULL,
         0xba7598879abfd100ULL, 0x4bb0a9ba0b01c500ULL, 0x5f875d683a783300ULL, 0x18eb5f1525b4e700ULL,
         0x3ebc180ddb6a4300ULL, 0x50ab228278b9ff00ULL, 0xbd5867bbaca1e500ULL,
         0x8edd8db24cba7900ULL},
        {0x002cab1ac2574ef4ULL, 0x002d32b2dae80709ULL, 0x002d8ee53c85ec93ULL, 0x002e4bc4ac66ed4cULL,
         0x002eac84734b8e0eULL, 0x002f0edbed6575f1ULL, 0x002f72d54128b158ULL, 0x002fd87aec038b32ULL,
         0x003113e4447eb0d7ULL, 0x0031ef5929be6371ULL, 0x00325ffa16f08f2cULL, 0x0033474b7d85851dULL,
         0x003631def3115c27ULL, 0x0039767c795d0516ULL, 0x003a0bd4cdc3531bULL,
         0x003b3fce9a51522dULL},
        {9, 204, 99, 149, 201, 121, 31, 10, 68, 40, 137, 196, 49, 105, 5, 181},
        5.36686979768736358e+18,
    },
};

#if defined(__CUDACC__)
static __device__ __constant__ const int kDevModuli[kMaxModuli] = {
    256, 253, 251, 247, 245, 243, 241, 239, 233, 229, 227, 223, 211, 199, 197, 193};
static __device__ __constant__ const int kDevHalfMod[kMaxModuli] = {
    127, 126, 125, 123, 122, 121, 120, 119, 116, 114, 113, 111, 105, 99, 98, 96};
static __device__ __constant__ const std::uint32_t kDevBarrettU32[kMaxModuli] = {
    0U,        16976155U, 17111423U, 17388531U, 17530478U, 17674762U, 17821441U, 17970574U,
    18433336U, 18755315U, 18920560U, 19259943U, 20355295U, 21582750U, 21801864U, 22253716U};
static __device__ __constant__ const std::uint32_t kDevPow2_32Mod[kMaxModuli] = {
    0U, 81U, 123U, 139U, 186U, 130U, 15U, 110U, 8U, 161U, 176U, 7U, 51U, 46U, 88U, 108U};
static __device__ __constant__ const float kDevInvModF32[kMaxModuli] = {
    3.906250000e-03f, 3.952569328e-03f, 3.984063864e-03f, 4.048583098e-03f,
    4.081632476e-03f, 4.115226213e-03f, 4.149377812e-03f, 4.184100311e-03f,
    4.291845486e-03f, 4.366812296e-03f, 4.405286163e-03f, 4.484305158e-03f,
    4.739336669e-03f, 5.025125574e-03f, 5.076142028e-03f, 5.181347020e-03f};
#endif

GQC_OZ2_HD inline int mod_at(int p) noexcept {
#if defined(__CUDA_ARCH__)
  return kDevModuli[p];
#else
  return kModuli[p];
#endif
}

GQC_OZ2_HD inline int half_mod_at(int p) noexcept {
#if defined(__CUDA_ARCH__)
  return kDevHalfMod[p];
#else
  return kHalfMod[p];
#endif
}

GQC_OZ2_HD inline std::uint32_t barrett_u32_at(int p) noexcept {
#if defined(__CUDA_ARCH__)
  return kDevBarrettU32[p];
#else
  return kBarrettU32[p];
#endif
}

GQC_OZ2_HD inline std::uint32_t pow2_32_mod_at(int p) noexcept {
#if defined(__CUDA_ARCH__)
  return kDevPow2_32Mod[p];
#else
  return kPow2_32Mod[p];
#endif
}

GQC_OZ2_HD inline float inv_mod_f32_at(int p) noexcept {
#if defined(__CUDA_ARCH__)
  return kDevInvModF32[p];
#else
  return kInvModF32[p];
#endif
}

inline const CrtTable& table_for_moduli(int s) noexcept {
  const int clamped = (s < kMinModuli) ? kMinModuli : ((s > kMaxModuli) ? kMaxModuli : s);
  return kCrtTables[clamped - kMinModuli];
}

struct U128 {
  std::uint64_t lo;
  std::uint64_t hi;
};

GQC_OZ2_HD inline std::uint64_t mul_u64_hi(std::uint64_t a, std::uint64_t b) noexcept {
#if defined(__CUDA_ARCH__)
  return __umul64hi(a, b);
#elif defined(__SIZEOF_INT128__)
  __extension__ using u128_t = unsigned __int128;
  return static_cast<std::uint64_t>((static_cast<u128_t>(a) * b) >> 64);
#else
  const std::uint64_t a0 = a & 0xFFFFFFFFULL;
  const std::uint64_t a1 = a >> 32;
  const std::uint64_t b0 = b & 0xFFFFFFFFULL;
  const std::uint64_t b1 = b >> 32;
  const std::uint64_t p00 = a0 * b0;
  const std::uint64_t p01 = a0 * b1;
  const std::uint64_t p10 = a1 * b0;
  const std::uint64_t p11 = a1 * b1;
  const std::uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
  return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

GQC_OZ2_HD inline U128 add128(U128 a, U128 b) noexcept {
  const std::uint64_t lo = a.lo + b.lo;
  const std::uint64_t carry = (lo < a.lo) ? 1ULL : 0ULL;
  return {lo, a.hi + b.hi + carry};
}

GQC_OZ2_HD inline U128 sub128(U128 a, U128 b) noexcept {
  const std::uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
  return {a.lo - b.lo, a.hi - b.hi - borrow};
}

GQC_OZ2_HD inline void mul_i32_u128_acc(U128& acc, std::int32_t r, U128 M_val) noexcept {
  if (r == 0) return;
  const bool neg = (r < 0);
  const std::uint64_t ur = neg ? static_cast<std::uint64_t>(0U - static_cast<std::uint32_t>(r))
                               : static_cast<std::uint64_t>(r);
  const U128 prod{ur * M_val.lo, mul_u64_hi(ur, M_val.lo) + ur * M_val.hi};
  acc = neg ? sub128(acc, prod) : add128(acc, prod);
}

GQC_OZ2_HD inline U128 s128_boundary_fix(U128 t, U128 M_val, U128 half_M) noexcept {
  const auto s_hi = static_cast<std::int64_t>(t.hi);
  if (s_hi >= 0) {
    if (t.hi > half_M.hi || (t.hi == half_M.hi && t.lo > half_M.lo)) {
      t = sub128(t, M_val);
    }
  } else {
    const U128 mag = sub128({0ULL, 0ULL}, t);
    if (mag.hi > half_M.hi || (mag.hi == half_M.hi && mag.lo > half_M.lo)) {
      t = add128(t, M_val);
    }
  }
  return t;
}

GQC_OZ2_HD inline double bits_to_double(std::uint64_t bits) noexcept {
#if defined(__CUDA_ARCH__)
  return __longlong_as_double(static_cast<long long>(bits));
#else
  double d = 0.0;
  std::memcpy(&d, &bits, sizeof(double));
  return d;
#endif
}

/** Exact IEEE-754 round-to-nearest-even conversion from signed 128-bit integer to binary64. */
GQC_OZ2_HD inline double s128_to_double(U128 t) noexcept {
  const bool neg = (static_cast<std::int64_t>(t.hi) < 0);
  const U128 mag = neg ? sub128({0ULL, 0ULL}, t) : t;
  double res = 0.0;
  if (mag.hi == 0ULL) {
    res = static_cast<double>(mag.lo);
  } else {
#if defined(__CUDA_ARCH__)
    const int lz = __clzll(static_cast<long long>(mag.hi));
#else
    const int lz = __builtin_clzll(mag.hi);
#endif
    const int shift = 64 - lz;  // 1..64
    std::uint64_t top64 = 0ULL;
    if (lz == 0) {
      top64 = mag.hi | ((mag.lo != 0ULL) ? 1ULL : 0ULL);
    } else {
      const std::uint64_t sticky = ((mag.lo << lz) != 0ULL) ? 1ULL : 0ULL;
      top64 = (mag.hi << lz) | (mag.lo >> shift) | sticky;
    }
    const double scale = bits_to_double(static_cast<std::uint64_t>(1023 + shift) << 52);
    res = static_cast<double>(top64) * scale;
  }
  return neg ? -res : res;
}

GQC_OZ2_HD inline std::uint32_t barrett_mod_u32(std::uint32_t x, int p) noexcept {
  if (p == 0) return x & 255U;
  const std::uint32_t m = static_cast<std::uint32_t>(mod_at(p));
  const std::uint32_t b = barrett_u32_at(p);
#if defined(__CUDA_ARCH__)
  const std::uint32_t q = __umulhi(x, b);
#else
  const std::uint32_t q = static_cast<std::uint32_t>((static_cast<std::uint64_t>(x) * b) >> 32);
#endif
  std::uint32_t rem = x - q * m;
  if (rem >= m) rem -= m;
  return rem;
}

GQC_OZ2_HD inline std::uint32_t barrett_mod_i32(std::int32_t x, int p) noexcept {
  if (p == 0) return static_cast<std::uint32_t>(x) & 255U;
  if (x >= 0) return barrett_mod_u32(static_cast<std::uint32_t>(x), p);
  const std::uint32_t m = static_cast<std::uint32_t>(mod_at(p));
  const std::uint32_t mag = 0U - static_cast<std::uint32_t>(x);
  const std::uint32_t r = barrett_mod_u32(mag, p);
  return (r == 0U) ? 0U : (m - r);
}

/** Exact zero-division unsigned modulo of a signed 64-bit integer modulo kModuli[p]. */
GQC_OZ2_HD inline std::uint32_t mod_i64_to_u32(std::int64_t q, int p) noexcept {
  if (p == 0) return static_cast<std::uint32_t>(q) & 255U;
  const bool neg = (q < 0);
  const std::uint64_t u =
      neg ? (0ULL - static_cast<std::uint64_t>(q)) : static_cast<std::uint64_t>(q);
  const std::uint32_t r_lo = barrett_mod_u32(static_cast<std::uint32_t>(u), p);
  const std::uint32_t r_hi = barrett_mod_u32(static_cast<std::uint32_t>(u >> 32), p);
  std::uint32_t r = barrett_mod_u32(r_hi * pow2_32_mod_at(p) + r_lo, p);
  const std::uint32_t m = static_cast<std::uint32_t>(mod_at(p));
  if (neg && r != 0U) r = m - r;
  return r;
}

/** Zero-division centered signed int8 residue of a 64-bit integer modulo kModuli[p]. */
GQC_OZ2_HD inline signed char centered_mod_i64(std::int64_t q, int p) noexcept {
  if (p == 0) return static_cast<signed char>(static_cast<std::uint8_t>(q & 0xFF));
  const std::uint32_t r = mod_i64_to_u32(q, p);
  const std::uint32_t m = static_cast<std::uint32_t>(mod_at(p));
  const int centered = (r > static_cast<std::uint32_t>(half_mod_at(p)))
                           ? (static_cast<int>(r) - static_cast<int>(m))
                           : static_cast<int>(r);
  return static_cast<signed char>(centered);
}

/** Exact OzII-RescaleBE ("You Only Convert Twice", arXiv:2610.05059) RNS rescale + base-extension
 *  parameter table for s = 14, 15, 16. Splits {m_0..m_{s-1}} into drop base B1 (product P < 2^62)
 *  and kept base B2 (product Q < 2^64, P*Q = M, gcd(P,Q) = 1). */
struct RescaleBeTable {
  int s;
  int s1;
  int s2;
  int b1_idx[8];
  int b2_idx[8];
  std::uint64_t P;
  std::uint64_t half_P;
  std::uint64_t Q;
  std::uint64_t half_Q;
  std::uint64_t Pp[8];
  std::uint16_t y1[8];
  std::uint16_t P_inv_b2[8];
  std::uint64_t Qq[8];
  std::uint16_t y2[8];
  int e_P;
  double P_norm_hi;
  double P_norm_lo;
  int e_P2;
  double P2_norm_hi;
  double P2_norm_lo;
  double L_x_2;
  double L_a_2;
  double L_b_2;
  double L_x_3;
  double L_c_3;
  double L_ba_3;
};

inline constexpr RescaleBeTable kRescaleBeTables[kNumTables] = {
    // s = 14: s1=7 (P ~ 2^54.59), s2=7 (Q ~ 2^55.68)
    {
        14,
        7,
        7,
        {7, 8, 9, 10, 11, 12, 13, 0},
        {0, 1, 2, 3, 4, 5, 6, 0},
        0x00604c33e3005bd3ULL,
        0x00302619f1802de9ULL,
        0x00ccaeba15332700ULL,
        0x0066575d0a999380ULL,
        {0x00006725b4e64b5dULL, 0x000069cdae92215bULL, 0x00006ba6cb54f657ULL, 0x00006c999a5fdc51ULL,
         0x00006e8c49573f8dULL, 0x000074d5c80d5901ULL, 0x00007be162e8d895ULL, 0ULL},
        {223, 6, 139, 138, 177, 185, 31, 0},
        {91, 38, 1, 116, 43, 236, 121, 0},
        {0x0000ccaeba153327ULL, 0x0000cf1c0e3ff300ULL, 0x0000d0c286b6c500ULL, 0x0000d423fe035100ULL,
         0x0000d5df52a22b00ULL, 0x0000d7a1f371fd00ULL, 0x0000d96c0ef59700ULL, 0ULL},
        {151, 248, 83, 206, 27, 199, 81, 0},
        54,
        1.50465104263406357e+00,
        -5.55111512312578270e-17,
        109,
        1.13198738004988719e+00,
        2.23361153791606259e-17,
        1.08366982197980016e+17,
        6.77293638737375100e+15,
        2.65632758297232360e+16,
        2.16733964395960032e+17,
        3.38646819368687550e+15,
        2.65632758297232360e+16,
    },
    // s = 15: s1=7 (P ~ 2^55.68), s2=8 (Q ~ 2^62.21)
    {
        15,
        7,
        8,
        {0, 1, 2, 3, 4, 5, 6, 0},
        {7, 8, 9, 10, 11, 12, 13, 14},
        0x00ccaeba15332700ULL,
        0x0066575d0a999380ULL,
        0x4a1aa3edaf46a95fULL,
        0x250d51f6d7a354afULL,
        {0x0000ccaeba153327ULL, 0x0000cf1c0e3ff300ULL, 0x0000d0c286b6c500ULL, 0x0000d423fe035100ULL,
         0x0000d5df52a22b00ULL, 0x0000d7a1f371fd00ULL, 0x0000d96c0ef59700ULL, 0ULL},
        {151, 248, 83, 206, 27, 199, 81, 0},
        {107, 10, 175, 75, 70, 12, 92, 38},
        {0x004f60043537fe91ULL, 0x00516b475673ab07ULL, 0x0052d75a786190f3ULL, 0x00539233cbc48a55ULL,
         0x005511f47023e781ULL, 0x0059e882f2457dc5ULL, 0x005f54711d2eaaa9ULL,
         0x00604c33e3005bd3ULL},
        {228, 194, 103, 177, 139, 32, 84, 155},
        55,
        1.59908224139353905e+00,
        0.00000000000000000e+00,
        111,
        1.27853200737009232e+00,
        3.05857750116786336e-17,
        1.52100307614658406e+18,
        9.50626922591615200e+16,
        5.64607493019618000e+16,
        3.04200615229316813e+18,
        4.75313461295807600e+16,
        5.64607493019618000e+16,
    },
    // s = 16: s1=8 (P ~ 2^61.90), s2=8 (Q ~ 2^63.58)
    {
        16,
        8,
        8,
        {8, 9, 10, 11, 12, 13, 14, 15},
        {0, 1, 2, 3, 4, 5, 6, 7},
        0x3bd7632c1f36eb51ULL,
        0x1debb1960f9b75a8ULL,
        0xbf171fb9cac16900ULL,
        0x5f8b8fdce560b480ULL,
        {0x0041bf9a0254d629ULL, 0x0042e59a76a255fdULL, 0x00437c7d5fff1d3bULL, 0x0044b261c6bda9cfULL,
         0x00489a8e29662ccbULL, 0x004cfb5a459fcb27ULL, 0x004dc36d619ed11dULL,
         0x004f60043537fe91ULL},
        {134, 35, 31, 134, 44, 37, 47, 174},
        {177, 217, 25, 11, 37, 11, 148, 47},
        {0x00bf171fb9cac169ULL, 0x00c15b314db3dd00ULL, 0x00c2e59bc4a1eb00ULL, 0x00c60d9a25189f00ULL,
         0x00c7ab7e25662500ULL, 0x00c95032476b3300ULL, 0x00cafbe1f747f900ULL,
         0x00ccaeba15332700ULL},
        {217, 163, 14, 36, 118, 11, 80, 107},
        61,
        1.87004240624966434e+00,
        -7.58941520739853104e-17,
        123,
        1.74852930058601719e+00,
        -1.76674691916075384e-17,
        5.76460752303423488e+18,
        4.84091845413839053e+18,
        4.22578372519626445e+18,
        5.76460752303423488e+18,
        4.84091845413839053e+18,
        4.22578372519626445e+18,
    },
};

inline const RescaleBeTable& rescale_be_table_for_moduli(int s) noexcept {
  const int clamped = (s < kMinModuli) ? kMinModuli : ((s > kMaxModuli) ? kMaxModuli : s);
  return kRescaleBeTables[clamped - kMinModuli];
}

/** Exact RNS modular rescaling + base extension (RescaleBE) for one element:
 *  Given s INT32 residue sums representing Z in (-0.49*M, 0.49*M), computes centered INT8 residues
 *  of Z' = round(Z / P) in (-0.49*Q, 0.49*Q) across ALL s moduli with zero FP64 arithmetic.
 *  Returns exact signed 64-bit Z'. */
GQC_OZ2_HD inline std::int64_t rescale_be_step(const std::int32_t* z_planes,
                                               std::size_t plane_stride, std::size_t cell,
                                               const RescaleBeTable& rtbl,
                                               signed char* out_i8) noexcept {
  // Step 1: Exact centered remainder r = Z mod_sym P in [-P/2, P/2] from B1 (int64 mod 2^64).
  std::uint64_t acc_r = 0ULL;
  float qr_sum = 0.0f;
  for (int k = 0; k < rtbl.s1; ++k) {
    const int p = rtbl.b1_idx[k];
    const std::int32_t raw = z_planes[static_cast<std::size_t>(p) * plane_stride + cell];
    const std::uint32_t rem = barrett_mod_i32(raw, p);
    const std::uint32_t u = barrett_mod_u32(rem * static_cast<std::uint32_t>(rtbl.y1[k]), p);
    const std::int32_t c = (u > static_cast<std::uint32_t>(half_mod_at(p)))
                               ? (static_cast<std::int32_t>(u) - mod_at(p))
                               : static_cast<std::int32_t>(u);
    acc_r += static_cast<std::uint64_t>(static_cast<std::int64_t>(c)) * rtbl.Pp[k];
#if defined(__CUDA_ARCH__)
    qr_sum = __fmaf_rn(static_cast<float>(c), inv_mod_f32_at(p), qr_sum);
#else
    qr_sum = std::fma(static_cast<float>(c), inv_mod_f32_at(p), qr_sum);
#endif
  }
#if defined(__CUDA_ARCH__)
  const std::int32_t qr = __float2int_rn(qr_sum);
#else
  const std::int32_t qr = static_cast<std::int32_t>(std::rintf(qr_sum));
#endif
  std::int64_t r = static_cast<std::int64_t>(
      acc_r - static_cast<std::uint64_t>(static_cast<std::int64_t>(qr)) * rtbl.P);
  const auto half_P_s = static_cast<std::int64_t>(rtbl.half_P);
  if (r > half_P_s) {
    r -= static_cast<std::int64_t>(rtbl.P);
  } else if (r < -half_P_s) {
    r += static_cast<std::int64_t>(rtbl.P);
  }

  // Step 2: Exact modular division Z' = (Z - r) * P^{-1} (mod m_q) in B2 + B2 CRT -> int64 Z'.
  std::uint64_t acc_Z = 0ULL;
  float kz_sum = 0.0f;
  for (int k = 0; k < rtbl.s2; ++k) {
    const int q = rtbl.b2_idx[k];
    const std::uint32_t m = static_cast<std::uint32_t>(mod_at(q));
    const std::int32_t raw = z_planes[static_cast<std::size_t>(q) * plane_stride + cell];
    const std::uint32_t zq_m = barrett_mod_i32(raw, q);
    const std::uint32_t r_m = mod_i64_to_u32(r, q);
    const std::uint32_t diff = (zq_m >= r_m) ? (zq_m - r_m) : (zq_m + m - r_m);
    const std::uint32_t zp_q =
        barrett_mod_u32(diff * static_cast<std::uint32_t>(rtbl.P_inv_b2[k]), q);
    const int centered_q = (zp_q > static_cast<std::uint32_t>(half_mod_at(q)))
                               ? (static_cast<int>(zp_q) - static_cast<int>(m))
                               : static_cast<int>(zp_q);
    out_i8[q] = static_cast<signed char>(centered_q);

    const std::uint32_t u = barrett_mod_u32(zp_q * static_cast<std::uint32_t>(rtbl.y2[k]), q);
    const std::int32_t c = (u > static_cast<std::uint32_t>(half_mod_at(q)))
                               ? (static_cast<std::int32_t>(u) - static_cast<std::int32_t>(m))
                               : static_cast<std::int32_t>(u);
    acc_Z += static_cast<std::uint64_t>(static_cast<std::int64_t>(c)) * rtbl.Qq[k];
#if defined(__CUDA_ARCH__)
    kz_sum = __fmaf_rn(static_cast<float>(c), inv_mod_f32_at(q), kz_sum);
#else
    kz_sum = std::fma(static_cast<float>(c), inv_mod_f32_at(q), kz_sum);
#endif
  }
#if defined(__CUDA_ARCH__)
  const std::int32_t kz = __float2int_rn(kz_sum);
#else
  const std::int32_t kz = static_cast<std::int32_t>(std::rintf(kz_sum));
#endif
  std::int64_t Z_prime = static_cast<std::int64_t>(
      acc_Z - static_cast<std::uint64_t>(static_cast<std::int64_t>(kz)) * rtbl.Q);
  const auto half_Q_s = static_cast<std::int64_t>(rtbl.half_Q);
  if (Z_prime > half_Q_s) {
    Z_prime = static_cast<std::int64_t>(static_cast<std::uint64_t>(Z_prime) - rtbl.Q);
  } else if (Z_prime < -half_Q_s) {
    Z_prime = static_cast<std::int64_t>(static_cast<std::uint64_t>(Z_prime) + rtbl.Q);
  }

  // Step 3: Exact base extension of Z' back to all moduli in B1.
  for (int k = 0; k < rtbl.s1; ++k) {
    const int p = rtbl.b1_idx[k];
    out_i8[p] = centered_mod_i64(Z_prime, p);
  }
  return Z_prime;
}

/** Admission predicate for OzII-RescaleBE chained mode-products (DLPNO r = 32..128+). */
[[nodiscard]] inline bool should_use_rescale_be(const ozaki::Config& cfg, std::size_t min_dim_arg,
                                                std::size_t max_k_arg) noexcept {
  if (!cfg.enabled) return false;
  if (cfg.crt_moduli < kMinModuli || cfg.crt_moduli > kMaxModuli) return false;
  if (min_dim_arg < 16 || max_k_arg == 0 || max_k_arg > kHardMaxKTile) return false;
  return true;
}

/** Exact signed 128-bit CRT reconstruction from s int32 residue sums using FP32 quotient. */
GQC_OZ2_HD inline U128 crt_reconstruct_i128_with_table(const std::int32_t* residues,
                                                       const CrtTable& tbl) noexcept {
  U128 acc{0ULL, 0ULL};
  float q_sum = 0.0f;
  for (int p = 0; p < tbl.s; ++p) {
    const std::uint32_t rem = barrett_mod_i32(residues[p], p);
    const std::uint32_t u = barrett_mod_u32(rem * static_cast<std::uint32_t>(tbl.yp[p]), p);
    const std::int32_t r = (u > static_cast<std::uint32_t>(half_mod_at(p)))
                               ? (static_cast<std::int32_t>(u) - mod_at(p))
                               : static_cast<std::int32_t>(u);
    mul_i32_u128_acc(acc, r, {tbl.Mp_lo[p], tbl.Mp_hi[p]});
#if defined(__CUDA_ARCH__)
    q_sum = __fmaf_rn(static_cast<float>(r), inv_mod_f32_at(p), q_sum);
#else
    q_sum = std::fma(static_cast<float>(r), inv_mod_f32_at(p), q_sum);
#endif
  }
#if defined(__CUDA_ARCH__)
  const std::int32_t q = __float2int_rn(q_sum);
#else
  const std::int32_t q = static_cast<std::int32_t>(std::rintf(q_sum));
#endif
  mul_i32_u128_acc(acc, -q, {tbl.M_lo, tbl.M_hi});
  return s128_boundary_fix(acc, {tbl.M_lo, tbl.M_hi}, {tbl.half_M_lo, tbl.half_M_hi});
}

inline U128 crt_reconstruct_i128(const std::int32_t* residues, int s) noexcept {
  return crt_reconstruct_i128_with_table(residues, table_for_moduli(s));
}

inline double crt_reconstruct_f64(const std::int32_t* residues, int s) noexcept {
  return s128_to_double(crt_reconstruct_i128(residues, s));
}

/** Exact host-CPU reference simulator of Ozaki-II CRT FP64 GEMM (row-major).
 *  Sets `fell_back_out` if any input contains NaN/Inf or extreme exponent (`|e| > 900`),
 *  executing exact FP64 fallback in that case to match the GPU transparent-fallback contract. */
inline void cpu_ozaki_ii_gemm_rm(std::size_t m, std::size_t n, std::size_t k, double alpha,
                                 const double* a, std::size_t lda, const double* b, std::size_t ldb,
                                 double beta, double* c, std::size_t ldc, int num_moduli = 15,
                                 std::size_t max_k_tile = kHardMaxKTile,
                                 bool* fell_back_out = nullptr,
                                 bool* int32_overflow_out = nullptr) {
  if (fell_back_out) *fell_back_out = false;
  if (int32_overflow_out) *int32_overflow_out = false;
  if (m == 0 || n == 0 || k == 0) return;

  const auto run_fp64_fallback = [&]() {
    if (fell_back_out) *fell_back_out = true;
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        double sum = 0.0;
        for (std::size_t p = 0; p < k; ++p) {
          sum = std::fma(a[i * lda + p], b[p * ldb + j], sum);
        }
        double& out = c[i * ldc + j];
        out = (beta == 0.0) ? (alpha * sum) : std::fma(alpha, sum, beta * out);
      }
    }
  };

  if (!std::isfinite(alpha) || !std::isfinite(beta) || alpha == 0.0 || num_moduli < kMinModuli ||
      num_moduli > kMaxModuli) {
    run_fp64_fallback();
    return;
  }

  // Pre-scan for NaN/Inf/extreme exponents matching GPU anomaly detector.
  for (std::size_t i = 0; i < m; ++i) {
    double row_max = 0.0;
    for (std::size_t p = 0; p < k; ++p) {
      const double v = a[i * lda + p];
      if (!std::isfinite(v)) {
        run_fp64_fallback();
        return;
      }
      row_max = std::max(row_max, std::abs(v));
    }
    if (row_max > 0.0) {
      int fe = 0;
      (void)std::frexp(row_max, &fe);
      const int e = fe - 1;
      if (e > kExtremeExpLimit || e < -kExtremeExpLimit) {
        run_fp64_fallback();
        return;
      }
    }
  }
  for (std::size_t j = 0; j < n; ++j) {
    double col_max = 0.0;
    for (std::size_t p = 0; p < k; ++p) {
      const double v = b[p * ldb + j];
      if (!std::isfinite(v)) {
        run_fp64_fallback();
        return;
      }
      col_max = std::max(col_max, std::abs(v));
    }
    if (col_max > 0.0) {
      int fe = 0;
      (void)std::frexp(col_max, &fe);
      const int e = fe - 1;
      if (e > kExtremeExpLimit || e < -kExtremeExpLimit) {
        run_fp64_fallback();
        return;
      }
    }
  }

  const CrtTable& tbl = table_for_moduli(num_moduli);
  const int s = tbl.s;
  const std::size_t kt = std::min<std::size_t>(std::max<std::size_t>(max_k_tile, 1), kHardMaxKTile);

  std::vector<int> mu_a(m, 0);
  std::vector<int> mu_b(n, 0);
  std::vector<bool> zero_a(m, false);
  std::vector<bool> zero_b(n, false);
  std::vector<signed char> a_rns(static_cast<std::size_t>(s) * m * std::min(k, kt));
  std::vector<signed char> b_rns(static_cast<std::size_t>(s) * n * std::min(k, kt));

  for (std::size_t k0 = 0; k0 < k; k0 += kt) {
    const std::size_t kl = std::min(kt, k - k0);
    const double half_sqrt_k = 0.5 * std::sqrt(static_cast<double>(kl));
    const double l_budget = tbl.L_gemm - half_sqrt_k;

    for (std::size_t i = 0; i < m; ++i) {
      double mabs = 0.0;
      for (std::size_t kk = 0; kk < kl; ++kk) {
        if (!generativeqc::core::update_finite_max_abs(mabs, a[i * lda + k0 + kk])) {
          run_fp64_fallback();
          return;
        }
      }
      if (mabs == 0.0) {
        zero_a[i] = true;
        mu_a[i] = 0;
        for (int p = 0; p < s; ++p) {
          std::fill_n(&a_rns[(static_cast<std::size_t>(p) * m + i) * kl], kl,
                      static_cast<signed char>(0));
        }
        continue;
      }
      zero_a[i] = false;
      int fe = 0;
      (void)std::frexp(mabs, &fe);
      const int e = fe - 1;
      double sum_sq = 0.0;
      for (std::size_t kk = 0; kk < kl; ++kk) {
        const double u = std::ldexp(a[i * lda + k0 + kk], -e);
        sum_sq = std::fma(u, u, sum_sq);
      }
      const double norm_s = std::sqrt(sum_sq);
      const int phi = static_cast<int>(std::floor(std::log2(l_budget / norm_s)));
      mu_a[i] = phi - e;
      for (std::size_t kk = 0; kk < kl; ++kk) {
        const double scaled = std::ldexp(std::ldexp(a[i * lda + k0 + kk], -e), phi);
        const std::int64_t q = static_cast<std::int64_t>(std::llrint(scaled));
        for (int p = 0; p < s; ++p) {
          a_rns[(static_cast<std::size_t>(p) * m + i) * kl + kk] = centered_mod_i64(q, p);
        }
      }
    }

    for (std::size_t j = 0; j < n; ++j) {
      double mabs = 0.0;
      for (std::size_t kk = 0; kk < kl; ++kk) {
        if (!generativeqc::core::update_finite_max_abs(mabs, b[(k0 + kk) * ldb + j])) {
          run_fp64_fallback();
          return;
        }
      }
      if (mabs == 0.0) {
        zero_b[j] = true;
        mu_b[j] = 0;
        for (int p = 0; p < s; ++p) {
          std::fill_n(&b_rns[(static_cast<std::size_t>(p) * n + j) * kl], kl,
                      static_cast<signed char>(0));
        }
        continue;
      }
      zero_b[j] = false;
      int fe = 0;
      (void)std::frexp(mabs, &fe);
      const int e = fe - 1;
      double sum_sq = 0.0;
      for (std::size_t kk = 0; kk < kl; ++kk) {
        const double u = std::ldexp(b[(k0 + kk) * ldb + j], -e);
        sum_sq = std::fma(u, u, sum_sq);
      }
      const double norm_s = std::sqrt(sum_sq);
      const int phi = static_cast<int>(std::floor(std::log2(l_budget / norm_s)));
      mu_b[j] = phi - e;
      for (std::size_t kk = 0; kk < kl; ++kk) {
        const double scaled = std::ldexp(std::ldexp(b[(k0 + kk) * ldb + j], -e), phi);
        const std::int64_t q = static_cast<std::int64_t>(std::llrint(scaled));
        for (int p = 0; p < s; ++p) {
          b_rns[(static_cast<std::size_t>(p) * n + j) * kl + kk] = centered_mod_i64(q, p);
        }
      }
    }

    const bool first_k = (k0 == 0);
    std::int32_t res_buf[kMaxModuli];
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t j = 0; j < n; ++j) {
        double term = 0.0;
        if (!zero_a[i] && !zero_b[j]) {
          for (int p = 0; p < s; ++p) {
            const signed char* ap = &a_rns[(static_cast<std::size_t>(p) * m + i) * kl];
            const signed char* bp = &b_rns[(static_cast<std::size_t>(p) * n + j) * kl];
            std::int64_t acc64 = 0;
            for (std::size_t kk = 0; kk < kl; ++kk) {
              acc64 += static_cast<std::int64_t>(ap[kk]) * static_cast<std::int64_t>(bp[kk]);
            }
            if (acc64 > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max()) ||
                acc64 < static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min())) {
              if (int32_overflow_out) *int32_overflow_out = true;
            }
            res_buf[p] = static_cast<std::int32_t>(acc64);
          }
          const double c_int = crt_reconstruct_f64(res_buf, s);
          if (c_int != 0.0) term = std::ldexp(c_int, -(mu_a[i] + mu_b[j]));
        }
        double& out = c[i * ldc + j];
        if (first_k) {
          out = (beta == 0.0) ? (alpha * term) : std::fma(alpha, term, beta * out);
        } else {
          out = std::fma(alpha, term, out);
        }
      }
    }
  }
}

/** Exact host-CPU reference simulator for OzII-RescaleBE 2-mode product:
 *  `Y[m1, m2] = alpha * (A[m1, k1] * X[k1, k2] * B[m2, k2]^T) + beta * Y[m1, m2]`.
 *  Encodes inputs ONCE -> RNS Leg 1 -> exact RescaleBE (no FP64!) -> RNS Leg 2 -> single CRT
 * decode. */
inline void cpu_mode2_rescalebe_rm(std::size_t m1, std::size_t m2, std::size_t k1, std::size_t k2,
                                   double alpha, const double* a, std::size_t lda, const double* x,
                                   std::size_t ldx, const double* b, std::size_t ldb, double beta,
                                   double* y, std::size_t ldy, int num_moduli = 15,
                                   bool* fell_back_out = nullptr) {
  if (fell_back_out) *fell_back_out = false;
  if (m1 == 0 || m2 == 0 || k1 == 0 || k2 == 0) return;

  const auto run_fp64 = [&]() {
    if (fell_back_out) *fell_back_out = true;
    std::vector<double> z(m1 * k2, 0.0);
    for (std::size_t i = 0; i < m1; ++i) {
      for (std::size_t j = 0; j < k2; ++j) {
        double s = 0.0;
        for (std::size_t p = 0; p < k1; ++p) s = std::fma(a[i * lda + p], x[p * ldx + j], s);
        z[i * k2 + j] = s;
      }
    }
    for (std::size_t i = 0; i < m1; ++i) {
      for (std::size_t j = 0; j < m2; ++j) {
        double s = 0.0;
        for (std::size_t p = 0; p < k2; ++p) s = std::fma(z[i * k2 + p], b[j * ldb + p], s);
        double& out = y[i * ldy + j];
        out = (beta == 0.0) ? (alpha * s) : std::fma(alpha, s, beta * out);
      }
    }
  };

  if (!std::isfinite(alpha) || !std::isfinite(beta) || alpha == 0.0 || num_moduli < kMinModuli ||
      num_moduli > kMaxModuli || k1 > kHardMaxKTile || k2 > kHardMaxKTile) {
    run_fp64();
    return;
  }

  const auto scan_rows = [&](const double* mat, std::size_t rows, std::size_t cols,
                             std::size_t ld) -> bool {
    for (std::size_t r = 0; r < rows; ++r) {
      double mx = 0.0;
      for (std::size_t c = 0; c < cols; ++c) {
        const double v = mat[r * ld + c];
        if (!std::isfinite(v)) return false;
        mx = std::max(mx, std::abs(v));
      }
      if (mx > 0.0) {
        int fe = 0;
        (void)std::frexp(mx, &fe);
        if (fe - 1 > kExtremeExpLimit || fe - 1 < -kExtremeExpLimit) return false;
      }
    }
    return true;
  };
  if (!scan_rows(a, m1, k1, lda) || !scan_rows(x, k1, k2, ldx) || !scan_rows(b, m2, k2, ldb)) {
    run_fp64();
    return;
  }

  const CrtTable& tbl = table_for_moduli(num_moduli);
  const RescaleBeTable& rtbl = rescale_be_table_for_moduli(num_moduli);
  const int s = tbl.s;

  const auto encode_rows = [&](const double* mat, std::size_t rows, std::size_t cols,
                               std::size_t ld, double L_lim, std::vector<signed char>& dst,
                               std::vector<int>& mu, std::vector<bool>& zero) -> bool {
    dst.assign(static_cast<std::size_t>(s) * rows * cols, 0);
    mu.assign(rows, 0);
    zero.assign(rows, false);
    const double l_budget = L_lim - 0.5 * std::sqrt(static_cast<double>(cols));
    for (std::size_t r = 0; r < rows; ++r) {
      double mx = 0.0;
      for (std::size_t c = 0; c < cols; ++c) {
        if (!generativeqc::core::update_finite_max_abs(mx, mat[r * ld + c])) {
          return false;
        }
      }
      if (mx == 0.0) {
        zero[r] = true;
        continue;
      }
      int fe = 0;
      (void)std::frexp(mx, &fe);
      const int e = fe - 1;
      double sq = 0.0;
      for (std::size_t c = 0; c < cols; ++c) {
        const double u = std::ldexp(mat[r * ld + c], -e);
        sq = std::fma(u, u, sq);
      }
      const int phi = static_cast<int>(std::floor(std::log2(l_budget / std::sqrt(sq))));
      mu[r] = phi - e;
      for (std::size_t c = 0; c < cols; ++c) {
        const std::int64_t q = static_cast<std::int64_t>(
            std::llrint(std::ldexp(std::ldexp(mat[r * ld + c], -e), phi)));
        for (int p = 0; p < s; ++p) {
          dst[(static_cast<std::size_t>(p) * rows + r) * cols + c] = centered_mod_i64(q, p);
        }
      }
    }
    return true;
  };

  std::vector<signed char> a_rns, b_rns;
  std::vector<int> mu_a, mu_b;
  std::vector<bool> zero_a, zero_b;
  if (!encode_rows(a, m1, k1, lda, rtbl.L_a_2, a_rns, mu_a, zero_a) ||
      !encode_rows(b, m2, k2, ldb, rtbl.L_b_2, b_rns, mu_b, zero_b)) {
    run_fp64();
    return;
  }

  // Encode X with scalar Frobenius norm scale.
  std::vector<signed char> x_rns(static_cast<std::size_t>(s) * k1 * k2, 0);
  int mu_x = 0;
  bool zero_x = false;
  {
    double mx = 0.0;
    for (std::size_t r = 0; r < k1; ++r) {
      for (std::size_t c = 0; c < k2; ++c) {
        if (!generativeqc::core::update_finite_max_abs(mx, x[r * ldx + c])) {
          run_fp64();
          return;
        }
      }
    }
    if (mx == 0.0) {
      zero_x = true;
    } else {
      int fe = 0;
      (void)std::frexp(mx, &fe);
      const int e = fe - 1;
      double sq = 0.0;
      for (std::size_t r = 0; r < k1; ++r)
        for (std::size_t c = 0; c < k2; ++c) {
          const double u = std::ldexp(x[r * ldx + c], -e);
          sq = std::fma(u, u, sq);
        }
      const double l_budget = rtbl.L_x_2 - 0.5 * std::sqrt(static_cast<double>(k1 * k2));
      const int phi = static_cast<int>(std::floor(std::log2(l_budget / std::sqrt(sq))));
      mu_x = phi - e;
      for (std::size_t r = 0; r < k1; ++r)
        for (std::size_t c = 0; c < k2; ++c) {
          const std::int64_t q = static_cast<std::int64_t>(
              std::llrint(std::ldexp(std::ldexp(x[r * ldx + c], -e), phi)));
          for (int p = 0; p < s; ++p) {
            x_rns[(static_cast<std::size_t>(p) * k1 + r) * k2 + c] = centered_mod_i64(q, p);
          }
        }
    }
  }

  // Leg 1 in RNS + RescaleBE (staying 100% in INT8 residues!).
  std::vector<signed char> z_rns(static_cast<std::size_t>(s) * m1 * k2, 0);
  if (!zero_x) {
    std::int32_t z_res[kMaxModuli];
    signed char out_i8[kMaxModuli];
    for (std::size_t i = 0; i < m1; ++i) {
      if (zero_a[i]) continue;
      for (std::size_t j = 0; j < k2; ++j) {
        for (int p = 0; p < s; ++p) {
          std::int32_t acc = 0;
          for (std::size_t kk = 0; kk < k1; ++kk) {
            acc +=
                static_cast<std::int32_t>(a_rns[(static_cast<std::size_t>(p) * m1 + i) * k1 + kk]) *
                static_cast<std::int32_t>(x_rns[(static_cast<std::size_t>(p) * k1 + kk) * k2 + j]);
          }
          z_res[p] = acc;
        }
        (void)rescale_be_step(z_res, 1, 0, rtbl, out_i8);
        for (int p = 0; p < s; ++p) {
          z_rns[(static_cast<std::size_t>(p) * m1 + i) * k2 + j] = out_i8[p];
        }
      }
    }
  }

  // Leg 2 in RNS + single final CRT decode.
  std::int32_t y_res[kMaxModuli];
  for (std::size_t i = 0; i < m1; ++i) {
    for (std::size_t j = 0; j < m2; ++j) {
      double term = 0.0;
      if (!zero_x && !zero_a[i] && !zero_b[j]) {
        for (int p = 0; p < s; ++p) {
          std::int32_t acc = 0;
          for (std::size_t kk = 0; kk < k2; ++kk) {
            acc +=
                static_cast<std::int32_t>(z_rns[(static_cast<std::size_t>(p) * m1 + i) * k2 + kk]) *
                static_cast<std::int32_t>(b_rns[(static_cast<std::size_t>(p) * m2 + j) * k2 + kk]);
          }
          y_res[p] = acc;
        }
        const double c_int = crt_reconstruct_f64(y_res, s);
        if (c_int != 0.0) {
          const double scaled_p = std::fma(c_int, rtbl.P_norm_lo, c_int * rtbl.P_norm_hi);
          term = std::ldexp(scaled_p, rtbl.e_P - mu_a[i] - mu_b[j] - mu_x);
        }
      }
      double& out = y[i * ldy + j];
      out = (beta == 0.0) ? (alpha * term) : std::fma(alpha, term, beta * out);
    }
  }
}

/** Exact host-CPU reference simulator for OzII-RescaleBE 3-mode Tucker product:
 *  `Y[m1, m2, m3] = alpha * (X[k1, k2, k3] x1 A[m1, k1] x2 B[m2, k2] x3 C[m3, k3]) + beta * Y`.
 *  Encodes inputs ONCE -> 3 INT8 RNS contractions with 2 RescaleBE steps -> single CRT decode. */
inline void cpu_mode3_rescalebe_rm(std::size_t m1, std::size_t m2, std::size_t m3, std::size_t k1,
                                   std::size_t k2, std::size_t k3, double alpha, const double* x,
                                   const double* a, std::size_t lda, const double* b,
                                   std::size_t ldb, const double* c, std::size_t ldc, double beta,
                                   double* y, int num_moduli = 15, bool* fell_back_out = nullptr) {
  if (fell_back_out) *fell_back_out = false;
  if (m1 == 0 || m2 == 0 || m3 == 0 || k1 == 0 || k2 == 0 || k3 == 0) return;

  const auto run_fp64 = [&]() {
    if (fell_back_out) *fell_back_out = true;
    std::vector<double> z1(k1 * k2 * m3, 0.0);
    for (std::size_t j1 = 0; j1 < k1; ++j1)
      for (std::size_t j2 = 0; j2 < k2; ++j2)
        for (std::size_t i3 = 0; i3 < m3; ++i3) {
          double s = 0.0;
          for (std::size_t j3 = 0; j3 < k3; ++j3)
            s = std::fma(x[(j1 * k2 + j2) * k3 + j3], c[i3 * ldc + j3], s);
          z1[(j1 * k2 + j2) * m3 + i3] = s;
        }
    std::vector<double> z2(k1 * m2 * m3, 0.0);
    for (std::size_t j1 = 0; j1 < k1; ++j1)
      for (std::size_t i2 = 0; i2 < m2; ++i2)
        for (std::size_t i3 = 0; i3 < m3; ++i3) {
          double s = 0.0;
          for (std::size_t j2 = 0; j2 < k2; ++j2)
            s = std::fma(b[i2 * ldb + j2], z1[(j1 * k2 + j2) * m3 + i3], s);
          z2[(j1 * m2 + i2) * m3 + i3] = s;
        }
    for (std::size_t i1 = 0; i1 < m1; ++i1)
      for (std::size_t i2 = 0; i2 < m2; ++i2)
        for (std::size_t i3 = 0; i3 < m3; ++i3) {
          double s = 0.0;
          for (std::size_t j1 = 0; j1 < k1; ++j1)
            s = std::fma(a[i1 * lda + j1], z2[(j1 * m2 + i2) * m3 + i3], s);
          double& out = y[(i1 * m2 + i2) * m3 + i3];
          out = (beta == 0.0) ? (alpha * s) : std::fma(alpha, s, beta * out);
        }
  };

  if (!std::isfinite(alpha) || !std::isfinite(beta) || alpha == 0.0 || num_moduli < kMinModuli ||
      num_moduli > kMaxModuli || k1 > kHardMaxKTile || k2 > kHardMaxKTile || k3 > kHardMaxKTile) {
    run_fp64();
    return;
  }

  const auto scan_rows = [&](const double* mat, std::size_t rows, std::size_t cols,
                             std::size_t ld) -> bool {
    for (std::size_t r = 0; r < rows; ++r) {
      double mx = 0.0;
      for (std::size_t col = 0; col < cols; ++col) {
        const double v = mat[r * ld + col];
        if (!std::isfinite(v)) return false;
        mx = std::max(mx, std::abs(v));
      }
      if (mx > 0.0) {
        int fe = 0;
        (void)std::frexp(mx, &fe);
        if (fe - 1 > kExtremeExpLimit || fe - 1 < -kExtremeExpLimit) return false;
      }
    }
    return true;
  };
  if (!scan_rows(x, k1 * k2, k3, k3) || !scan_rows(a, m1, k1, lda) || !scan_rows(b, m2, k2, ldb) ||
      !scan_rows(c, m3, k3, ldc)) {
    run_fp64();
    return;
  }

  const CrtTable& tbl = table_for_moduli(num_moduli);
  const RescaleBeTable& rtbl = rescale_be_table_for_moduli(num_moduli);
  const int s = tbl.s;

  const auto encode_rows = [&](const double* mat, std::size_t rows, std::size_t cols,
                               std::size_t ld, double L_lim, std::vector<signed char>& dst,
                               std::vector<int>& mu, std::vector<bool>& zero) -> bool {
    dst.assign(static_cast<std::size_t>(s) * rows * cols, 0);
    mu.assign(rows, 0);
    zero.assign(rows, false);
    const double l_budget = L_lim - 0.5 * std::sqrt(static_cast<double>(cols));
    for (std::size_t r = 0; r < rows; ++r) {
      double mx = 0.0;
      for (std::size_t col = 0; col < cols; ++col) {
        if (!generativeqc::core::update_finite_max_abs(mx, mat[r * ld + col])) {
          return false;
        }
      }
      if (mx == 0.0) {
        zero[r] = true;
        continue;
      }
      int fe = 0;
      (void)std::frexp(mx, &fe);
      const int e = fe - 1;
      double sq = 0.0;
      for (std::size_t col = 0; col < cols; ++col) {
        const double u = std::ldexp(mat[r * ld + col], -e);
        sq = std::fma(u, u, sq);
      }
      const int phi = static_cast<int>(std::floor(std::log2(l_budget / std::sqrt(sq))));
      mu[r] = phi - e;
      for (std::size_t col = 0; col < cols; ++col) {
        const std::int64_t q = static_cast<std::int64_t>(
            std::llrint(std::ldexp(std::ldexp(mat[r * ld + col], -e), phi)));
        for (int p = 0; p < s; ++p) {
          dst[(static_cast<std::size_t>(p) * rows + r) * cols + col] = centered_mod_i64(q, p);
        }
      }
    }
    return true;
  };

  std::vector<signed char> a_rns, b_rns, c_rns;
  std::vector<int> mu_a, mu_b, mu_c;
  std::vector<bool> zero_a, zero_b, zero_c;
  if (!encode_rows(c, m3, k3, ldc, rtbl.L_c_3, c_rns, mu_c, zero_c) ||
      !encode_rows(b, m2, k2, ldb, rtbl.L_ba_3, b_rns, mu_b, zero_b) ||
      !encode_rows(a, m1, k1, lda, rtbl.L_ba_3, a_rns, mu_a, zero_a)) {
    run_fp64();
    return;
  }

  const std::size_t n_x = k1 * k2 * k3;
  std::vector<signed char> x_rns(static_cast<std::size_t>(s) * n_x, 0);
  int mu_x = 0;
  bool zero_x = false;
  {
    double mx = 0.0;
    for (std::size_t idx = 0; idx < n_x; ++idx) {
      if (!generativeqc::core::update_finite_max_abs(mx, x[idx])) {
        run_fp64();
        return;
      }
    }
    if (mx == 0.0) {
      zero_x = true;
    } else {
      int fe = 0;
      (void)std::frexp(mx, &fe);
      const int e = fe - 1;
      double sq = 0.0;
      for (std::size_t idx = 0; idx < n_x; ++idx) {
        const double u = std::ldexp(x[idx], -e);
        sq = std::fma(u, u, sq);
      }
      const double l_budget = rtbl.L_x_3 - 0.5 * std::sqrt(static_cast<double>(n_x));
      const int phi = static_cast<int>(std::floor(std::log2(l_budget / std::sqrt(sq))));
      mu_x = phi - e;
      for (std::size_t idx = 0; idx < n_x; ++idx) {
        const std::int64_t q =
            static_cast<std::int64_t>(std::llrint(std::ldexp(std::ldexp(x[idx], -e), phi)));
        for (int p = 0; p < s; ++p)
          x_rns[static_cast<std::size_t>(p) * n_x + idx] = centered_mod_i64(q, p);
      }
    }
  }

  // Leg 1 (Mode 3): Z1[k1, k2, m3] -> RescaleBE #1 -> Z1_rns[s, k1, m3, k2]
  std::vector<signed char> z1_rns(static_cast<std::size_t>(s) * k1 * m3 * k2, 0);
  if (!zero_x) {
    std::int32_t res[kMaxModuli];
    signed char out_i8[kMaxModuli];
    for (std::size_t j1 = 0; j1 < k1; ++j1)
      for (std::size_t j2 = 0; j2 < k2; ++j2)
        for (std::size_t i3 = 0; i3 < m3; ++i3) {
          if (zero_c[i3]) continue;
          for (int p = 0; p < s; ++p) {
            std::int32_t acc = 0;
            for (std::size_t j3 = 0; j3 < k3; ++j3) {
              acc += static_cast<std::int32_t>(
                         x_rns[static_cast<std::size_t>(p) * n_x + (j1 * k2 + j2) * k3 + j3]) *
                     static_cast<std::int32_t>(
                         c_rns[(static_cast<std::size_t>(p) * m3 + i3) * k3 + j3]);
            }
            res[p] = acc;
          }
          (void)rescale_be_step(res, 1, 0, rtbl, out_i8);
          for (int p = 0; p < s; ++p) {
            z1_rns[(static_cast<std::size_t>(p) * k1 * m3 + j1 * m3 + i3) * k2 + j2] = out_i8[p];
          }
        }
  }

  // Leg 2 (Mode 2): Z2[k1, m3, m2] -> RescaleBE #2 -> Z2_rns[s, m2, m3, k1]
  std::vector<signed char> z2_rns(static_cast<std::size_t>(s) * m2 * m3 * k1, 0);
  if (!zero_x) {
    std::int32_t res[kMaxModuli];
    signed char out_i8[kMaxModuli];
    for (std::size_t j1 = 0; j1 < k1; ++j1)
      for (std::size_t i3 = 0; i3 < m3; ++i3) {
        if (zero_c[i3]) continue;
        for (std::size_t i2 = 0; i2 < m2; ++i2) {
          if (zero_b[i2]) continue;
          for (int p = 0; p < s; ++p) {
            std::int32_t acc = 0;
            for (std::size_t j2 = 0; j2 < k2; ++j2) {
              acc += static_cast<std::int32_t>(
                         z1_rns[(static_cast<std::size_t>(p) * k1 * m3 + j1 * m3 + i3) * k2 + j2]) *
                     static_cast<std::int32_t>(
                         b_rns[(static_cast<std::size_t>(p) * m2 + i2) * k2 + j2]);
            }
            res[p] = acc;
          }
          (void)rescale_be_step(res, 1, 0, rtbl, out_i8);
          for (int p = 0; p < s; ++p) {
            z2_rns[(static_cast<std::size_t>(p) * m2 * m3 + i2 * m3 + i3) * k1 + j1] = out_i8[p];
          }
        }
      }
  }

  // Leg 3 (Mode 1) + single final CRT decode -> Y[m1, m2, m3]
  std::int32_t y_res[kMaxModuli];
  for (std::size_t i1 = 0; i1 < m1; ++i1)
    for (std::size_t i2 = 0; i2 < m2; ++i2)
      for (std::size_t i3 = 0; i3 < m3; ++i3) {
        double term = 0.0;
        if (!zero_x && !zero_a[i1] && !zero_b[i2] && !zero_c[i3]) {
          for (int p = 0; p < s; ++p) {
            std::int32_t acc = 0;
            for (std::size_t j1 = 0; j1 < k1; ++j1) {
              acc += static_cast<std::int32_t>(
                         a_rns[(static_cast<std::size_t>(p) * m1 + i1) * k1 + j1]) *
                     static_cast<std::int32_t>(
                         z2_rns[(static_cast<std::size_t>(p) * m2 * m3 + i2 * m3 + i3) * k1 + j1]);
            }
            y_res[p] = acc;
          }
          const double c_int = crt_reconstruct_f64(y_res, s);
          if (c_int != 0.0) {
            const double scaled_p2 = std::fma(c_int, rtbl.P2_norm_lo, c_int * rtbl.P2_norm_hi);
            term = std::ldexp(scaled_p2, rtbl.e_P2 - mu_a[i1] - mu_b[i2] - mu_c[i3] - mu_x);
          }
        }
        double& out = y[(i1 * m2 + i2) * m3 + i3];
        out = (beta == 0.0) ? (alpha * term) : std::fma(alpha, term, beta * out);
      }
}

// ============================================================================
// Mode 2 (32-bit fixed-mantissa Ozaki-II CRT: s = 6, 7, 8; M < 2^64)
// ============================================================================

inline constexpr int kMinF32Moduli = 6;
inline constexpr int kMaxF32Moduli = 8;
inline constexpr int kNumF32Tables = kMaxF32Moduli - kMinF32Moduli + 1;
inline constexpr int kExtremeF32ExpLimit = 110;

struct CrtTableU64 {
  int s;
  std::uint64_t M;
  std::uint64_t half_M;
  std::uint64_t Mp[kMaxF32Moduli];
  std::uint16_t yp[kMaxF32Moduli];
  double L_gemm;
};

/** Exact compile-time 64-bit CRT tables for s = 6 (47.76b), 7 (55.68b), 8 (63.58b). */
inline constexpr CrtTableU64 kCrtTablesU64[kNumF32Tables] = {
    // s = 6: log2(M) = 47.76 bits, L = 2^23.37
    {
        6,
        0x0000d96c0ef59700ULL,
        0x00006cb6077acb80ULL,
        {0x000000d96c0ef597ULL, 0x000000dc000f2300ULL, 0x000000ddc0d31500ULL, 0x000000e158286100ULL,
         0x000000e32f14db00ULL, 0x000000e50dc1cd00ULL, 0ULL, 0ULL},
        {39, 60, 174, 246, 137, 88, 0, 0},
        1.08230533597948402e+07,
    },
    // s = 7: log2(M) = 55.68 bits, L = 2^27.32 (+3.3 guard bits over IEEE FP32)
    {
        7,
        0x00ccaeba15332700ULL,
        0x0066575d0a999380ULL,
        {0x0000ccaeba153327ULL, 0x0000cf1c0e3ff300ULL, 0x0000d0c286b6c500ULL, 0x0000d423fe035100ULL,
         0x0000d5df52a22b00ULL, 0x0000d7a1f371fd00ULL, 0x0000d96c0ef59700ULL, 0ULL},
        {151, 248, 83, 206, 27, 199, 81, 0},
        1.68018971104399115e+08,
    },
    // s = 8: log2(M) = 63.58 bits, L = 2^31.27 (+7.3 guard bits over IEEE FP32)
    {
        8,
        0xbf171fb9cac16900ULL,
        0x5f8b8fdce560b480ULL,
        {0x00bf171fb9cac169ULL, 0x00c15b314db3dd00ULL, 0x00c2e59bc4a1eb00ULL, 0x00c60d9a25189f00ULL,
         0x00c7ab7e25662500ULL, 0x00c95032476b3300ULL, 0x00cafbe1f747f900ULL,
         0x00ccaeba15332700ULL},
        {217, 163, 14, 36, 118, 11, 80, 107},
        2.59751025822506332e+09,
    },
};

inline const CrtTableU64& table_for_f32_moduli(int s) noexcept {
  const int clamped =
      (s < kMinF32Moduli) ? kMinF32Moduli : ((s > kMaxF32Moduli) ? kMaxF32Moduli : s);
  return kCrtTablesU64[clamped - kMinF32Moduli];
}

/** Exact signed 64-bit CRT reconstruction for s = 6..8 (zero 128-bit arithmetic). */
GQC_OZ2_HD inline std::int64_t crt_reconstruct_i64_with_table(const std::int32_t* residues,
                                                              const CrtTableU64& tbl) noexcept {
  std::uint64_t acc = 0ULL;
  float q_sum = 0.0f;
  for (int p = 0; p < tbl.s; ++p) {
    const std::uint32_t rem = barrett_mod_i32(residues[p], p);
    const std::uint32_t u = barrett_mod_u32(rem * static_cast<std::uint32_t>(tbl.yp[p]), p);
    const std::int32_t r = (u > static_cast<std::uint32_t>(half_mod_at(p)))
                               ? (static_cast<std::int32_t>(u) - mod_at(p))
                               : static_cast<std::int32_t>(u);
    acc += static_cast<std::uint64_t>(static_cast<std::int64_t>(r)) * tbl.Mp[p];
#if defined(__CUDA_ARCH__)
    q_sum = __fmaf_rn(static_cast<float>(r), inv_mod_f32_at(p), q_sum);
#else
    q_sum = std::fma(static_cast<float>(r), inv_mod_f32_at(p), q_sum);
#endif
  }
#if defined(__CUDA_ARCH__)
  const std::int32_t q = __float2int_rn(q_sum);
#else
  const std::int32_t q = static_cast<std::int32_t>(std::rintf(q_sum));
#endif
  std::int64_t t = static_cast<std::int64_t>(
      acc - static_cast<std::uint64_t>(static_cast<std::int64_t>(q)) * tbl.M);
  const auto half_M_s = static_cast<std::int64_t>(tbl.half_M);
  if (t > half_M_s) {
    t = static_cast<std::int64_t>(static_cast<std::uint64_t>(t) - tbl.M);
  } else if (t < -half_M_s) {
    t = static_cast<std::int64_t>(static_cast<std::uint64_t>(t) + tbl.M);
  }
  return t;
}

/** Exact host-CPU reference simulator of Mode-2 32-bit fixed-mantissa Ozaki-II SGEMM (s = 6..8). */
inline void cpu_ozaki_ii_sgemm_rm(std::size_t m, std::size_t n, std::size_t k, float alpha,
                                  const float* a, std::size_t lda, const float* b, std::size_t ldb,
                                  float beta, float* c, std::size_t ldc, int num_moduli = 8,
                                  bool* fell_back_out = nullptr) {
  if (fell_back_out) *fell_back_out = false;
  if (m == 0 || n == 0 || k == 0) return;
  const auto run_f32_fb = [&]() {
    if (fell_back_out) *fell_back_out = true;
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        double sum = 0.0;
        for (std::size_t p = 0; p < k; ++p)
          sum += static_cast<double>(a[i * lda + p]) * static_cast<double>(b[p * ldb + j]);
        float& out = c[i * ldc + j];
        out = static_cast<float>((beta == 0.0f)
                                     ? (static_cast<double>(alpha) * sum)
                                     : (static_cast<double>(alpha) * sum +
                                        static_cast<double>(beta) * static_cast<double>(out)));
      }
  };
  if (!std::isfinite(alpha) || !std::isfinite(beta) || alpha == 0.0f ||
      num_moduli < kMinF32Moduli || num_moduli > kMaxF32Moduli || k > kHardMaxKTile) {
    run_f32_fb();
    return;
  }
  const CrtTableU64& tbl = table_for_f32_moduli(num_moduli);
  const int s = tbl.s;
  const double l_budget = tbl.L_gemm - 0.5 * std::sqrt(static_cast<double>(k));
  std::vector<int> mu_a(m, 0), mu_b(n, 0);
  std::vector<bool> za(m, false), zb(n, false);
  std::vector<signed char> ar(static_cast<std::size_t>(s) * m * k, 0);
  std::vector<signed char> br(static_cast<std::size_t>(s) * n * k, 0);
  for (std::size_t i = 0; i < m; ++i) {
    double mx = 0.0;
    for (std::size_t p = 0; p < k; ++p) {
      if (!std::isfinite(a[i * lda + p])) {
        run_f32_fb();
        return;
      }
      mx = std::max(mx, std::abs(static_cast<double>(a[i * lda + p])));
    }
    if (mx == 0.0) {
      za[i] = true;
      continue;
    }
    int fe = 0;
    (void)std::frexp(mx, &fe);
    const int e = fe - 1;
    if (e > kExtremeF32ExpLimit || e < -kExtremeF32ExpLimit) {
      run_f32_fb();
      return;
    }
    double sq = 0.0;
    for (std::size_t p = 0; p < k; ++p) {
      const double u = std::ldexp(static_cast<double>(a[i * lda + p]), -e);
      sq = std::fma(u, u, sq);
    }
    const int phi = static_cast<int>(std::floor(std::log2(l_budget / std::sqrt(sq))));
    mu_a[i] = phi - e;
    for (std::size_t p = 0; p < k; ++p) {
      const std::int64_t q = static_cast<std::int64_t>(
          std::llrint(std::ldexp(static_cast<double>(a[i * lda + p]), mu_a[i])));
      for (int m_i = 0; m_i < s; ++m_i)
        ar[(static_cast<std::size_t>(m_i) * m + i) * k + p] = centered_mod_i64(q, m_i);
    }
  }
  for (std::size_t j = 0; j < n; ++j) {
    double mx = 0.0;
    for (std::size_t p = 0; p < k; ++p) {
      if (!std::isfinite(b[p * ldb + j])) {
        run_f32_fb();
        return;
      }
      mx = std::max(mx, std::abs(static_cast<double>(b[p * ldb + j])));
    }
    if (mx == 0.0) {
      zb[j] = true;
      continue;
    }
    int fe = 0;
    (void)std::frexp(mx, &fe);
    const int e = fe - 1;
    if (e > kExtremeF32ExpLimit || e < -kExtremeF32ExpLimit) {
      run_f32_fb();
      return;
    }
    double sq = 0.0;
    for (std::size_t p = 0; p < k; ++p) {
      const double u = std::ldexp(static_cast<double>(b[p * ldb + j]), -e);
      sq = std::fma(u, u, sq);
    }
    const int phi = static_cast<int>(std::floor(std::log2(l_budget / std::sqrt(sq))));
    mu_b[j] = phi - e;
    for (std::size_t p = 0; p < k; ++p) {
      const std::int64_t q = static_cast<std::int64_t>(
          std::llrint(std::ldexp(static_cast<double>(b[p * ldb + j]), mu_b[j])));
      for (int m_i = 0; m_i < s; ++m_i)
        br[(static_cast<std::size_t>(m_i) * n + j) * k + p] = centered_mod_i64(q, m_i);
    }
  }
  std::int32_t res[kMaxF32Moduli];
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      double term = 0.0;
      if (!za[i] && !zb[j]) {
        for (int m_i = 0; m_i < s; ++m_i) {
          std::int32_t acc = 0;
          const signed char* ap = &ar[(static_cast<std::size_t>(m_i) * m + i) * k];
          const signed char* bp = &br[(static_cast<std::size_t>(m_i) * n + j) * k];
          for (std::size_t p = 0; p < k; ++p)
            acc += static_cast<std::int32_t>(ap[p]) * static_cast<std::int32_t>(bp[p]);
          res[m_i] = acc;
        }
        const std::int64_t ci = crt_reconstruct_i64_with_table(res, tbl);
        if (ci != 0) term = std::ldexp(static_cast<double>(ci), -(mu_a[i] + mu_b[j]));
      }
      float& out = c[i * ldc + j];
      out = static_cast<float>(
          (beta == 0.0f) ? (static_cast<double>(alpha) * term)
                         : std::fma(static_cast<double>(alpha), term,
                                    static_cast<double>(beta) * static_cast<double>(out)));
    }
}

// ============================================================================
// Mode 3 (112-bit Double-Double Ozaki-II CRT: s = 30, log2(M) = 227.02 bits)
// Uses 30 INT8 GEMMs (4.53x fewer than Ozaki-I S=16's 136 GEMMs) + exact U256
// CRT -> 106-bit (hi, lo) DD reconstruction with dynamic-range/cancel guard.
// ============================================================================

inline constexpr int kDDModuli = 30;

inline constexpr int kModuli30[kDDModuli] = {256, 253, 251, 247, 245, 243, 241, 239, 233, 229,
                                             227, 223, 211, 199, 197, 193, 191, 181, 179, 173,
                                             167, 163, 157, 151, 149, 139, 137, 131, 127, 113};

inline constexpr int kHalfMod30[kDDModuli] = {127, 126, 125, 123, 122, 121, 120, 119, 116, 114,
                                              113, 111, 105, 99,  98,  96,  95,  90,  89,  86,
                                              83,  81,  78,  75,  74,  69,  68,  65,  63,  56};

inline constexpr std::uint32_t kBarrettU32_30[kDDModuli] = {
    0U,        16976155U, 17111423U, 17388531U, 17530478U, 17674762U, 17821441U, 17970574U,
    18433336U, 18755315U, 18920560U, 19259943U, 20355295U, 21582750U, 21801864U, 22253716U,
    22486739U, 23729101U, 23994230U, 24826400U, 25718367U, 26349492U, 27356479U, 28443492U,
    28825283U, 30899045U, 31350126U, 32786009U, 33818640U, 38008560U};

inline constexpr std::uint32_t kPow2_32Mod30[kDDModuli] = {
    0U,   81U,  123U, 139U, 186U, 130U, 15U,  110U, 8U, 161U, 176U, 7U,  51U,  46U, 88U,
    108U, 147U, 15U,  126U, 96U,  7U,   100U, 93U,  4U, 129U, 41U,  34U, 117U, 16U, 16U};

inline constexpr std::uint32_t kPow2_64Mod30[kDDModuli] = {
    0U,  236U, 69U, 55U,  51U, 133U, 225U, 150U, 64U, 44U,  104U, 49U, 69U, 126U, 61U,
    84U, 26U,  44U, 124U, 47U, 49U,  57U,  14U,  16U, 102U, 13U,  60U, 65U, 2U,   30U};

inline constexpr float kInvModF32_30[kDDModuli] = {
    1.0f / 256.0f, 1.0f / 253.0f, 1.0f / 251.0f, 1.0f / 247.0f, 1.0f / 245.0f, 1.0f / 243.0f,
    1.0f / 241.0f, 1.0f / 239.0f, 1.0f / 233.0f, 1.0f / 229.0f, 1.0f / 227.0f, 1.0f / 223.0f,
    1.0f / 211.0f, 1.0f / 199.0f, 1.0f / 197.0f, 1.0f / 193.0f, 1.0f / 191.0f, 1.0f / 181.0f,
    1.0f / 179.0f, 1.0f / 173.0f, 1.0f / 167.0f, 1.0f / 163.0f, 1.0f / 157.0f, 1.0f / 151.0f,
    1.0f / 149.0f, 1.0f / 139.0f, 1.0f / 137.0f, 1.0f / 131.0f, 1.0f / 127.0f, 1.0f / 113.0f};

#if defined(__CUDACC__)
static __device__ __constant__ const int kDevModuli30[kDDModuli] = {
    256, 253, 251, 247, 245, 243, 241, 239, 233, 229, 227, 223, 211, 199, 197,
    193, 191, 181, 179, 173, 167, 163, 157, 151, 149, 139, 137, 131, 127, 113};
static __device__ __constant__ const int kDevHalfMod30[kDDModuli] = {
    127, 126, 125, 123, 122, 121, 120, 119, 116, 114, 113, 111, 105, 99, 98,
    96,  95,  90,  89,  86,  83,  81,  78,  75,  74,  69,  68,  65,  63, 56};
static __device__ __constant__ const std::uint32_t kDevBarrettU32_30[kDDModuli] = {
    0U,        16976155U, 17111423U, 17388531U, 17530478U, 17674762U, 17821441U, 17970574U,
    18433336U, 18755315U, 18920560U, 19259943U, 20355295U, 21582750U, 21801864U, 22253716U,
    22486739U, 23729101U, 23994230U, 24826400U, 25718367U, 26349492U, 27356479U, 28443492U,
    28825283U, 30899045U, 31350126U, 32786009U, 33818640U, 38008560U};
static __device__ __constant__ const std::uint32_t kDevPow2_32Mod30[kDDModuli] = {
    0U,   81U,  123U, 139U, 186U, 130U, 15U,  110U, 8U, 161U, 176U, 7U,  51U,  46U, 88U,
    108U, 147U, 15U,  126U, 96U,  7U,   100U, 93U,  4U, 129U, 41U,  34U, 117U, 16U, 16U};
static __device__ __constant__ const std::uint32_t kDevPow2_64Mod30[kDDModuli] = {
    0U,  236U, 69U, 55U,  51U, 133U, 225U, 150U, 64U, 44U,  104U, 49U, 69U, 126U, 61U,
    84U, 26U,  44U, 124U, 47U, 49U,  57U,  14U,  16U, 102U, 13U,  60U, 65U, 2U,   30U};
static __device__ __constant__ const float kDevInvModF32_30[kDDModuli] = {
    1.0f / 256.0f, 1.0f / 253.0f, 1.0f / 251.0f, 1.0f / 247.0f, 1.0f / 245.0f, 1.0f / 243.0f,
    1.0f / 241.0f, 1.0f / 239.0f, 1.0f / 233.0f, 1.0f / 229.0f, 1.0f / 227.0f, 1.0f / 223.0f,
    1.0f / 211.0f, 1.0f / 199.0f, 1.0f / 197.0f, 1.0f / 193.0f, 1.0f / 191.0f, 1.0f / 181.0f,
    1.0f / 179.0f, 1.0f / 173.0f, 1.0f / 167.0f, 1.0f / 163.0f, 1.0f / 157.0f, 1.0f / 151.0f,
    1.0f / 149.0f, 1.0f / 139.0f, 1.0f / 137.0f, 1.0f / 131.0f, 1.0f / 127.0f, 1.0f / 113.0f};
#endif

GQC_OZ2_HD inline int mod30_at(int p) noexcept {
#if defined(__CUDA_ARCH__)
  return kDevModuli30[p];
#else
  return kModuli30[p];
#endif
}
GQC_OZ2_HD inline int half_mod30_at(int p) noexcept {
#if defined(__CUDA_ARCH__)
  return kDevHalfMod30[p];
#else
  return kHalfMod30[p];
#endif
}
GQC_OZ2_HD inline std::uint32_t barrett30_at(int p) noexcept {
#if defined(__CUDA_ARCH__)
  return kDevBarrettU32_30[p];
#else
  return kBarrettU32_30[p];
#endif
}
GQC_OZ2_HD inline std::uint32_t pow2_32_mod30_at(int p) noexcept {
#if defined(__CUDA_ARCH__)
  return kDevPow2_32Mod30[p];
#else
  return kPow2_32Mod30[p];
#endif
}
GQC_OZ2_HD inline std::uint32_t pow2_64_mod30_at(int p) noexcept {
#if defined(__CUDA_ARCH__)
  return kDevPow2_64Mod30[p];
#else
  return kPow2_64Mod30[p];
#endif
}
GQC_OZ2_HD inline float inv_mod30_at(int p) noexcept {
#if defined(__CUDA_ARCH__)
  return kDevInvModF32_30[p];
#else
  return kInvModF32_30[p];
#endif
}

GQC_OZ2_HD inline std::uint32_t barrett30_mod_u32(std::uint32_t x, int p) noexcept {
  if (p == 0) return x & 255U;
  const std::uint32_t m = static_cast<std::uint32_t>(mod30_at(p));
  const std::uint32_t b = barrett30_at(p);
#if defined(__CUDA_ARCH__)
  const std::uint32_t q = __umulhi(x, b);
#else
  const std::uint32_t q = static_cast<std::uint32_t>((static_cast<std::uint64_t>(x) * b) >> 32);
#endif
  std::uint32_t rem = x - q * m;
  if (rem >= m) rem -= m;
  return rem;
}

GQC_OZ2_HD inline std::uint32_t barrett30_mod_i32(std::int32_t x, int p) noexcept {
  if (p == 0) return static_cast<std::uint32_t>(x) & 255U;
  if (x >= 0) return barrett30_mod_u32(static_cast<std::uint32_t>(x), p);
  const std::uint32_t m = static_cast<std::uint32_t>(mod30_at(p));
  const std::uint32_t r = barrett30_mod_u32(0U - static_cast<std::uint32_t>(x), p);
  return (r == 0U) ? 0U : (m - r);
}

GQC_OZ2_HD inline std::uint32_t mod30_u64(std::uint64_t u, int p) noexcept {
  if (p == 0) return static_cast<std::uint32_t>(u) & 255U;
  const std::uint32_t r_lo = barrett30_mod_u32(static_cast<std::uint32_t>(u), p);
  const std::uint32_t r_hi = barrett30_mod_u32(static_cast<std::uint32_t>(u >> 32), p);
  return barrett30_mod_u32(r_hi * pow2_32_mod30_at(p) + r_lo, p);
}

GQC_OZ2_HD inline signed char centered_mod30_u128(U128 mag, bool neg, int p) noexcept {
  if (p == 0) {
    const std::uint8_t lo = static_cast<std::uint8_t>(mag.lo & 0xFFULL);
    return static_cast<signed char>(neg ? static_cast<std::uint8_t>(0U - lo) : lo);
  }
  const std::uint32_t r_lo = mod30_u64(mag.lo, p);
  const std::uint32_t r_hi = mod30_u64(mag.hi, p);
  std::uint32_t r = barrett30_mod_u32(r_hi * pow2_64_mod30_at(p) + r_lo, p);
  const std::uint32_t m = static_cast<std::uint32_t>(mod30_at(p));
  if (neg && r != 0U) r = m - r;
  const int centered = (r > static_cast<std::uint32_t>(half_mod30_at(p)))
                           ? (static_cast<int>(r) - static_cast<int>(m))
                           : static_cast<int>(r);
  return static_cast<signed char>(centered);
}

/** Exact IEEE-754 double -> signed 128-bit integer `round(v * 2^{phi - e_max})` via bit unpacking.
 *  Sets `truncated = true` when any non-zero bit is lost below 2^{e_max - phi}. */
GQC_OZ2_HD inline void fp64_to_scaled_u128(double v, int e_max, int phi, U128& mag_out,
                                           bool& neg_out, bool& truncated_out) noexcept {
  if (v == 0.0) {
    mag_out = {0ULL, 0ULL};
    neg_out = false;
    truncated_out = false;
    return;
  }
#if defined(__CUDA_ARCH__)
  const std::uint64_t bits = static_cast<std::uint64_t>(__double_as_longlong(v));
#else
  std::uint64_t bits = 0ULL;
  std::memcpy(&bits, &v, sizeof(double));
#endif
  neg_out = ((bits >> 63) != 0ULL);
  const int bexp = static_cast<int>((bits >> 52) & 0x7FFULL);
  const std::uint64_t frac = bits & ((1ULL << 52) - 1ULL);
  const int exp_v = (bexp == 0) ? -1022 : (bexp - 1023);
  const std::uint64_t mant = (bexp == 0) ? frac : ((1ULL << 52) | frac);
  const int sh = (exp_v - e_max) + phi - 52;
  if (sh >= 0) {
    truncated_out = false;
    if (sh == 0) {
      mag_out = {mant, 0ULL};
    } else if (sh < 64) {
      mag_out = {mant << sh, mant >> (64 - sh)};
    } else if (sh < 128) {
      mag_out = {0ULL, mant << (sh - 64)};
    } else {
      mag_out = {0ULL, 0ULL};
      truncated_out = true;
    }
    return;
  }
  const int rsh = -sh;
  if (rsh >= 64) {
    mag_out = {0ULL, 0ULL};
    truncated_out = (mant != 0ULL);
    return;
  }
  std::uint64_t q = mant >> rsh;
  const std::uint64_t rem = mant & ((1ULL << rsh) - 1ULL);
  const std::uint64_t half = 1ULL << (rsh - 1);
  if (rem > half || (rem == half && (q & 1ULL))) ++q;
  mag_out = {q, 0ULL};
  truncated_out = (rem != 0ULL);
}

struct U256 {
  std::uint64_t w[4];
};

GQC_OZ2_HD inline U256 add256(const U256& a, const U256& b) noexcept {
  U256 r{};
  std::uint64_t carry = 0ULL;
  for (int i = 0; i < 4; ++i) {
    const std::uint64_t s1 = a.w[i] + b.w[i];
    const std::uint64_t c1 = (s1 < a.w[i]) ? 1ULL : 0ULL;
    const std::uint64_t s2 = s1 + carry;
    const std::uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
    r.w[i] = s2;
    carry = c1 + c2;
  }
  return r;
}

GQC_OZ2_HD inline U256 sub256(const U256& a, const U256& b) noexcept {
  U256 r{};
  std::uint64_t borrow = 0ULL;
  for (int i = 0; i < 4; ++i) {
    const std::uint64_t d1 = a.w[i] - b.w[i];
    const std::uint64_t b1 = (a.w[i] < b.w[i]) ? 1ULL : 0ULL;
    const std::uint64_t d2 = d1 - borrow;
    const std::uint64_t b2 = (d1 < borrow) ? 1ULL : 0ULL;
    r.w[i] = d2;
    borrow = b1 + b2;
  }
  return r;
}

GQC_OZ2_HD inline bool gt256(const U256& a, const U256& b) noexcept {
  for (int i = 3; i >= 0; --i) {
    if (a.w[i] != b.w[i]) return a.w[i] > b.w[i];
  }
  return false;
}

GQC_OZ2_HD inline void mul_i32_u256_acc(U256& acc, std::int32_t r, const U256& M_val) noexcept {
  if (r == 0) return;
  const bool neg = (r < 0);
  const std::uint64_t ur = neg ? static_cast<std::uint64_t>(0U - static_cast<std::uint32_t>(r))
                               : static_cast<std::uint64_t>(r);
  U256 prod{};
  std::uint64_t carry = 0ULL;
  for (int i = 0; i < 4; ++i) {
    const std::uint64_t lo = ur * M_val.w[i];
    const std::uint64_t hi = mul_u64_hi(ur, M_val.w[i]);
    const std::uint64_t s = lo + carry;
    const std::uint64_t c = (s < lo) ? 1ULL : 0ULL;
    prod.w[i] = s;
    carry = hi + c;
  }
  acc = neg ? sub256(acc, prod) : add256(acc, prod);
}

GQC_OZ2_HD inline U256 s256_boundary_fix(U256 t, const U256& M_val, const U256& half_M) noexcept {
  if (static_cast<std::int64_t>(t.w[3]) >= 0) {
    if (gt256(t, half_M)) t = sub256(t, M_val);
  } else {
    const U256 zero{{0ULL, 0ULL, 0ULL, 0ULL}};
    const U256 mag = sub256(zero, t);
    if (gt256(mag, half_M)) t = add256(t, M_val);
  }
  return t;
}

GQC_OZ2_HD inline void oz2_two_sum(double a, double b, double& s, double& e) noexcept {
#if defined(__CUDA_ARCH__)
  s = __dadd_rn(a, b);
  const double v = __dsub_rn(s, a);
  e = __dadd_rn(__dsub_rn(a, __dsub_rn(s, v)), __dsub_rn(b, v));
#else
  s = a + b;
  const double v = s - a;
  e = (a - (s - v)) + (b - v);
#endif
}

/** Exact conversion of signed 256-bit integer (|t| < 2^227) to 106-bit Double-Double (hi, lo). */
GQC_OZ2_HD inline void s256_to_dd(const U256& t, double& hi_out, double& lo_out) noexcept {
  const bool neg = (static_cast<std::int64_t>(t.w[3]) < 0);
  const U256 zero{{0ULL, 0ULL, 0ULL, 0ULL}};
  const U256 mag = neg ? sub256(zero, t) : t;
  double hi = 0.0, lo = 0.0;
  for (int k = 7; k >= 0; --k) {
    const std::uint32_t chunk =
        static_cast<std::uint32_t>((mag.w[k >> 1] >> ((k & 1) ? 32 : 0)) & 0xFFFFFFFFULL);
    if (chunk == 0U) continue;
    const double scale = bits_to_double(static_cast<std::uint64_t>(1023 + 32 * k) << 52);
    const double term = static_cast<double>(chunk) * scale;
    double s = 0.0, e = 0.0;
    oz2_two_sum(hi, term, s, e);
#if defined(__CUDA_ARCH__)
    lo = __dadd_rn(lo, e);
#else
    lo += e;
#endif
    oz2_two_sum(s, lo, hi, lo);
  }
  hi_out = neg ? -hi : hi;
  lo_out = neg ? -lo : lo;
}

struct CrtTableU256 {
  int s;
  U256 M;
  U256 half_M;
  U256 Mp[kDDModuli];
  std::uint16_t yp[kDDModuli];
  double L_gemm;
};

/** Exact compile-time 256-bit CRT table for s = 30 (log2(M) = 227.02 bits, log2(L) = 113.00 bits).
 */
inline constexpr CrtTableU256 kCrtTableDD30 = {
    30,
    {{0x7c8e39525ac2f900ULL, 0x8b164431ba494248ULL, 0x7ce9b9d326094b27ULL, 0x000000081db8d4a0ULL}},
    {{0x3e471ca92d617c80ULL, 0xc58b2218dd24a124ULL, 0x3e74dce99304a593ULL, 0x000000040edc6a50ULL}},
    {
        {{0x487c8e39525ac2f9ULL, 0x278b164431ba4942ULL, 0xa07ce9b9d326094bULL,
          0x00000000081db8d4ULL}},
        {{0x5376f31289f8ad00ULL, 0x0292ceb04281ceaeULL, 0x5989864cb951ff49ULL,
          0x0000000008365be8ULL}},
        {{0x49ee3543a4919b00ULL, 0x3182a3757d2c2600ULL, 0x8d3f25751cb59535ULL,
          0x0000000008471c62ULL}},
        {{0xe697e548e24f8f00ULL, 0x7f0229bbcbe55966ULL, 0xcec1b93cf7dccc7bULL,
          0x0000000008696dafULL}},
        {{0xb43b184441277500ULL, 0xd8dc9079694009acULL, 0xaad405fba328c9f8ULL,
          0x00000000087b01e9ULL}},
        {{0x4d6afd134d476300ULL, 0x53cc7861205f1dc5ULL, 0x713d02df28307fc8ULL,
          0x00000000088ce037ULL}},
        {{0xba68b091de628900ULL, 0xbeb7dc2ab22acb29ULL, 0x4370814d5b82b1b4ULL,
          0x00000000089f0a71ULL}},
        {{0xa579a1fafd2a9700ULL, 0xee5f6c782cb21d32ULL, 0x1096efa3b1f77847ULL,
          0x0000000008b1827fULL}},
        {{0xb91e469048e79100ULL, 0xf8e7ec840f1530a0ULL, 0xfd3d6eab34e6c4fdULL,
          0x0000000008ead1aaULL}},
        {{0xa185a6d1685c8500ULL, 0xb01e47d7f8fcf758ULL, 0xacb3e2a0c84559c2ULL,
          0x000000000912b18eULL}},
        {{0x008c77cb5bbf7300ULL, 0x24b3692e74faaf18ULL, 0x75d62ccd0db35a8dULL,
          0x0000000009272868ULL}},
        {{0xa26c8c4f947f2700ULL, 0x9f0b94653ed38ea5ULL, 0x4fc55a603ab7b803ULL,
          0x0000000009513005ULL}},
        {{0x75107251aded8300ULL, 0x94ad9a6893b04578ULL, 0x12ca82b359f6567fULL,
          0x0000000009d8d68bULL}},
        {{0x91fe244ee2de3f00ULL, 0x83ea3e1767d9c671ULL, 0x678ad29f4acde037ULL,
          0x000000000a70d930ULL}},
        {{0xbbc258a80d74a500ULL, 0xc8d3ee273cb8e658ULL, 0xa078bd5ea2a12f29ULL,
          0x000000000a8bfbe1ULL}},
        {{0x7ffb6e63e8983900ULL, 0x81624553d28a53e8ULL, 0x41a45c7c73989646ULL,
          0x000000000ac3f12fULL}},
        {{0x9010d411daf24700ULL, 0x18da9678e37d0863ULL, 0x4a5f0bb206e6952bULL,
          0x000000000ae0ccd7ULL}},
        {{0x22a205f96217b500ULL, 0xd92a8dd02fb40770ULL, 0xdbeaa95607482f16ULL,
          0x000000000b7aa811ULL}},
        {{0x07d8bff672eba300ULL, 0xd194dca074e26031ULL, 0xc8ebda6c71321b97ULL,
          0x000000000b9b7d9cULL}},
        {{0x9922db564d78fd00ULL, 0x187af31386418885ULL, 0xcb734b1004a8bf53ULL,
          0x000000000c028c53ULL}},
        {{0x65eb63fbe4f35f00ULL, 0xd14fd88d53e4d88aULL, 0x5fca36c3f26e6d49ULL,
          0x000000000c7102ceULL}},
        {{0x0bc20cea847bb300ULL, 0xe49556cc7a134bcbULL, 0x991c221f22c91672ULL,
          0x000000000cbf2bb5ULL}},
        {{0x4f0f94bf4d370d00ULL, 0x0f8fa1dc71b232f8ULL, 0x2b30c67ba34cb236ULL,
          0x000000000d3be0beULL}},
        {{0xc218ad4e883aef00ULL, 0xff39ca3330b4319aULL, 0x75ceafda67ab4b17ULL,
          0x000000000dc27eddULL}},
        {{0x9807d3b6ac6bd500ULL, 0x4ff78f0fcbfd0e30ULL, 0xcb939be0c5d6d3d5ULL,
          0x000000000df1c702ULL}},
        {{0x9f48d9bc72d70b00ULL, 0x73300b8a7cbc6216ULL, 0x20353ff4a080fcdbULL,
          0x000000000ef2988dULL}},
        {{0xcc9686f563b2f100ULL, 0x69a85674378cae43ULL, 0xf1f67e8dafed61b7ULL,
          0x000000000f2a7567ULL}},
        {{0xc8476fd3ae9dd300ULL, 0x0ad52d7795f0ecf6ULL, 0x6886ab6f0c03fab6ULL,
          0x000000000fdc47f9ULL}},
        {{0x8a0d36e065808700ULL, 0x378536f65014bbfcULL, 0x3b70b4dd610e2ef4ULL,
          0x00000000105c29fdULL}},
        {{0x89080e19a62f0900ULL, 0x1a26b5d7a94b68ccULL, 0x86c4e675688c8adcULL,
          0x0000000012630d35ULL}},
    },
    {73,  180, 40, 105, 167, 97,  43,  144, 103, 184, 66, 205, 48, 163, 96,
     137, 175, 17, 73,  86,  102, 157, 97,  125, 137, 17, 74,  93, 6,   66},
    1.03545514482720266e+34,
};

#if defined(__CUDACC__)
static __device__ __constant__ const CrtTableU256 kDevCrtTableDD30 = kCrtTableDD30;
#endif

GQC_OZ2_HD inline void crt_reconstruct_dd_s30(const std::int32_t* residues, const CrtTableU256& tbl,
                                              double& hi_out, double& lo_out) noexcept {
  U256 acc{{0ULL, 0ULL, 0ULL, 0ULL}};
  float q_sum = 0.0f;
  for (int p = 0; p < kDDModuli; ++p) {
    const std::uint32_t rem = barrett30_mod_i32(residues[p], p);
    const std::uint32_t u = barrett30_mod_u32(rem * static_cast<std::uint32_t>(tbl.yp[p]), p);
    const std::int32_t r = (u > static_cast<std::uint32_t>(half_mod30_at(p)))
                               ? (static_cast<std::int32_t>(u) - mod30_at(p))
                               : static_cast<std::int32_t>(u);
    mul_i32_u256_acc(acc, r, tbl.Mp[p]);
#if defined(__CUDA_ARCH__)
    q_sum = __fmaf_rn(static_cast<float>(r), inv_mod30_at(p), q_sum);
#else
    q_sum = std::fma(static_cast<float>(r), inv_mod30_at(p), q_sum);
#endif
  }
#if defined(__CUDA_ARCH__)
  const std::int32_t q = __float2int_rn(q_sum);
#else
  const std::int32_t q = static_cast<std::int32_t>(std::rintf(q_sum));
#endif
  mul_i32_u256_acc(acc, -q, tbl.M);
  acc = s256_boundary_fix(acc, tbl.M, tbl.half_M);
  s256_to_dd(acc, hi_out, lo_out);
}

/** Release the calling thread's reusable Ozaki-II CRT scratch workspace (0 MiB drift). */
void release_thread_ozaki_ii_workspace() noexcept;

/** Current allocated device bytes held by the calling thread's Ozaki-II workspace. */
[[nodiscard]] std::size_t thread_ozaki_ii_workspace_bytes() noexcept;

/** Process-wide atomic counter of Ozaki-II local sub-tile / anomaly fallbacks. */
void record_process_ozaki_ii_local_fallback(std::uint64_t delta = 1) noexcept;
[[nodiscard]] std::uint64_t process_ozaki_ii_local_fallback_count() noexcept;
void reset_process_ozaki_ii_local_fallback_count() noexcept;

/** Thread-local exact native FP64 bypass flag for ill-conditioned outer defect certification. */
bool set_thread_ozaki_ii_exact_fp64(bool exact) noexcept;

struct ScopedExactFp64Gemm {
  bool prev_{false};
  explicit ScopedExactFp64Gemm(bool enable = true) noexcept
      : prev_(enable ? set_thread_ozaki_ii_exact_fp64(true) : false), active_(enable) {}
  ~ScopedExactFp64Gemm() noexcept {
    if (active_) (void)set_thread_ozaki_ii_exact_fp64(prev_);
  }
  ScopedExactFp64Gemm(const ScopedExactFp64Gemm&) = delete;
  ScopedExactFp64Gemm& operator=(const ScopedExactFp64Gemm&) = delete;
  bool active_{false};
};

#if defined(__CUDACC__) || (defined(GENERATIVEQC_HAS_CUDA) && GENERATIVEQC_HAS_CUDA)

/** Non-inline Ozaki-II CRT entry points compiled in `src/tensor/cuda_ozaki_ii.cu`. */
cublasStatus_t dgemm_rm_entry(cublasHandle_t handle, cudaStream_t stream,
                              ozaki::Workspace& workspace, const ozaki::Config& cfg, bool trans_a,
                              bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                              double alpha, const double* a, std::size_t lda, const double* b,
                              std::size_t ldb, double beta, double* c, std::size_t ldc) noexcept;

cublasStatus_t dgemm_strided_batched_rm_entry(cublasHandle_t handle, cudaStream_t stream,
                                              ozaki::Workspace& workspace, const ozaki::Config& cfg,
                                              bool trans_a, bool trans_b, std::size_t m,
                                              std::size_t n, std::size_t k, double alpha,
                                              const double* a, std::size_t lda, long long stride_a,
                                              const double* b, std::size_t ldb, long long stride_b,
                                              double beta, double* c, std::size_t ldc,
                                              long long stride_c, std::size_t batch) noexcept;

cublasStatus_t dgemm_ptr_batched_cm_entry(cublasHandle_t handle, cudaStream_t stream,
                                          ozaki::Workspace& workspace, const ozaki::Config& cfg,
                                          cublasOperation_t op_a, cublasOperation_t op_b,
                                          std::size_t m_cm, std::size_t n_cm, std::size_t k_cm,
                                          double alpha, const double* const* a_array,
                                          std::size_t lda, const double* const* b_array,
                                          std::size_t ldb, double beta, double* const* c_array,
                                          std::size_t ldc, std::size_t batch) noexcept;

cublasStatus_t dgemm_grouped_rm_entry(cublasHandle_t handle, cudaStream_t stream,
                                      ozaki::Workspace& workspace, const ozaki::Config& cfg,
                                      bool trans_a, bool trans_b,
                                      const ozaki::GroupedGemmDesc* d_descs,
                                      const ozaki::GroupedGemmDesc* h_descs, std::size_t count,
                                      std::size_t max_m, std::size_t max_n, std::size_t max_k,
                                      std::uint64_t total_macs, double alpha, double beta) noexcept;

/** Mode 2: 32-bit fixed-mantissa (s = 6..8, 6-8 INT8 MACs) row-major SGEMM entry point. */
cublasStatus_t sgemm_rm_entry(cublasHandle_t handle, cudaStream_t stream,
                              ozaki::Workspace& workspace, const ozaki::Config& cfg, bool trans_a,
                              bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                              float alpha, const float* a, std::size_t lda, const float* b,
                              std::size_t ldb, float beta, float* c, std::size_t ldc) noexcept;

/** Mode 3: 112-bit Double-Double Ozaki-II CRT (s = 30, 30 INT8 MACs) row-major entry point.
 *  Returns CUBLAS_STATUS_NOT_SUPPORTED (leaving `c` untouched) if dynamic range/cancellation
 *  exceeds 112-bit fixed-point bounds or VRAM headroom is insufficient. */
cublasStatus_t dd_gemm_rm_entry(cublasHandle_t handle, cudaStream_t stream,
                                ozaki::Workspace& workspace, const ozaki::Config& cfg, bool trans_a,
                                bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                                double alpha, const double* a, std::size_t lda, const double* b,
                                std::size_t ldb, double beta, double* c, std::size_t ldc,
                                double* c_hi_out = nullptr, double* c_lo_out = nullptr) noexcept;

/** Non-inline OzII-RescaleBE chained mode-product entry points (`cuda_ozaki_ii.cu`). */
cublasStatus_t mode2_product_rm_entry(cublasHandle_t handle, cudaStream_t stream,
                                      ozaki::Workspace& workspace, const ozaki::Config& cfg,
                                      std::size_t m1, std::size_t m2, std::size_t k1,
                                      std::size_t k2, double alpha, const double* a,
                                      std::size_t lda, const double* x, std::size_t ldx,
                                      const double* b, std::size_t ldb, double beta, double* y,
                                      std::size_t ldy) noexcept;

cublasStatus_t mode2_product_strided_batched_rm_entry(
    cublasHandle_t handle, cudaStream_t stream, ozaki::Workspace& workspace,
    const ozaki::Config& cfg, std::size_t m1, std::size_t m2, std::size_t k1, std::size_t k2,
    double alpha, const double* a, std::size_t lda, long long stride_a, const double* x,
    std::size_t ldx, long long stride_x, const double* b, std::size_t ldb, long long stride_b,
    double beta, double* y, std::size_t ldy, long long stride_y, std::size_t batch) noexcept;

cublasStatus_t mode3_tucker_rm_entry(cublasHandle_t handle, cudaStream_t stream,
                                     ozaki::Workspace& workspace, const ozaki::Config& cfg,
                                     std::size_t m1, std::size_t m2, std::size_t m3, std::size_t k1,
                                     std::size_t k2, std::size_t k3, double alpha, const double* x,
                                     const double* a, std::size_t lda, const double* b,
                                     std::size_t ldb, const double* c, std::size_t ldc, double beta,
                                     double* y) noexcept;

cublasStatus_t mode3_tucker_strided_batched_rm_entry(
    cublasHandle_t handle, cudaStream_t stream, ozaki::Workspace& workspace,
    const ozaki::Config& cfg, std::size_t m1, std::size_t m2, std::size_t m3, std::size_t k1,
    std::size_t k2, std::size_t k3, double alpha, const double* x, long long stride_x,
    const double* a, std::size_t lda, long long stride_a, const double* b, std::size_t ldb,
    long long stride_b, const double* c, std::size_t ldc, long long stride_c, double beta,
    double* y, long long stride_y, std::size_t batch) noexcept;

// --- Pooled thread-local dispatch APIs for post-HF (RHF/UHF CCSD, (T), DD) ---

/** Drop-in column-major FP64 GEMM (cuBLAS convention) using Ozaki-II CRT+ESC (s = 16 default). */
cublasStatus_t ozaki_ii_dgemm_if_profitable(cublasHandle_t handle, cudaStream_t stream,
                                            cublasOperation_t op_a, cublasOperation_t op_b, int m,
                                            int n, int k, const double* alpha, const double* d_a,
                                            int lda, const double* d_b, int ldb, const double* beta,
                                            double* d_c, int ldc) noexcept;

/** Row-major FP64 GEMM using Ozaki-II CRT+ESC (s = 16 default). */
cublasStatus_t ozaki_ii_dgemm_row_major_if_profitable(cublasHandle_t handle, cudaStream_t stream,
                                                      bool trans_a, bool trans_b, int m, int n,
                                                      int k, double alpha, const double* d_a,
                                                      int lda, const double* d_b, int ldb,
                                                      double beta, double* d_c, int ldc) noexcept;

/** Row-major strided-batched FP64 GEMM using Ozaki-II CRT+ESC (s = 16 default). */
cublasStatus_t ozaki_ii_dgemm_strided_batched_rm_if_profitable(
    cublasHandle_t handle, cudaStream_t stream, bool trans_a, bool trans_b, int m, int n, int k,
    double alpha, const double* d_a, int lda, long long stride_a, const double* d_b, int ldb,
    long long stride_b, double beta, double* d_c, int ldc, long long stride_c, int batch) noexcept;

/** Row-major FP32 GEMM dispatching to Mode-2 32-bit fixed-mantissa Ozaki-II (s = 6..8) when enabled
 *  via `GQC_OZAKI2_SGEMM=1|s6|s7|s8` and matrix exceeds crossover threshold; else `cublasSgemm`. */
cublasStatus_t ozaki_ii_sgemm_row_major_if_enabled(cublasHandle_t handle, cudaStream_t stream,
                                                   bool trans_a, bool trans_b, int m, int n, int k,
                                                   float alpha, const float* d_a, int lda,
                                                   const float* d_b, int ldb, float beta,
                                                   float* d_c, int ldc) noexcept;

/** Pooled row-major 112-bit DD Ozaki-II CRT (s = 30) for `dd_gemm_cuda` comparison/dispatch. */
cublasStatus_t ozaki_ii_dd_gemm_row_major_pooled(cublasHandle_t handle, cudaStream_t stream,
                                                 bool trans_a, bool trans_b, int m, int n, int k,
                                                 double alpha, const double* d_a, int lda,
                                                 const double* d_b, int ldb, double beta,
                                                 double* d_c, int ldc) noexcept;

#endif  // CUDA

}  // namespace generativeqc::tensor::ozaki_ii

#endif  // GENERATIVEQC_TENSOR_CUDA_OZAKI_II_HPP
