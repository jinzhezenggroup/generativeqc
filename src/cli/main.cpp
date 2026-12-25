#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

#include "cli/geometry_command.hpp"
#include "cli/hessian.hpp"
#include "cli/molecular_system.hpp"
#include "cli/native_basis.hpp"
#include "cli/options.hpp"
#include "cli/profiles.hpp"
#include "cli/resources.hpp"
#include "cli/saddle.hpp"
#include "dft/grid.hpp"
#include "generativeqc/generativeqc.hpp"
#include "generativeqc/ks.hpp"
#include "methods/generated_method_manifest.hpp"
#include "methods/named_ks_catalog.hpp"

#ifndef GENERATIVEQC_CLI_VERSION
#define GENERATIVEQC_CLI_VERSION "unknown"
#endif

namespace {

constexpr double kBohrPerAngstrom = 1.8897261254578281;

using generativeqc::cli::profile_cache_root;
using generativeqc::cli::RunOptions;
using generativeqc::cli::UsageError;

std::string lower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

int parse_int(std::string_view text, std::string_view name) {
  std::size_t consumed = 0;
  long long value = 0;
  try {
    value = std::stoll(std::string(text), &consumed);
  } catch (const std::exception&) {
    throw UsageError(std::string(name) + " must be an integer");
  }
  if (consumed != text.size() || value < std::numeric_limits<int>::min() ||
      value > std::numeric_limits<int>::max()) {
    throw UsageError(std::string(name) + " must fit int32");
  }
  return static_cast<int>(value);
}

std::uint32_t parse_positive_u32(std::string_view text, std::string_view name) {
  const int value = parse_int(text, name);
  if (value < 1) throw UsageError(std::string(name) + " must be positive");
  return static_cast<std::uint32_t>(value);
}

std::uint64_t parse_bytes(std::string_view text, std::string_view name) {
  std::uint64_t parsed = 0;
  const auto result = std::from_chars(text.data(), text.data() + text.size(), parsed);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
      parsed > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
    throw UsageError(std::string(name) + " must be a non-negative int64");
  return parsed;
}

double parse_positive_finite_double(std::string_view text, std::string_view name) {
  std::size_t consumed = 0;
  double value = 0.0;
  try {
    value = std::stod(std::string(text), &consumed);
  } catch (const std::exception&) {
    throw UsageError(std::string(name) + " must be a positive finite number");
  }
  if (consumed != text.size() || !std::isfinite(value) || value <= 0.0)
    throw UsageError(std::string(name) + " must be a positive finite number");
  return value;
}

double parse_finite_double(std::string_view text, std::string_view name) {
  std::size_t consumed = 0;
  double value = 0.0;
  try {
    value = std::stod(std::string(text), &consumed);
  } catch (const std::exception&) {
    throw UsageError(std::string(name) + " must be a finite number");
  }
  if (consumed != text.size() || !std::isfinite(value))
    throw UsageError(std::string(name) + " must be a finite number");
  return value;
}

RunOptions::GeometryConstraintOption parse_geometry_constraint(
    std::string_view text, RunOptions::GeometryConstraintOption::Kind kind, std::string_view flag) {
  using Kind = RunOptions::GeometryConstraintOption::Kind;
  const std::size_t expected_atoms =
      (kind == Kind::Distance) ? 2u : (kind == Kind::Angle ? 3u : 4u);
  if (text.empty() || text.back() == ',' || text.find_first_of(" \t\r\n") != std::string_view::npos)
    throw UsageError(std::string(flag) + " requires comma-separated 0-based atom indices" +
                     " and optional target value without spaces");

  std::vector<std::string_view> tokens;
  std::size_t pos = 0;
  while (pos <= text.size()) {
    const std::size_t comma = text.find(',', pos);
    const std::string_view part =
        (comma == std::string_view::npos) ? text.substr(pos) : text.substr(pos, comma - pos);
    if (part.empty()) throw UsageError(std::string(flag) + " contains an empty field");
    tokens.push_back(part);
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  if (tokens.size() != expected_atoms && tokens.size() != expected_atoms + 1) {
    throw UsageError(std::string(flag) + " expects " + std::to_string(expected_atoms) +
                     " 0-based atom indices with an optional target value");
  }

  RunOptions::GeometryConstraintOption out;
  out.kind = kind;
  for (std::size_t i = 0; i < expected_atoms; ++i) {
    const int idx = parse_int(tokens[i], flag);
    if (idx < 0) throw UsageError(std::string(flag) + " atom indices must be non-negative 0-based");
    for (std::size_t j = 0; j < i; ++j) {
      if (out.atoms[j] == idx)
        throw UsageError(std::string(flag) + " requires distinct atom indices");
    }
    out.atoms[i] = idx;
  }
  if (tokens.size() == expected_atoms + 1) {
    if (kind == Kind::Distance) {
      out.target = parse_positive_finite_double(tokens[expected_atoms], flag);
    } else if (kind == Kind::Angle) {
      const double deg = parse_finite_double(tokens[expected_atoms], flag);
      if (!(deg > 0.0 && deg < 180.0))
        throw UsageError(std::string(flag) + " target angle must be in (0, 180) degrees");
      out.target = deg;
    } else {
      out.target = parse_finite_double(tokens[expected_atoms], flag);
    }
  }
  return out;
}

int atomic_number(std::string token) {
  if (!token.empty() && std::all_of(token.begin(), token.end(),
                                    [](unsigned char c) { return std::isdigit(c) != 0; })) {
    const int value = parse_int(token, "atomic number");
    if (value < 1 || value > 118)
      throw UsageError("native XYZ parsing supports atomic numbers 1 through 118");
    return value;
  }

  if (token.empty()) throw UsageError("empty element symbol");
  token = lower(std::move(token));
  token.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(token.front())));

  static constexpr std::array<std::string_view, 118> symbols{
      "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",
      "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
      "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh",
      "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
      "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re",
      "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
      "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db",
      "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"};
  const auto found = std::find(symbols.begin(), symbols.end(), token);
  if (found == symbols.end())
    throw UsageError("unknown or unsupported native XYZ element symbol: " + token);
  return static_cast<int>(std::distance(symbols.begin(), found)) + 1;
}

std::vector<generativeqc_atom> read_xyz(const RunOptions& options) {
  std::ifstream stream(options.input);
  if (!stream) throw UsageError("cannot open XYZ input: " + options.input);

  std::string line;
  if (!std::getline(stream, line)) throw UsageError("XYZ input is empty");
  std::size_t begin = 0;
  while (begin < line.size() && std::isspace(static_cast<unsigned char>(line[begin])) != 0) ++begin;
  std::size_t end = line.size();
  while (end > begin && std::isspace(static_cast<unsigned char>(line[end - 1])) != 0) --end;
  // Parse trimmed ASCII digits with std::from_chars instead of std::stoull so
  // leading '-' cannot wrap modulo 2^64.
  std::uint64_t count = 0;
  const auto parsed = std::from_chars(line.data() + begin, line.data() + end, count);
  if (begin == end || parsed.ec != std::errc{} || parsed.ptr != line.data() + end) {
    throw UsageError("XYZ first line must be a positive atom count");
  }
  if (count == 0 || count > std::numeric_limits<std::uint32_t>::max()) {
    throw UsageError("XYZ atom count must be a positive uint32");
  }
  if (!std::getline(stream, line)) throw UsageError("XYZ input is missing its comment line");

  std::vector<generativeqc_atom> atoms;
  // Cap initial pre-allocation so a malformed small file declaring a huge
  // header count hits EOF cleanly instead of triggering an immediate OOM.
  constexpr std::size_t kMaxInitialAtomReserve = 4096;
  atoms.reserve(std::min<std::size_t>(static_cast<std::size_t>(count), kMaxInitialAtomReserve));
  const double scale = options.input_angstrom ? kBohrPerAngstrom : 1.0;
  for (std::size_t index = 0; index < count; ++index) {
    if (!std::getline(stream, line))
      throw UsageError("XYZ ended before all atom records were read");
    std::istringstream record(line);
    std::string element;
    double x = 0.0, y = 0.0, z = 0.0;
    if (!(record >> element >> x >> y >> z))
      throw UsageError("invalid XYZ atom record at index " + std::to_string(index));
    if (!std::isfinite(x * scale) || !std::isfinite(y * scale) || !std::isfinite(z * scale))
      throw UsageError("XYZ coordinates must be finite");
    atoms.push_back({atomic_number(element), x * scale, y * scale, z * scale});
  }
  return atoms;
}

std::string_view family_name(generativeqc_method_family family) {
  switch (family) {
    case GENERATIVEQC_METHOD_FAMILY_HARTREE_FOCK:
      return "hartree_fock";
    case GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL:
      return "density_functional";
    case GENERATIVEQC_METHOD_FAMILY_COUPLED_CLUSTER:
      return "coupled_cluster";
    case GENERATIVEQC_METHOD_FAMILY_PERTURBATION:
      return "perturbation";
    case GENERATIVEQC_METHOD_FAMILY_SEMIEMPIRICAL:
      return "semiempirical";
    default:
      return "unknown";
  }
}

std::string properties(generativeqc_property_flags flags) {
  std::string value;
  if (flags & GENERATIVEQC_PROPERTY_ENERGY) value = "energy";
  if (flags & GENERATIVEQC_PROPERTY_FORCES) {
    if (!value.empty()) value += ",";
    value += "forces";
  }
  return value.empty() ? "-" : value;
}

std::string_view backend_name(generativeqc_backend backend) {
  switch (backend) {
    case GENERATIVEQC_BACKEND_CPU_REFERENCE:
      return "cpu";
    case GENERATIVEQC_BACKEND_CUDA:
      return "cuda";
    case GENERATIVEQC_BACKEND_HYBRID_CUDA:
      return "hybrid_cuda";
    default:
      return "unknown";
  }
}

void print_usage(std::ostream& out) {
  out << "Usage:\n"
         "  generativeqc --version\n"
         "  generativeqc methods [--libxc] [--json]\n"
         "  generativeqc methods --compositions [--json]\n"
         "  generativeqc basis list [--json]\n"
         "  generativeqc run INPUT.xyz [options]\n"
         "  generativeqc optimize INPUT.xyz [run and geometry options]\n"
         "  generativeqc saddle INPUT.xyz --masses FILE.json [fixed-model TS options]\n"
         "  generativeqc hessian|hvp INPUT.xyz --backend cpu|cuda [options]\n"
         "  generativeqc profile show|clear\n"
         "  generativeqc resources INPUT.xyz [run and budget options]\n"
         "  generativeqc profile install ARCHIVE.zip\n"
         "  generativeqc profile export DIRECTORY DESTINATION.zip\n"
         "  generativeqc profile validate DIRECTORY\n"
         "  generativeqc profile diagnose\n"
         "Resource budget options (JSON output; no calculation or device probe):\n"
         "  --batch N --host-bytes N --device-bytes N --pinned-host-bytes N\n"
         "  --host-reserve-bytes N --device-reserve-bytes N --headroom-fraction F\n"
         "  --property hessian|hvp  Include a linked CPU derivative's mandatory byte floor\n"
         "  --forces                 Plan a supported native CPU KS force endpoint\n"
         "  --cpu-packed-eri-budget-bytes N  Optional packed CPU ERI cap\n\n"
         "Native run options:\n"
         "  --method NAME            Any registered native method or MethodIR RKS/UKS selector\n"
         "  --basis NAME|FILE.json   Bundled or checked canonical local basis (default: sto-3g)\n"
         "  --representation cartesian|spherical  Gaussian AO representation (default: cartesian)\n"
         "  --density-fitting none|cpu|cuda|auto  HF/DFT fitting policy (default: "
         "none)\n"
         "  --auxiliary-basis NAME   Optional bundled auxiliary basis; default is orbital basis\n"
         "  --backend cpu|cuda       Execution backend (default: cpu)\n"
         "  --device-id N            CUDA device index (default: 0)\n"
         "  --owned-device-bytes N   Run-only native numeric allocation cap (not total GPU/RSS)\n"
         "  --host-bytes N           Admit a supported CPU HF or KS endpoint before setup\n"
         "  --host-reserve-bytes N --headroom-fraction F  Optional host budget margins\n"
         "  --cpu-packed-eri-budget-bytes N  Run with bounded exact spherical CPU KS values\n"
         "  --cpu-shell-eri-cache-bytes N   Stream full-range CPU KS ERIs with this cache cap\n"
         "  --charge N               Molecular charge (default: 0)\n"
         "  --multiplicity N         Spin multiplicity (default: 1)\n"
         "  --diis-history N         SCF history length (default: 8)\n"
         "  --initial-guess none|auto|hf|lda|minao|huckel  Cold start for run/resources (default: "
         "none)\n"
         "  --initial-guess-max-iterations N  Preliminary iteration limit (native default: 32)\n"
         "  --initial-guess-bytes N   Preliminary numeric cap; 0 selects the provider default\n"
         "  --precision fp64|auto    Native precision admission (default: fp64)\n"
         "  --density-fitting-threshold F --density-fitting-memory-bytes N\n"
         "  --exchange-provider cosx-v1  Explicit PBE0/B3LYP RI-J/COSX-K on CUDA FP64\n"
         "  --correlation-memory-bytes N --mp2-denominator-threshold F\n"
         "  --nonlocal-memory-bytes N --dispersion-memory-bytes N\n"
         "  --ccsd-max-iterations N --ccsd-diis-history N\n"
         "  --ccsd-energy-tolerance F --ccsd-residual-tolerance F\n"
         "  --ccsd-denominator-threshold F --ccsd-damping F --ccsd-level-shift F\n"
         "  --max-iterations N       Maximum SCF iterations (default: 100)\n"
         "  --energy-tolerance X     Positive finite SCF energy tolerance (Hartree)\n"
         "  --density-tolerance X    Positive finite SCF density tolerance\n"
         "  --screening-tolerance X  Positive finite Gaussian integral screening threshold\n"
         "  --units angstrom|bohr    XYZ coordinate units (default: angstrom)\n"
         "  --grid-level N          Treutler/Lebedev + NWChem level 0..9 (default 3)\n"
         "  --nonlocal-grid-level N Independent nonlocal quadrature level 0..9\n"
         "  --grid-radial-points N  Radial count for explicit MethodIR reference grid\n"
         "  --grid-polar-points N   Polar count for explicit MethodIR reference grid\n"
         "  --grid-azimuth-points N Azimuth count for explicit MethodIR reference grid\n"
         "  --forces                 Request analytic forces\n"
         "  --json                   Emit machine-readable output\n"
         "\nNative geometry optimize options (default: automatic cheap-to-target):\n"
         "  --stages METHOD,METHOD,...  Explicit ordered stages; final must match --method\n"
         "  --preopt-basis NAME      Gaussian basis for preliminary stages (default: target "
         "basis)\n"
         "  --opt-fmax F             Final max atomic force (Hartree/Bohr; default: 0.0003)\n"
         "  --opt-max-steps N        Max geometry steps per stage (default: 80)\n"
         "  --opt-max-step F         Max per-atom displacement (Bohr; default: 0.35)\n"
         "  --opt-constraint-tol F   Max constraint residual tolerance (Bohr/rad; default: 1e-6)\n"
         "  --freeze-distance I,J[,VAL]  Freeze distance (0-based atoms; VAL in --units)\n"
         "  --freeze-angle I,J,K[,DEG]   Freeze angle I-J-K (0-based atoms; DEG in degrees)\n"
         "  --freeze-dihedral I,J,K,L[,DEG]  Freeze proper dihedral (0-based; DEG in degrees)\n"
         "  --plan-only              Print selected stages; do not initialize a device\n"
         "  --output FILE.xyz        Write final Angstrom XYZ, refusing to overwrite\n";
  out << "Native compiler AD Hessian/HVP options (linked CPU/CUDA AOT; no Python/JIT):\n"
         "  --method-ir FILE.json  Range-separated PBE MethodIR payload (instead of --method)\n"
         "  --direction FILE.json   HVP only: finite natoms-by-3 direction\n"
         "  --directions FILE.json  CPU HVP only: nonempty nrhs-by-natoms-by-3 panel\n"
         "  resources --property hvp --hvp-directions N  Plan a CPU HVP panel by count\n"
         "  --device-budget-bytes N Aggregate response/output device bound (default: 2 GiB)\n"
         "  --integral-budget-bytes N --grid-budget-bytes N --output-budget-bytes N\n"
         "  --response-budget-bytes N --max-nonlocal-pairs N\n"
         "  CPU: --numeric-budget-bytes N --ecp-budget-bytes N --dispersion-budget-bytes N\n"
         "       --host-bytes N [--host-reserve-bytes N] [--headroom-fraction F]\n"
         "       --cpu-packed-eri-budget-bytes N\n"
         "  CPU: --max-eri-primitives N --max-map-terms N --max-d3-pairs N (work caps)\n"
         "  --nonlocal-grid-level N  Treutler/Lebedev level 0..9 for WB97M-V VV10\n"
         "  --nonlocal-grid-radial-points N --nonlocal-grid-polar-points N\n"
         "  --nonlocal-grid-azimuth-points N (specify all three for a separate WB97M-V grid)\n"
         "  --response-rtol F --response-atol F --response-restart N --response-max-iterations N\n"
         "  CPU dense LDA/PBE RKS: --response-recycle-block-size N (2..4)\n"
         "                        --response-sequential (one independent RHS at a time)\n"
         "  --response-cache-precision fp64|fp32-proposal (dense hessian only)\n";
  out << "Native saddle options (CPU B3LYP RKS/UKS; no Python/JIT or preoptimization):\n"
         "  --masses FILE.json       Required ordered positive masses in dalton\n"
         "  --initial-mode FILE.json Optional natoms-by-3 target direction\n"
         "  --max-attempts N         Accepted + rejected steps, at most 100\n"
         "  --energy-change F --gradient-rms F --gradient-max F (Hartree, Hartree/Bohr)\n"
         "  --displacement-rms F --displacement-max F (Angstrom)\n"
         "  --initial-radius F --minimum-radius F --maximum-radius F (Bohr)\n"
         "  --curvature-tolerance F --raw-symmetry-tolerance F (Hartree/Bohr^2)\n"
         "  --minimum-mode-overlap F --minimum-occupied-overlap F --acceptance-ratio F\n"
         "  --max-coordinates N --saddle-budget-bytes N --root-budget-bytes N\n"
         "  --host-bytes N [--host-reserve-bytes N] [--headroom-fraction F]  Qualified CPU "
         "SCF\n"
         "  --occupied-state-budget-bytes N  Opt in to bounded occupied coefficients in final "
         "JSON\n"
         "  --accepted-frame-warm-start  Seed SCF from the last accepted derivative frame\n"
         "  --cold-fock-damping PREFIX WEIGHT BYTES  Bound the first RKS Fock proposal prefix\n"
         "  --progress-json          Stream derivative/accepted-state records to stderr\n"
         "  Final JSON retains failure geometry/raw Hessian; verified frequencies are unscaled "
         "cm^-1\n";
}

int basis_command(int argc, char** argv) {
  if (argc < 3) throw UsageError("basis requires an operation");
  const std::string_view operation = argv[2];
  if (operation == "--help" || operation == "-h" || operation == "help") {
    print_usage(std::cout);
    return 0;
  }
  if (operation != "list") throw UsageError("unknown basis operation: " + std::string(operation));
  if (argc > 4 || (argc == 4 && std::string_view(argv[3]) != "--json"))
    throw UsageError("basis list accepts only the optional --json flag");

  const bool json = argc == 4;
  const auto names = generativeqc::cli::bundled_basis_names();
  if (json) {
    std::cout << "[";
    for (std::size_t index = 0; index < names.size(); ++index) {
      if (index) std::cout << ",";
      std::cout << "\"" << names[index] << "\"";
    }
    std::cout << "]\n";
  } else {
    for (const auto name : names) std::cout << name << '\n';
  }
  return 0;
}

std::string json_escape(std::string_view value);

void print_methods(bool json, bool libxc = false) {
  using generativeqc::methods::generated::kMethodManifest;
  if (json) std::cout << "[\n";
  if (!json) std::cout << "METHOD\tFAMILY\tPROPERTIES\tBATCH\tSTATUS\n";

  bool first = true;
  for (const auto& entry : kMethodManifest) {
    const auto capability = generativeqc::method_capabilities(entry.method);
    if (json) {
      if (!first) std::cout << ",\n";
      std::cout << "  {\"name\":\"" << entry.name << "\",\"family\":\""
                << family_name(capability.family) << "\",\"properties\":[";
      bool first_property = true;
      if (capability.supported_properties & GENERATIVEQC_PROPERTY_ENERGY) {
        std::cout << "\"energy\"";
        first_property = false;
      }
      if (capability.supported_properties & GENERATIVEQC_PROPERTY_FORCES) {
        if (!first_property) std::cout << ",";
        std::cout << "\"forces\"";
      }
      std::cout << "],\"supports_batch\":" << (capability.supports_batch ? "true" : "false")
                << ",\"available\":" << (capability.available ? "true" : "false") << "}";
    } else {
      std::cout << entry.name << '\t' << family_name(capability.family) << '\t'
                << properties(capability.supported_properties) << '\t'
                << (capability.supports_batch ? "yes" : "no") << '\t'
                << (capability.available ? "available" : "unavailable") << '\n';
    }
    first = false;
  }
  if (libxc) {
    for (const auto& entry : generativeqc::cli::method_generated::methods()) {
      if (!entry.name.starts_with("libxc:") && !entry.name.starts_with("libxc-uks:")) continue;
      if (json) {
        if (!first) std::cout << ",\n";
        std::cout << "  {\"name\":\"" << entry.name << "\",\"family\":\"density_functional\","
                  << "\"properties\":[\"energy\"],\"supports_batch\":true,\"available\":true,"
                  << "\"status\":\"available\",\"cpu\":" << (entry.cpu ? "true" : "false")
                  << ",\"cuda\":" << (entry.cuda ? "true" : "false") << ",\"aliases\":[";
        if (entry.spin == 1) std::cout << "\"libxc-rks:" << entry.name.substr(6) << "\"";
        std::cout << "]}";
        first = false;
      } else {
        std::cout << entry.name << "\tdensity_functional\tenergy\tyes\t"
                  << (entry.cuda ? "native preparation checks backend availability" : "CPU only")
                  << '\n';
      }
    }
  }
  if (json) std::cout << "\n]\n";
}

void print_compositions(bool json) {
  const auto kMethods = generativeqc::cli::method_generated::methods();
  if (json)
    std::cout << "[\n";
  else
    std::cout << "METHOD\tSOURCE\tCPU\tCUDA\tSTATUS\n";
  for (std::size_t i = 0; i < kMethods.size(); ++i) {
    const auto& entry = kMethods[i];
    if (json) {
      if (i) std::cout << ",\n";
      std::cout << "  {\"name\":\"" << json_escape(entry.name) << "\","
                << "\"method_ir\":\"" << json_escape(entry.source) << "\","
                << "\"cpu\":" << (entry.cpu ? "true" : "false") << ","
                << "\"cuda\":" << (entry.cuda ? "true" : "false") << ","
                << "\"reason\":\"" << json_escape(entry.reason) << "\"}";
    } else {
      std::cout << entry.name << '\t' << entry.source << '\t' << (entry.cpu ? "yes" : "no") << '\t'
                << (entry.cuda ? "yes" : "no") << '\t'
                << (entry.reason.empty() ? "qualified by native preparation" : entry.reason)
                << '\n';
    }
  }
  if (json) std::cout << "\n]\n";
}

bool is_gfn2(const RunOptions& options) {
  return options.method == GENERATIVEQC_METHOD_GFN1_XTB ||
         options.method == GENERATIVEQC_METHOD_GFN2_XTB;
}

bool is_dft(const RunOptions& options) {
  const auto* entry = generativeqc::methods::generated::find_method(options.method);
  return entry != nullptr && entry->family == GENERATIVEQC_METHOD_FAMILY_DENSITY_FUNCTIONAL;
}

bool is_correlated(const RunOptions& options) {
  const auto* entry = generativeqc::methods::generated::find_method(options.method);
  return entry && (entry->family == GENERATIVEQC_METHOD_FAMILY_COUPLED_CLUSTER ||
                   entry->family == GENERATIVEQC_METHOD_FAMILY_PERTURBATION);
}

/** Choose the model-level candidate; the native prepared target separately
 * resolves this automatic descriptor against actual atoms and population. */
generativeqc_initial_guess_kind automatic_initial_guess(const RunOptions& options) {
  const auto* entry = generativeqc::methods::generated::find_method(options.method);
  const bool restricted = options.composition ? options.composition->spin == 1
                          : is_dft(options)   ? entry->name.ends_with("-rks")
                                              : options.method == GENERATIVEQC_METHOD_RHF;
  const bool fitted_cpu_rhf = options.method == GENERATIVEQC_METHOD_RHF &&
                              options.density_fitting == GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
  if (!restricted || options.backend != GENERATIVEQC_BACKEND_CPU_REFERENCE ||
      options.precision != GENERATIVEQC_PRECISION_FP64 || options.basis_program ||
      (options.density_fitting != GENERATIVEQC_DENSITY_FITTING_NONE && !fitted_cpu_rhf))
    throw UsageError(
        "--initial-guess auto requires a Direct FP64 CPU RHF/RKS or fitted CPU RHF target with "
        "an expandable Gaussian basis");

  const generativeqc_initial_guess_auto_policy request{sizeof(request),
                                                       GENERATIVEQC_ABI_VERSION,
                                                       options.method,
                                                       options.backend,
                                                       options.precision,
                                                       options.density_fitting,
                                                       1,
                                                       0,
                                                       nullptr,
                                                       0};
  std::uint32_t kind{};
  generativeqc::check(generativeqc_initial_guess_default_kind_v1(&request, &kind));
  if (!kind)
    throw UsageError("no native automatic CPU initial-guess provider admits the selected model");
  if (kind != GENERATIVEQC_INITIAL_GUESS_AUTO_HUCKEL_CPU &&
      kind != GENERATIVEQC_INITIAL_GUESS_AUTO_CPU)
    throw std::runtime_error("unexpected native automatic CPU initial-guess descriptor kind");
  return static_cast<generativeqc_initial_guess_kind>(kind);
}

std::string_view representation_name(generativeqc_basis_representation representation) {
  return representation == GENERATIVEQC_BASIS_SPHERICAL ? "spherical" : "cartesian";
}

std::string_view density_fitting_name(generativeqc_density_fitting_mode mode) {
  switch (mode) {
    case GENERATIVEQC_DENSITY_FITTING_NONE:
      return "none";
    case GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE:
      return "cpu";
    case GENERATIVEQC_DENSITY_FITTING_CUDA:
      return "cuda";
    case GENERATIVEQC_DENSITY_FITTING_AUTO:
      return "auto";
    default:
      return "unknown";
  }
}

generativeqc_method_descriptor method_descriptor(
    const RunOptions& options, const generativeqc::System* auxiliary_basis = nullptr) {
  generativeqc_method_descriptor descriptor{};
  descriptor.struct_size = sizeof(descriptor);
  descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
  descriptor.method = options.method;
  descriptor.max_iterations = 100;
  descriptor.diis_history = options.diis_history;
  const auto convergence =
      generativeqc::cli::resolve_scf_convergence(options, is_correlated(options));
  descriptor.energy_tolerance = convergence.energy_tolerance;
  descriptor.density_tolerance = convergence.density_tolerance;
  // Canonical correlated methods require the unscreened reference operator.
  descriptor.screening_tolerance = is_gfn2(options) || is_correlated(options) ? 0.0 : 1.0e-14;
  if (options.exchange_provider == GENERATIVEQC_KS_EXCHANGE_PROVIDER_COSX_V1)
    descriptor.screening_tolerance = 1e-12;
  if (options.max_iterations) descriptor.max_iterations = *options.max_iterations;
  if (options.screening_tolerance) descriptor.screening_tolerance = *options.screening_tolerance;
  descriptor.density_fitting_mode = options.density_fitting;
  descriptor.density_fitting_auxiliary_basis =
      auxiliary_basis == nullptr ? nullptr : auxiliary_basis->get();
  descriptor.density_fitting_relative_threshold = options.density_fitting_threshold;
  descriptor.density_fitting_memory_budget_bytes = options.density_fitting_memory_bytes;
  descriptor.precision_mode = options.precision;
  descriptor.correlation_memory_budget_bytes = options.correlation_memory_bytes;
  descriptor.mp2_denominator_threshold = options.mp2_denominator_threshold;
  descriptor.ccsd_max_iterations = options.ccsd_max_iterations;
  descriptor.ccsd_diis_history = options.ccsd_diis_history;
  descriptor.ccsd_energy_tolerance = options.ccsd_energy_tolerance;
  descriptor.ccsd_residual_tolerance = options.ccsd_residual_tolerance;
  descriptor.ccsd_denominator_threshold = options.ccsd_denominator_threshold;
  descriptor.ccsd_damping = options.ccsd_damping;
  descriptor.ccsd_level_shift = options.ccsd_level_shift;
  descriptor.initial_guess = options.initial_guess.kind ? &options.initial_guess : nullptr;
  return descriptor;
}

RunOptions parse_run(int argc, char** argv,
                     generativeqc::cli::HessianInvocation* resource_derivative = nullptr) {
  if (argc < 3) throw UsageError("run requires an XYZ input path");
  RunOptions options;
  const bool resources = std::string_view(argv[1]) == "resources";
  const bool singlepoint = std::string_view(argv[1]) == "run";
  const bool optimizing = std::string_view(argv[1]) == "optimize";
  const bool hessian = std::string_view(argv[1]) == "hessian" || std::string_view(argv[1]) == "hvp";
  const bool compiler_second_order = hessian || std::string_view(argv[1]) == "saddle";
  if (resources) {
    options.method_name = "rhf";
    options.method = GENERATIVEQC_METHOD_RHF;
  }
  options.input = argv[2];
  bool derivative_limit_explicit = false;
  bool dispersion_memory_explicit = false;

  for (int index = 3; index < argc; ++index) {
    const std::string_view option = argv[index];
    auto value = [&]() -> std::string_view {
      if (++index >= argc) throw UsageError(std::string(option) + " requires a value");
      return argv[index];
    };

    if (option == "--method") {
      std::string selected = lower(std::string(value()));
      if (selected == "ccsd(t)") selected = "rccsd(t)";
      if (selected == "df-ccsd(t)") selected = "df-rccsd(t)";
      options.composition = nullptr;
      if (selected == "gfn1-xtb" || selected == "gfn1") {
        options.method_name = "gfn1-xtb";
        options.method = GENERATIVEQC_METHOD_GFN1_XTB;
      } else if (selected == "gfn2-xtb" || selected == "gfn2") {
        options.method_name = "gfn2-xtb";
        options.method = GENERATIVEQC_METHOD_GFN2_XTB;
      } else if (selected == "rhf") {
        options.method_name = "rhf";
        options.method = GENERATIVEQC_METHOD_RHF;
      } else if (selected == "uhf") {
        options.method_name = "uhf";
        options.method = GENERATIVEQC_METHOD_UHF;
      } else if (const auto* entry = generativeqc::methods::generated::find_method(selected);
                 entry != nullptr) {
        options.method_name = std::string(entry->name);
        options.method = entry->method;
      } else if (const auto* compiled =
                     generativeqc::cli::method_generated::find_method(selected)) {
        options.method_name = std::string(compiled->name);
        options.method = compiled->carrier;
        options.composition = compiled;
      } else {
        throw UsageError("unknown native or compiler MethodIR method selector: " + selected);
      }
    } else if (option == "--basis") {
      options.basis_name = std::string(value());
      if (!generativeqc::cli::is_local_basis(options.basis_name)) {
        options.basis_name = lower(options.basis_name);
        std::replace(options.basis_name.begin(), options.basis_name.end(), '_', '-');
      }
      options.basis_explicit = true;
    } else if (option == "--representation") {
      const std::string selected = lower(std::string(value()));
      if (selected == "cartesian")
        options.representation = GENERATIVEQC_BASIS_CARTESIAN;
      else if (selected == "spherical")
        options.representation = GENERATIVEQC_BASIS_SPHERICAL;
      else
        throw UsageError("--representation must be cartesian or spherical");
      options.representation_explicit = true;
    } else if (option == "--density-fitting") {
      const std::string selected = lower(std::string(value()));
      if (selected == "none")
        options.density_fitting = GENERATIVEQC_DENSITY_FITTING_NONE;
      else if (selected == "cpu")
        options.density_fitting = GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE;
      else if (selected == "cuda")
        options.density_fitting = GENERATIVEQC_DENSITY_FITTING_CUDA;
      else if (selected == "auto")
        options.density_fitting = GENERATIVEQC_DENSITY_FITTING_AUTO;
      else
        throw UsageError("--density-fitting must be none, cpu, cuda, or auto");
      options.density_fitting_explicit = true;
    } else if (option == "--exchange-provider") {
      if (lower(std::string(value())) != "cosx-v1")
        throw UsageError("--exchange-provider must be cosx-v1");
      options.exchange_provider = GENERATIVEQC_KS_EXCHANGE_PROVIDER_COSX_V1;
    } else if (option == "--auxiliary-basis") {
      options.auxiliary_basis_name = std::string(value());
      if (!generativeqc::cli::is_local_basis(options.auxiliary_basis_name)) {
        options.auxiliary_basis_name = lower(options.auxiliary_basis_name);
        std::replace(options.auxiliary_basis_name.begin(), options.auxiliary_basis_name.end(), '_',
                     '-');
      }
      options.auxiliary_basis_explicit = true;
    } else if (option == "--backend") {
      const std::string selected = lower(std::string(value()));
      if (selected == "cpu")
        options.backend = GENERATIVEQC_BACKEND_CPU_REFERENCE;
      else if (selected == "cuda")
        options.backend = GENERATIVEQC_BACKEND_CUDA;
      else
        throw UsageError("--backend must be cpu or cuda");
    } else if (option == "--device-id") {
      options.device_id = parse_int(value(), "device id");
      if (options.device_id < 0) throw UsageError("device id must be non-negative");
    } else if (option == "--charge") {
      options.charge = parse_int(value(), "charge");
    } else if (option == "--multiplicity") {
      options.multiplicity = parse_positive_u32(value(), "multiplicity");
    } else if (option == "--max-iterations") {
      options.max_iterations = parse_positive_u32(value(), "maximum iterations");
    } else if (option == "--diis-history") {
      const int parsed = parse_int(value(), "DIIS history");
      if (parsed < 0) throw UsageError("DIIS history must be non-negative");
      // The native descriptor treats zero as its eight-vector default, not disabled DIIS.
      // Resolve that sentinel before sharing controls with metadata-only planning.
      options.diis_history = parsed == 0 ? 8u : static_cast<std::uint32_t>(parsed);
    } else if (option == "--initial-guess") {
      options.initial_guess_name = lower(std::string(value()));
      const auto& selected = options.initial_guess_name;
      if (selected == "none" || selected == "auto")
        options.initial_guess.kind = 0;
      else if (selected == "hf")
        options.initial_guess.kind = GENERATIVEQC_INITIAL_GUESS_HF;
      else if (selected == "lda")
        options.initial_guess.kind = GENERATIVEQC_INITIAL_GUESS_LDA;
      else if (selected == "minao")
        options.initial_guess.kind = GENERATIVEQC_INITIAL_GUESS_MINAO;
      else if (selected == "huckel")
        options.initial_guess.kind = GENERATIVEQC_INITIAL_GUESS_HUCKEL;
      else
        throw UsageError("--initial-guess must be none, auto, hf, lda, minao, or huckel");
      options.initial_guess_explicit = true;
    } else if (option == "--initial-guess-max-iterations") {
      options.initial_guess.max_iterations =
          parse_positive_u32(value(), "initial-guess iterations");
      options.initial_guess_controls_explicit = true;
    } else if (option == "--initial-guess-bytes") {
      options.initial_guess.maximum_numeric_bytes = parse_bytes(value(), "initial-guess bytes");
      options.initial_guess_controls_explicit = true;
    } else if (resource_derivative && option == "--property") {
      if (!resource_derivative->operation.empty()) throw UsageError("duplicate --property");
      const auto property = value();
      if (property != "hessian" && property != "hvp")
        throw UsageError("resources --property requires hessian or hvp");
      resource_derivative->operation = property;
    } else if (resource_derivative && option == "--hvp-directions") {
      if (resource_derivative->hvp_directions) throw UsageError("duplicate --hvp-directions");
      resource_derivative->hvp_directions = parse_positive_u32(value(), "hvp directions");
    } else if ((singlepoint || resources) && option == "--cpu-packed-eri-budget-bytes") {
      options.cpu_packed_eri_bytes = parse_bytes(value(), "CPU packed ERI bytes");
      if (!options.cpu_packed_eri_bytes)
        throw UsageError("--cpu-packed-eri-budget-bytes must be positive");
    } else if (singlepoint && option == "--cpu-shell-eri-cache-bytes") {
      options.cpu_shell_eri_cache_bytes = parse_bytes(value(), "CPU shell ERI cache bytes");
      if (!options.cpu_shell_eri_cache_bytes)
        throw UsageError("--cpu-shell-eri-cache-bytes must be positive");
    } else if (resource_derivative && option.ends_with("-budget-bytes")) {
      if (!generativeqc::cli::parse_cpu_hessian_byte_limit(*resource_derivative, option, value()))
        throw UsageError("unsupported derivative inventory control: " + std::string(option));
      derivative_limit_explicit = true;
    } else if (resources && option == "--batch") {
      options.batch = parse_positive_u32(value(), "batch");
      if (options.batch > 100000) throw UsageError("resource dry-run batch must be in [1, 100000]");
    } else if (singlepoint && option == "--owned-device-bytes") {
      options.owned_device_bytes = parse_bytes(value(), "owned device bytes");
    } else if ((resources || compiler_second_order || singlepoint) && option == "--host-bytes") {
      options.host_bytes = parse_bytes(value(), "host bytes");
    } else if (resources && option == "--device-bytes") {
      options.device_bytes = parse_bytes(value(), "device bytes");
    } else if (resources && option == "--pinned-host-bytes") {
      options.pinned_host_bytes = parse_bytes(value(), "pinned host bytes");
    } else if ((resources || compiler_second_order || singlepoint) &&
               option == "--host-reserve-bytes") {
      options.host_reserve_bytes = parse_bytes(value(), "host reserve bytes");
    } else if (resources && option == "--device-reserve-bytes") {
      options.device_reserve_bytes = parse_bytes(value(), "device reserve bytes");
    } else if ((resources || compiler_second_order || singlepoint) &&
               option == "--headroom-fraction") {
      const auto text = value();
      const std::string input(text);
      char* end = nullptr;
      options.headroom_fraction = std::strtod(input.c_str(), &end);
      if (input.empty() || end != input.c_str() + input.size() ||
          !std::isfinite(options.headroom_fraction) || options.headroom_fraction < 0 ||
          options.headroom_fraction >= 1)
        throw UsageError("headroom fraction must be finite in [0, 1)");
    } else if (option == "--energy-tolerance") {
      options.energy_tolerance = parse_positive_finite_double(value(), "energy tolerance");
    } else if (option == "--density-tolerance") {
      options.density_tolerance = parse_positive_finite_double(value(), "density tolerance");
    } else if (option == "--screening-tolerance") {
      const auto text = value();
      options.screening_tolerance = text == "0" || text == "0.0"
                                        ? 0.0
                                        : parse_positive_finite_double(text, "screening tolerance");
    } else if (option == "--precision") {
      const auto selected = value();
      if (selected == "fp64")
        options.precision = GENERATIVEQC_PRECISION_FP64;
      else if (selected == "auto")
        options.precision = GENERATIVEQC_PRECISION_AUTO;
      else
        throw UsageError("--precision must be fp64 or auto");
    } else if (option == "--nonlocal-memory-bytes") {
      options.nonlocal_memory_bytes = parse_bytes(value(), "nonlocal memory bytes");
    } else if (option == "--dispersion-memory-bytes") {
      dispersion_memory_explicit = true;
      options.dispersion_memory_bytes = parse_bytes(value(), "dispersion memory bytes");
    } else if (option == "--correlation-memory-bytes") {
      options.correlation_memory_bytes = parse_bytes(value(), "correlation memory bytes");
    } else if (option == "--density-fitting-memory-bytes") {
      options.density_fitting_memory_bytes = parse_bytes(value(), "density fitting memory bytes");
    } else if (option == "--density-fitting-threshold") {
      options.density_fitting_threshold =
          parse_positive_finite_double(value(), "DF metric threshold");
      if (options.density_fitting_threshold >= 1)
        throw UsageError("DF metric threshold must be below one");
    } else if (option == "--mp2-denominator-threshold") {
      options.mp2_denominator_threshold =
          parse_positive_finite_double(value(), "MP2 denominator threshold");
    } else if (option == "--ccsd-max-iterations") {
      options.ccsd_max_iterations = parse_positive_u32(value(), "CCSD maximum iterations");
    } else if (option == "--ccsd-diis-history") {
      const auto parsed = parse_bytes(value(), "CCSD DIIS history");
      if (parsed > std::numeric_limits<std::uint32_t>::max())
        throw UsageError("CCSD DIIS history must fit uint32");
      options.ccsd_diis_history = static_cast<std::uint32_t>(parsed);
    } else if (option == "--ccsd-energy-tolerance") {
      options.ccsd_energy_tolerance =
          parse_positive_finite_double(value(), "CCSD energy tolerance");
    } else if (option == "--ccsd-residual-tolerance") {
      options.ccsd_residual_tolerance =
          parse_positive_finite_double(value(), "CCSD residual tolerance");
    } else if (option == "--ccsd-denominator-threshold") {
      options.ccsd_denominator_threshold =
          parse_positive_finite_double(value(), "CCSD denominator threshold");
    } else if (option == "--ccsd-damping" || option == "--ccsd-level-shift") {
      const auto text = value();
      const auto parsed =
          text == "0" || text == "0.0" ? 0.0 : parse_positive_finite_double(text, option);
      if (option == "--ccsd-damping") {
        if (parsed >= 1) throw UsageError("CCSD damping must be in [0, 1)");
        options.ccsd_damping = parsed;
      } else
        options.ccsd_level_shift = parsed;
    } else if (option == "--units") {
      const std::string selected = lower(std::string(value()));
      if (selected == "angstrom")
        options.input_angstrom = true;
      else if (selected == "bohr")
        options.input_angstrom = false;
      else
        throw UsageError("--units must be angstrom or bohr");
    } else if (option == "--grid-level") {
      if (options.grid_explicit && options.grid.version != 4)
        throw UsageError("--grid-level cannot be combined with legacy tensor-grid counts");
      const auto text = value();
      const auto level = text == "0" ? 0u : parse_positive_u32(text, "grid level");
      if (level > 9) throw UsageError("grid level must be in 0..9");
      options.grid = generativeqc::KsGrid{};
      options.grid.radial_points = level;
      options.grid_explicit = true;
    } else if (option == "--nonlocal-grid-level") {
      const auto text = value();
      const auto level = text == "0" ? 0u : parse_positive_u32(text, "nonlocal grid level");
      if (level > 9) throw UsageError("nonlocal grid level must be in 0..9");
      options.nonlocal_grid = generativeqc::KsGrid{};
      options.nonlocal_grid->radial_points = level;
    } else if (option == "--grid-radial-points") {
      if (options.grid_explicit && options.grid.version == 4)
        throw UsageError("legacy tensor-grid counts cannot be combined with --grid-level");
      if (!options.grid_explicit) options.grid = {1, 64, 12, 24};
      options.grid.radial_points = parse_positive_u32(value(), "grid radial points");
      options.grid_explicit = true;
    } else if (option == "--grid-polar-points") {
      if (options.grid_explicit && options.grid.version == 4)
        throw UsageError("legacy tensor-grid counts cannot be combined with --grid-level");
      if (!options.grid_explicit) options.grid = {1, 64, 12, 24};
      options.grid.angular_polar = parse_positive_u32(value(), "grid polar points");
      options.grid_explicit = true;
    } else if (option == "--grid-azimuth-points") {
      if (options.grid_explicit && options.grid.version == 4)
        throw UsageError("legacy tensor-grid counts cannot be combined with --grid-level");
      if (!options.grid_explicit) options.grid = {1, 64, 12, 24};
      options.grid.angular_azimuth = parse_positive_u32(value(), "grid azimuth points");
      options.grid_explicit = true;
    } else if (optimizing && option == "--stages") {
      options.optimization_stages = std::string(value());
      if (options.optimization_stages.empty()) throw UsageError("--stages must not be empty");
    } else if (optimizing && option == "--preopt-basis") {
      options.preopt_basis_name = std::string(value());
      if (options.preopt_basis_name.empty()) throw UsageError("--preopt-basis requires a name");
      if (!generativeqc::cli::is_local_basis(options.preopt_basis_name)) {
        options.preopt_basis_name = lower(options.preopt_basis_name);
        std::replace(options.preopt_basis_name.begin(), options.preopt_basis_name.end(), '_', '-');
      }
    } else if (optimizing && option == "--opt-fmax") {
      options.optimization_fmax = parse_positive_finite_double(value(), "optimization fmax");
    } else if (optimizing && option == "--opt-max-steps") {
      options.optimization_max_steps = parse_positive_u32(value(), "optimization steps");
    } else if (optimizing && option == "--opt-max-step") {
      options.optimization_max_step =
          parse_positive_finite_double(value(), "optimization max step");
    } else if (optimizing && option == "--opt-constraint-tol") {
      options.optimization_constraint_tolerance =
          parse_positive_finite_double(value(), "optimization constraint tolerance");
    } else if (optimizing && option == "--freeze-distance") {
      options.optimization_constraints.push_back(parse_geometry_constraint(
          value(), RunOptions::GeometryConstraintOption::Kind::Distance, "--freeze-distance"));
    } else if (optimizing && option == "--freeze-angle") {
      options.optimization_constraints.push_back(parse_geometry_constraint(
          value(), RunOptions::GeometryConstraintOption::Kind::Angle, "--freeze-angle"));
    } else if (optimizing && option == "--freeze-dihedral") {
      options.optimization_constraints.push_back(parse_geometry_constraint(
          value(), RunOptions::GeometryConstraintOption::Kind::Dihedral, "--freeze-dihedral"));
    } else if (optimizing && option == "--plan-only") {
      options.optimization_plan_only = true;
    } else if (optimizing && option == "--output") {
      options.optimization_output = std::string(value());
      if (options.optimization_output.empty()) throw UsageError("--output requires a filename");
    } else if (option == "--forces") {
      options.forces = true;
    } else if (option == "--json") {
      options.json = true;
    } else {
      throw UsageError("unknown run option: " + std::string(option));
    }
  }
  if (options.composition && options.owned_device_bytes.has_value())
    throw UsageError("--owned-device-bytes is not supported for named KS preparation");
  if ((options.initial_guess_explicit || options.initial_guess_controls_explicit) && !singlepoint &&
      !resources)
    throw UsageError("initial-guess controls require run or resources");
  if (options.initial_guess_controls_explicit && !options.initial_guess.kind &&
      !options.automatic_initial_guess())
    throw UsageError(
        "initial-guess limits require --initial-guess auto, hf, lda, minao, or huckel");
  if (is_gfn2(options) && options.initial_guess.kind)
    throw UsageError("initial-guess preparation requires a Gaussian HF/DFT method");
  if (is_gfn2(options) && (options.basis_explicit || options.representation_explicit ||
                           options.density_fitting_explicit || options.auxiliary_basis_explicit))
    throw UsageError(
        "GFN2-xTB owns its intrinsic basis; Gaussian-basis and density-fitting flags do not apply");
  if (is_gfn2(options) && options.screening_tolerance)
    throw UsageError("--screening-tolerance requires a Gaussian HF/DFT method");
  if (options.screening_tolerance && *options.screening_tolerance == 0 && !is_correlated(options))
    throw UsageError("screening tolerance must be positive for Gaussian HF/DFT methods");
  if (is_correlated(options) && options.screening_tolerance.value_or(0) != 0)
    throw UsageError("canonical correlated methods require --screening-tolerance 0");
  if (options.auxiliary_basis_explicit &&
      options.density_fitting == GENERATIVEQC_DENSITY_FITTING_NONE)
    throw UsageError("--auxiliary-basis requires density fitting");
  const bool derivative_inventory = resource_derivative && !resource_derivative->operation.empty();
  if (derivative_inventory) {
    resource_derivative->cpu_packed_eri_bytes = options.cpu_packed_eri_bytes;
    options.cpu_packed_eri_bytes = 0;
  }
  if (singlepoint && !options.host_bytes &&
      (options.host_reserve_bytes || options.headroom_fraction != 0))
    throw UsageError("host budget margins require run --host-bytes");
  if ((options.grid_explicit || options.nonlocal_grid || options.cpu_packed_eri_bytes ||
       options.cpu_shell_eri_cache_bytes ||
       options.exchange_provider != GENERATIVEQC_KS_EXCHANGE_PROVIDER_DEFAULT) &&
      !options.composition && is_dft(options)) {
    // A registered carrier may share its public name with a complete compiled
    // composition. Explicit grids must reach that same native scientific owner,
    // while requests without grid controls retain their native defaults.
    if (const auto* compiled =
            generativeqc::cli::method_generated::find_method(options.method_name)) {
      options.composition = compiled;
      options.method = compiled->carrier;
    }
  }
  if (options.exchange_provider != GENERATIVEQC_KS_EXCHANGE_PROVIDER_DEFAULT &&
      (!singlepoint || !options.composition || options.nonlocal_grid ||
       options.backend != GENERATIVEQC_BACKEND_CUDA))
    throw UsageError("--exchange-provider cosx-v1 requires a named CUDA KS single point");
  // A derivative dry-run uses the same native grid as hessian/hvp, even
  // for registered methods that do not have a materialized CLI composition.
  if ((options.grid_explicit || options.nonlocal_grid) && !options.composition &&
      !((compiler_second_order || derivative_inventory) && is_dft(options)))
    throw UsageError("MethodIR grid controls require a generated RKS/UKS composition");
  if (options.nonlocal_grid && std::string_view(argv[1]) != "run")
    throw UsageError("--nonlocal-grid-level currently requires the run command");
  if (singlepoint && options.cpu_packed_eri_bytes &&
      (!options.composition || options.backend != GENERATIVEQC_BACKEND_CPU_REFERENCE ||
       options.density_fitting != GENERATIVEQC_DENSITY_FITTING_NONE ||
       options.precision != GENERATIVEQC_PRECISION_FP64 || options.owned_device_bytes ||
       options.composition->range_omega != 0 || options.composition->nonlocal.variant))
    throw UsageError("packed ERIs require a linked direct FP64 CPU KS program with full-range J/K");
  if (options.cpu_shell_eri_cache_bytes &&
      (!options.composition || options.backend != GENERATIVEQC_BACKEND_CPU_REFERENCE ||
       options.density_fitting != GENERATIVEQC_DENSITY_FITTING_NONE ||
       options.precision != GENERATIVEQC_PRECISION_FP64 || options.owned_device_bytes ||
       options.composition->range_omega != 0 || options.host_bytes || options.cpu_packed_eri_bytes))
    throw UsageError("shell ERIs require direct FP64 CPU KS without packed ERIs or a host lease");
  if (is_dft(options) && !options.composition && !options.grid_explicit) {
    // Registered methods leave ks_options null, so native preparation owns
    // their grid defaults. Keep the metadata-only inventory on that same grid.
    const auto native_grid = generativeqc::dft::default_grid_spec();
    options.grid.version = native_grid.version;
    options.grid.radial_points = native_grid.radial_points;
    options.grid.angular_polar = native_grid.angular_polar;
    options.grid.angular_azimuth = native_grid.angular_azimuth;
  }
  // The explicit compiler consumer owns complete nonlocal Hessian admission;
  // the native KsComposition-only catalog must not stand in for that contract.
  if (options.composition && !compiler_second_order) {
    const bool admitted = options.backend == GENERATIVEQC_BACKEND_CUDA ? options.composition->cuda
                                                                       : options.composition->cpu;
    if (!admitted) {
      const std::string why = options.composition->reason.empty()
                                  ? "no qualified native lowerer on the selected backend"
                                  : std::string(options.composition->reason);
      throw UsageError("MethodIR composition " + options.method_name + " is unavailable: " + why);
    }
  }
  if (options.composition && options.composition->bound_basis) {
    if (options.representation_explicit && options.representation != GENERATIVEQC_BASIS_SPHERICAL)
      throw UsageError("the method's defining basis requires spherical representation");
    if (!options.basis_explicit ||
        lower(options.basis_name) == lower(std::string(options.composition->basis_name))) {
      options.basis_program = options.composition;
      options.basis_name = std::string(options.composition->basis_name);
      options.representation = GENERATIVEQC_BASIS_SPHERICAL;
    }
  }
  if (derivative_limit_explicit && !derivative_inventory)
    throw UsageError("derivative byte limits require resources --property hessian or hvp");
  if (resource_derivative && resource_derivative->hvp_directions &&
      resource_derivative->operation != "hvp")
    throw UsageError("--hvp-directions requires resources --property hvp");
  if (derivative_inventory && dispersion_memory_explicit)
    throw UsageError("derivative resource inventories use --dispersion-budget-bytes");
  if (options.automatic_initial_guess()) {
    if (derivative_inventory)
      throw UsageError("--initial-guess auto is unavailable for derivative inventories");
    options.initial_guess.kind = automatic_initial_guess(options);
  }
  return options;
}

std::string json_escape(std::string_view value);

// Publish the native state-machine result, including bounded fallback, without
// inferring preparation success from the target's convergence or iteration count.
std::string_view initial_guess_outcome_name(std::uint32_t outcome) {
  switch (outcome) {
    case 0:
      return "disabled";
    case 1:
      return "existing_density_bypass";
    case 2:
      return "used";
    case 3:
      return "preparation_failed";
    case 4:
      return "budget_skipped";
    case 5:
      return "target_failed_core_retry";
    default:
      return "unknown";
  }
}

/** Lease and execute one item through the same named KS owner as SDK/Python
 * fleet consumers. The run command still publishes one scalar result or fails
 * before writing output; it never retries without the lease. */
generativeqc::CalculationResult execute_leased_direct_ks(
    generativeqc::Context& context, const generativeqc::System& system,
    generativeqc_method_descriptor method, const RunOptions& options,
    const generativeqc::cli::CpuHostAdmission& admission, generativeqc_property_flags requested,
    std::optional<generativeqc_initial_guess_diagnostic>& guess) {
  const auto& program = *admission.direct_ks_program;
  const auto& grid = options.grid;
  generativeqc_ks_options controls{};
  controls.struct_size = sizeof(controls);
  controls.abi_version = GENERATIVEQC_ABI_VERSION;
  controls.grid_version = grid.version;
  controls.radial_points = grid.radial_points;
  controls.angular_polar = grid.angular_polar;
  controls.angular_azimuth = grid.angular_azimuth;
  controls.partition_iterations = grid.partition_iterations;
  controls.coincident_tolerance = grid.coincident_tolerance;
  controls.tile_points = grid.tile_points;
  controls.force_tile_points = grid.force_tile_points;
  controls.xc_execution_schedule = GENERATIVEQC_XC_EXECUTION_DEVICE_FUSED;
  controls.nonlocal_maximum_bytes = options.nonlocal_memory_bytes;
  method.method = program.carrier;
  method.ks_options = &controls;
  generativeqc_named_ks_descriptor named{};
  named.struct_size = sizeof(named);
  named.abi_version = GENERATIVEQC_ABI_VERSION;
  named.name = program.name.data();
  named.identity = program.identity.data();
  named.dispersion_maximum_bytes = options.dispersion_memory_bytes;
  named.cpu_packed_eri_maximum_bytes = options.cpu_packed_eri_bytes;
  const generativeqc::HostResources pool(admission.effective_limit_bytes);
  const std::array<const generativeqc_system*, 1> raw_systems{system.get()};
  generativeqc_batch* raw_batch{};
  const auto prep_status = generativeqc_batch_prepare_named_ks_with_direct_host_resources_v1(
      context.get(), raw_systems.data(), 1, &method, &named, 0, pool.get(),
      admission.effective_limit_bytes, requested, &raw_batch);
  if (prep_status != GENERATIVEQC_STATUS_SUCCESS)
    throw generativeqc::Error(prep_status, generativeqc_context_get_last_detail(context.get()));
  const std::unique_ptr<generativeqc_batch, decltype(&generativeqc_batch_destroy)> batch(
      raw_batch, generativeqc_batch_destroy);
  const auto lease = pool.snapshot();
  if (lease.owner_count != 1 ||
      lease.retained_bytes + lease.workspace_bytes != admission.peak_bytes)
    throw std::logic_error("Direct CPU KS host lease disagrees with the quoted host inventory");
  std::vector<double> forces(options.forces ? 3 * system.atom_count() : 0, 0.0);
  generativeqc_batch_item_result_descriptor item{};
  item.struct_size = sizeof(item);
  item.abi_version = GENERATIVEQC_ABI_VERSION;
  item.forces = forces.empty() ? nullptr : forces.data();
  item.force_count = static_cast<std::uint32_t>(forces.size());
  generativeqc::check(generativeqc_batch_execute(batch.get(), nullptr, 0, &item, 1));
  if (item.status != GENERATIVEQC_STATUS_SUCCESS) {
    const auto* detail = generativeqc_context_get_last_detail(context.get());
    throw generativeqc::Error(
        item.status, detail && *detail ? detail : generativeqc_status_message(item.status));
  }
  if (!item.converged) generativeqc::check(GENERATIVEQC_STATUS_NOT_CONVERGED);
  if (options.initial_guess.kind) {
    generativeqc_initial_guess_diagnostic diag{};
    diag.struct_size = sizeof(diag);
    diag.abi_version = GENERATIVEQC_ABI_VERSION;
    const auto status = generativeqc_batch_get_initial_guess_diagnostic(batch.get(), 0, &diag);
    if (status == GENERATIVEQC_STATUS_SUCCESS)
      guess = diag;
    else if (status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED)
      generativeqc::check(status);
  }
  return {item.energy,           options.forces ? std::optional(std::move(forces)) : std::nullopt,
          item.iterations,       item.density_rms,
          item.executed_backend, std::nullopt,
          item.density_rms,      item.density_rms};
}

int run(RunOptions options) {
  const std::vector<generativeqc_atom> atoms = read_xyz(options);
  generativeqc::cli::NativeBasisData basis;
  if (!is_gfn2(options) && !options.basis_program) {
    try {
      basis = generativeqc::cli::expand_basis_input(
          options.basis_name, atoms,
          options.representation_explicit ? std::optional(options.representation) : std::nullopt);
      options.representation = basis.representation;
    } catch (const std::invalid_argument& error) {
      throw UsageError(error.what());
    }
  }
  if (options.basis_program) basis.identity = options.basis_program->basis_identity;
  std::optional<generativeqc::cli::CpuHostAdmission> host_admission;
  // Keep ordinary dry runs before context creation. An unsupported host
  // admission request must never initialize a GPU to resolve a guess policy.
  if (options.host_bytes && (!options.initial_guess.kind || options.automatic_initial_guess() ||
                             options.backend != GENERATIVEQC_BACKEND_CPU_REFERENCE))
    host_admission = generativeqc::cli::admit_cpu_host_budget(options, atoms, basis);

  const generativeqc_context_descriptor context_descriptor{sizeof(generativeqc_context_descriptor),
                                                           GENERATIVEQC_ABI_VERSION,
                                                           options.device_id, options.backend};
  generativeqc::Context context(context_descriptor);
  const auto* shells = is_gfn2(options) ? nullptr : basis.shells.data();
  const auto* primitives = is_gfn2(options) ? nullptr : basis.primitives.data();
  const std::uint32_t shell_count =
      is_gfn2(options) ? 0u : static_cast<std::uint32_t>(basis.shells.size());
  const std::uint32_t primitive_count =
      is_gfn2(options) ? 0u : static_cast<std::uint32_t>(basis.primitives.size());
  const generativeqc_system_descriptor system_descriptor{
      sizeof(generativeqc_system_descriptor),
      GENERATIVEQC_ABI_VERSION,
      atoms.data(),
      static_cast<std::uint32_t>(atoms.size()),
      shells,
      shell_count,
      primitives,
      primitive_count,
      options.charge,
      options.multiplicity,
      is_gfn2(options) ? GENERATIVEQC_BASIS_CARTESIAN : options.representation};
  generativeqc::System system =
      options.basis_program
          ? generativeqc::cli::create_method_basis_system(context, atoms, options)
          : generativeqc::cli::make_molecular_system(context, system_descriptor, basis);
  if (options.host_bytes && !host_admission)
    host_admission =
        generativeqc::cli::admit_cpu_host_budget(options, atoms, basis, &context, &system);

  generativeqc::cli::NativeBasisData auxiliary_basis_data;
  std::optional<generativeqc::System> auxiliary_basis;
  if (!is_gfn2(options) && options.auxiliary_basis_explicit) {
    try {
      auxiliary_basis_data = generativeqc::cli::expand_basis_input(
          options.auxiliary_basis_name, atoms,
          !generativeqc::cli::is_local_basis(options.auxiliary_basis_name)
              ? std::optional(options.representation)
              : std::nullopt);
      if (!auxiliary_basis_data.ecp_terms.empty())
        throw UsageError("an auxiliary fitting basis cannot contain ECP potentials");
    } catch (const std::invalid_argument& error) {
      throw UsageError(error.what());
    }
    const generativeqc_system_descriptor auxiliary_descriptor{
        sizeof(generativeqc_system_descriptor),
        GENERATIVEQC_ABI_VERSION,
        atoms.data(),
        static_cast<std::uint32_t>(atoms.size()),
        auxiliary_basis_data.shells.data(),
        static_cast<std::uint32_t>(auxiliary_basis_data.shells.size()),
        auxiliary_basis_data.primitives.data(),
        static_cast<std::uint32_t>(auxiliary_basis_data.primitives.size()),
        options.charge,
        options.multiplicity,
        auxiliary_basis_data.representation};
    auxiliary_basis.emplace(context, auxiliary_descriptor);
  }

  const generativeqc_method_descriptor method =
      method_descriptor(options, auxiliary_basis ? &*auxiliary_basis : nullptr);
  std::unique_ptr<generativeqc_device_resources, decltype(&generativeqc_device_resources_destroy)>
      resources(nullptr, generativeqc_device_resources_destroy);
  if (options.owned_device_bytes) {
    const std::array<generativeqc_device_resource_buffer_v1, 1> capacities{
        {{*options.owned_device_bytes, 4, static_cast<std::uint64_t>(options.device_id), 0, 0, 0}}};
    generativeqc_device_resource_descriptor inventory{};
    inventory.struct_size = sizeof(inventory);
    inventory.abi_version = GENERATIVEQC_ABI_VERSION;
    inventory.buffers = capacities.data();
    inventory.buffer_count = capacities.size();
    inventory.admission = GENERATIVEQC_DEVICE_RESOURCE_NUMERIC_CAP;
    generativeqc_device_resources* owner = nullptr;
    generativeqc::check(generativeqc_device_resources_create(&inventory, &owner));
    resources.reset(owner);
  }
  const generativeqc_property_flags requested =
      GENERATIVEQC_PROPERTY_ENERGY |
      (options.forces ? static_cast<generativeqc_property_flags>(GENERATIVEQC_PROPERTY_FORCES)
                      : generativeqc_property_flags{0});
  std::optional<generativeqc_initial_guess_diagnostic> guess;
  const bool leased_cpu_hf = host_admission && (options.method == GENERATIVEQC_METHOD_RHF ||
                                                options.method == GENERATIVEQC_METHOD_UHF);
  const auto result = [&]() -> generativeqc::CalculationResult {
    if (host_admission && host_admission->direct_ks_program)
      return execute_leased_direct_ks(context, system, method, options, *host_admission, requested,
                                      guess);
    if (leased_cpu_hf) {
      const generativeqc::HostResources pool(host_admission->effective_limit_bytes);
      generativeqc::Calculation calculation(context, system, method, pool);
      const auto lease = pool.snapshot();
      if (lease.owner_count != 1 ||
          lease.retained_bytes + lease.workspace_bytes != host_admission->peak_bytes)
        throw std::logic_error("CPU HF host lease disagrees with the quoted host inventory");
      if (options.forces && !(calculation.supported_properties() & GENERATIVEQC_PROPERTY_FORCES))
        throw UsageError("analytic forces are unavailable for this prepared context");
      auto output = calculation.execute(requested);
      if (options.initial_guess.kind) guess = calculation.initial_guess_diagnostic();
      return output;
    }
    auto calculation = [&]() -> generativeqc::Calculation {
      const auto* row = options.composition;
      if (!row) return {context, system, method, resources.get()};
      if (resources)
        throw UsageError("named KS native preparation does not support --owned-device-bytes");
      const bool cpu_df_budget =
          host_admission &&
          (options.density_fitting == GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE ||
           options.density_fitting == GENERATIVEQC_DENSITY_FITTING_AUTO);
      std::optional<generativeqc::HostResources> df_pool;
      if (cpu_df_budget) df_pool.emplace(host_admission->effective_limit_bytes);
      auto prepared = generativeqc::prepare_named_ks(
          context, system, method, std::string(row->name), options.grid,
          options.nonlocal_memory_bytes, options.dispersion_memory_bytes, row->identity.data(),
          options.nonlocal_grid, options.cpu_packed_eri_bytes,
          cpu_df_budget ? host_admission->effective_limit_bytes : 0, cpu_df_budget ? requested : 0u,
          df_pool ? df_pool->get() : nullptr, options.cpu_shell_eri_cache_bytes,
          options.exchange_provider);
      if (df_pool) {
        const auto lease = df_pool->snapshot();
        if (lease.owner_count != 1 ||
            lease.retained_bytes + lease.workspace_bytes != host_admission->peak_bytes)
          throw std::logic_error("CPU DF KS host lease disagrees with the quoted host inventory");
      }
      return prepared;
    }();
    // The prepared model, provider, backend and geometry own force admission.
    if (options.forces && !(calculation.supported_properties() & GENERATIVEQC_PROPERTY_FORCES))
      throw UsageError(is_dft(options)
                           ? "native CLI DFT forces are not exposed for this prepared context"
                           : "analytic forces are unavailable for this prepared context");
    auto output = calculation.execute(requested);
    if (options.initial_guess.kind) guess = calculation.initial_guess_diagnostic();
    return output;
  }();
  const bool guess_declined =
      options.automatic_initial_guess() && !guess &&
      generativeqc::cli::automatic_preliminary_target_declined(options, atoms, basis);
  if (options.initial_guess.kind && !guess && !guess_declined)
    throw std::runtime_error("native initial-guess execution did not publish its diagnostic");
  std::string_view resolved_guess;
  if (options.automatic_initial_guess() && guess) {
    const auto expected = options.initial_guess.kind == GENERATIVEQC_INITIAL_GUESS_AUTO_HUCKEL_CPU
                              ? GENERATIVEQC_INITIAL_GUESS_HUCKEL
                              : GENERATIVEQC_INITIAL_GUESS_MINAO;
    if (guess->requested_kind != expected)
      throw std::runtime_error("native automatic initial-guess execution changed the provider");
    resolved_guess = expected == GENERATIVEQC_INITIAL_GUESS_HUCKEL ? "huckel" : "minao";
  }
  std::optional<generativeqc_device_resource_diagnostic> resource_diagnostic;
  if (resources) {
    generativeqc_device_resource_diagnostic snapshot{};
    snapshot.struct_size = sizeof(snapshot);
    snapshot.abi_version = GENERATIVEQC_ABI_VERSION;
    generativeqc::check(generativeqc_device_resources_read(resources.get(), &snapshot));
    resource_diagnostic = snapshot;
  }

  std::cout << std::setprecision(17);
  if (options.json) {
    std::cout << "{\"method\":\"" << options.method_name << "\","
              << "\"backend\":\"" << backend_name(result.executed_backend) << "\"";
    if (options.composition)
      std::cout << ",\"method_ir_identity\":\"" << options.composition->identity << "\"";
    if (options.exchange_provider == GENERATIVEQC_KS_EXCHANGE_PROVIDER_COSX_V1)
      std::cout << ",\"exchange_provider\":\"cosx-v1\"";
    if (!is_gfn2(options)) {
      std::cout << ",\"basis\":\"" << json_escape(options.basis_name) << "\","
                << "\"representation\":\"" << representation_name(options.representation)
                << "\",\"density_fitting\":\"" << density_fitting_name(options.density_fitting)
                << "\"";
      if (options.density_fitting != GENERATIVEQC_DENSITY_FITTING_NONE)
        std::cout << ",\"auxiliary_basis\":\""
                  << (options.auxiliary_basis_explicit ? json_escape(options.auxiliary_basis_name)
                                                       : "same-as-orbital")
                  << "\"";
      if (!basis.identity.empty()) std::cout << ",\"basis_identity\":\"" << basis.identity << "\"";
    }
    std::cout << ",\"energy_hartree\":" << result.energy << ","
              << "\"iterations\":" << result.iterations;
    if (host_admission) {
      std::cout << ",\"resource_admission\":{\"modeled_host_peak_bytes\":"
                << host_admission->peak_bytes
                << ",\"effective_host_limit_bytes\":" << host_admission->effective_limit_bytes;
      if (host_admission->direct_ks_program)
        std::cout << ",\"owner\":\"native-direct-cpu-ks-host-lease-v1\"";
      else if (leased_cpu_hf)
        std::cout << ",\"owner\":\"native-cpu-hf-host-lease-v1\"";
      std::cout << "}";
    }
    if (guess) {
      std::cout << ",\"initial_guess\":{\"kind\":\"" << options.initial_guess_name << '"';
      if (!resolved_guess.empty()) std::cout << ",\"resolved_kind\":\"" << resolved_guess << '"';
      std::cout << ",\"outcome\":\"" << initial_guess_outcome_name(guess->outcome)
                << "\",\"outcome_code\":" << guess->outcome
                << ",\"preliminary_iterations\":" << guess->preliminary_iterations
                << ",\"preliminary_fock_builds\":" << guess->preliminary_fock_builds
                << ",\"target_attempts\":" << guess->target_attempts
                << ",\"discarded_target_iterations\":" << guess->discarded_target_iterations
                << ",\"discarded_target_fock_builds\":" << guess->discarded_target_fock_builds
                << ",\"preparation_numeric_capacity\":" << guess->preparation_numeric_capacity
                << ",\"preparation_seconds\":" << guess->preparation_seconds
                << ",\"work_counters_complete\":"
                << (guess->work_counters_complete ? "true" : "false") << "}";
    }
    if (guess_declined)
      std::cout << ",\"initial_guess\":{\"kind\":\"auto\",\"resolved_kind\":\"none\","
                   "\"outcome\":\"target_declined\"}";
    if (resource_diagnostic) {
      const auto& snapshot = *resource_diagnostic;
      std::cout
          << ",\"owned_device_resources\":{\"owner\":\"native-prepared-owner\","
          << "\"device\":" << snapshot.device
          << ",\"numeric_limit_bytes\":" << snapshot.numeric_limit
          << ",\"numeric_live_bytes\":" << snapshot.numeric_live_bytes
          << ",\"numeric_peak_bytes\":" << snapshot.numeric_peak_bytes
          << ",\"allocations\":" << snapshot.allocations
          << ",\"rejected_allocations\":" << snapshot.rejected_allocations
          << ",\"requested_bytes\":"
          << (snapshot.requested_bytes_available ? std::to_string(snapshot.requested_bytes)
                                                 : "null")
          << ",\"provider_reserved_bytes\":" << snapshot.provider_reserved_bytes
          << ",\"capacity_reserved_bytes\":" << snapshot.capacity_reserved_bytes
          << ",\"admission\":\"numeric-cap\""
          << ",\"combined_peak_bytes\":" << snapshot.combined_peak_bytes
          << ",\"complete_plan_peak\":false,"
          << "\"scope\":\"instrumented numeric CUDA buffers and provider reservations, not RSS\"}";
    }
    if (result.forces) {
      std::cout << ",\"forces_hartree_per_bohr\":[";
      for (std::size_t atom = 0; atom < atoms.size(); ++atom) {
        if (atom) std::cout << ",";
        const std::size_t offset = 3 * atom;
        std::cout << "[" << (*result.forces)[offset] << "," << (*result.forces)[offset + 1] << ","
                  << (*result.forces)[offset + 2] << "]";
      }
      std::cout << "]";
    }
    std::cout << "}\n";
  } else {
    std::cout << "method: " << options.method_name << '\n'
              << "backend: " << backend_name(result.executed_backend) << '\n';
    if (options.composition)
      std::cout << "method_ir_identity: " << options.composition->identity << '\n';
    if (options.exchange_provider == GENERATIVEQC_KS_EXCHANGE_PROVIDER_COSX_V1)
      std::cout << "exchange_provider: cosx-v1\n";
    if (!is_gfn2(options)) {
      std::cout << "basis: " << options.basis_name << '\n'
                << "representation: " << representation_name(options.representation) << '\n'
                << "density_fitting: " << density_fitting_name(options.density_fitting) << '\n';
      if (options.density_fitting != GENERATIVEQC_DENSITY_FITTING_NONE)
        std::cout << "auxiliary_basis: "
                  << (options.auxiliary_basis_explicit ? options.auxiliary_basis_name
                                                       : "same-as-orbital")
                  << '\n';
    }
    std::cout << "energy_hartree: " << result.energy << '\n'
              << "iterations: " << result.iterations << '\n';
    if (host_admission)
      std::cout << "modeled_host_peak_bytes: " << host_admission->peak_bytes << '\n'
                << "effective_host_limit_bytes: " << host_admission->effective_limit_bytes << '\n';
    if (guess) {
      std::cout << "initial_guess: " << options.initial_guess_name << '\n';
      if (!resolved_guess.empty())
        std::cout << "initial_guess_resolved_kind: " << resolved_guess << '\n';
      std::cout << "initial_guess_outcome: " << initial_guess_outcome_name(guess->outcome) << '\n'
                << "initial_guess_numeric_capacity_bytes: " << guess->preparation_numeric_capacity
                << '\n';
    }
    if (guess_declined)
      std::cout << "initial_guess: auto\ninitial_guess_resolved_kind: none\n"
                   "initial_guess_outcome: target_declined\n";
    if (result.forces) {
      std::cout << "forces_hartree_per_bohr:\n";
      for (std::size_t atom = 0; atom < atoms.size(); ++atom) {
        const std::size_t offset = 3 * atom;
        std::cout << "  " << atoms[atom].atomic_number << " " << (*result.forces)[offset] << " "
                  << (*result.forces)[offset + 1] << " " << (*result.forces)[offset + 2] << '\n';
      }
    }
  }
  return 0;
}

std::string json_escape(std::string_view value) {
  std::string escaped;
  escaped.reserve(value.size() + 8);
  constexpr char hex[] = "0123456789abcdef";
  for (const unsigned char c : value) {
    switch (c) {
      case '"':
        escaped += "\\\"";
        break;
      case '\\':
        escaped += "\\\\";
        break;
      case '\b':
        escaped += "\\b";
        break;
      case '\f':
        escaped += "\\f";
        break;
      case '\n':
        escaped += "\\n";
        break;
      case '\r':
        escaped += "\\r";
        break;
      case '\t':
        escaped += "\\t";
        break;
      default:
        if (c < 0x20) {
          escaped += "\\u00";
          escaped += hex[(c >> 4) & 0x0f];
          escaped += hex[c & 0x0f];
        } else {
          escaped.push_back(static_cast<char>(c));
        }
    }
  }
  return escaped;
}

// The profile index schema is a JSON object mapping compatibility hashes to
// bundle IDs. Validate the whole document before embedding it in show output.
bool valid_profile_index(std::string_view text) {
  std::size_t position = 0;
  const auto whitespace = [&]() {
    while (position < text.size() && (text[position] == ' ' || text[position] == '\t' ||
                                      text[position] == '\r' || text[position] == '\n'))
      ++position;
  };
  const auto take = [&](char expected) {
    whitespace();
    if (position == text.size() || text[position] != expected) return false;
    ++position;
    return true;
  };
  const auto string = [&]() {
    if (!take('"')) return false;
    while (position < text.size()) {
      const unsigned char character = text[position++];
      if (character == '"') return true;
      if (character < 0x20) return false;
      if (character >= 0x80) {
        const unsigned continuation = character >= 0xf0 ? 3 : character >= 0xe0 ? 2 : 1;
        if (character < 0xc2 || character > 0xf4) return false;
        std::uint32_t codepoint = character & (0x7fu >> (continuation + 1));
        for (unsigned index = 0; index < continuation; ++index) {
          if (position == text.size()) return false;
          const unsigned char next = text[position++];
          if ((next & 0xc0u) != 0x80u) return false;
          codepoint = (codepoint << 6) | (next & 0x3fu);
        }
        const std::uint32_t minimum = continuation == 1   ? 0x80
                                      : continuation == 2 ? 0x800
                                                          : 0x10000;
        if (codepoint < minimum || codepoint > 0x10ffff ||
            (codepoint >= 0xd800 && codepoint <= 0xdfff))
          return false;
        continue;
      }
      if (character != '\\') continue;
      if (position == text.size()) return false;
      const char escape = text[position++];
      if (escape == 'u') {
        for (int digit = 0; digit < 4; ++digit) {
          if (position == text.size() ||
              std::isxdigit(static_cast<unsigned char>(text[position++])) == 0)
            return false;
        }
      } else if (std::string_view("\"\\/bfnrt").find(escape) == std::string_view::npos) {
        return false;
      }
    }
    return false;
  };
  if (!take('{')) return false;
  if (!take('}')) {
    do {
      if (!string() || !take(':') || !string()) return false;
    } while (take(','));
    if (!take('}')) return false;
  }
  whitespace();
  return position == text.size();
}

std::string read_profile_index(const std::filesystem::path& path) {
  std::error_code error;
  if (!std::filesystem::exists(path, error)) {
    if (error) throw std::runtime_error("cannot inspect profile index: " + error.message());
    return "{}";
  }

  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("cannot open profile index: " + path.string());
  std::string content((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
  if (stream.bad()) throw std::runtime_error("cannot read profile index: " + path.string());
  if (!valid_profile_index(content))
    throw std::runtime_error("profile index must be a JSON object mapping strings to strings: " +
                             path.string());
  return content;
}

int profile_show() {
  const auto root = profile_cache_root();
  const auto active = read_profile_index(root / "active.json");
  std::cout << "{\n  \"cache\": \"" << json_escape(root.string()) << "\",\n  \"active\": " << active
            << "\n}\n";
  return 0;
}

class ProfileCacheLock {
 public:
  explicit ProfileCacheLock(const std::filesystem::path& path) {
#if defined(__unix__) || defined(__APPLE__)
    descriptor_ = ::open(path.c_str(), O_CREAT | O_RDWR | O_NOFOLLOW, 0666);
    if (descriptor_ < 0)
      throw std::runtime_error("cannot open profile cache lock: " + path.string());
    if (::flock(descriptor_, LOCK_EX) != 0) {
      ::close(descriptor_);
      descriptor_ = -1;
      throw std::runtime_error("cannot acquire profile cache lock: " + path.string());
    }
#else
    (void)path;
#endif
  }

  ~ProfileCacheLock() {
#if defined(__unix__) || defined(__APPLE__)
    if (descriptor_ >= 0) {
      (void)::flock(descriptor_, LOCK_UN);
      (void)::close(descriptor_);
    }
#endif
  }

  ProfileCacheLock(const ProfileCacheLock&) = delete;
  ProfileCacheLock& operator=(const ProfileCacheLock&) = delete;

 private:
#if defined(__unix__) || defined(__APPLE__)
  int descriptor_{-1};
#endif
};

int profile_clear() {
  const auto root = profile_cache_root();
  std::error_code error;
  std::filesystem::create_directories(root, error);
  if (error) throw std::runtime_error("cannot create profile cache: " + error.message());

  ProfileCacheLock lock(root / ".lock");
  const auto active = root / "active.json";
#if defined(__unix__) || defined(__APPLE__)
  // Never follow a predictable temporary-path symlink or truncate a stale file.
  std::string pattern = (root / "active.json.tmp.XXXXXX").string();
  std::vector<char> name(pattern.begin(), pattern.end());
  name.push_back('\0');
  const int descriptor = ::mkstemp(name.data());
  if (descriptor < 0) throw std::runtime_error("cannot create temporary profile index");
  const std::filesystem::path pending(name.data());
  constexpr std::string_view content = "{}\n";
  std::size_t written = 0;
  while (written < content.size()) {
    const auto count = ::write(descriptor, content.data() + written, content.size() - written);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) {
      (void)::close(descriptor);
      std::filesystem::remove(pending, error);
      throw std::runtime_error("cannot write temporary profile index");
    }
    written += static_cast<std::size_t>(count);
  }
  if (::close(descriptor) != 0) {
    std::filesystem::remove(pending, error);
    throw std::runtime_error("cannot close temporary profile index");
  }
#else
  throw std::runtime_error("profile clear requires POSIX locking and atomic replacement");
  const auto pending = active;
#endif
  std::filesystem::rename(pending, active, error);
  if (error) {
    std::error_code ignored;
    std::filesystem::remove(pending, ignored);
    throw std::runtime_error("cannot activate cleared profile index: " + error.message());
  }
  std::cout << "Local profiles deactivated.\n";
  return 0;
}

int profile_command(int argc, char** argv) {
  if (argc < 3) throw UsageError("profile requires an operation");
  const std::string_view operation = argv[2];
  if (operation == "install" || operation == "export" || operation == "diagnose" ||
      operation == "validate")
    return generativeqc::cli::profile_bundle_command(argc, argv);
  if (argc != 3) throw UsageError("profile show/clear requires exactly one operation");
  if (operation == "--help" || operation == "-h" || operation == "help") {
    print_usage(std::cout);
    return 0;
  }
  if (operation == "show") return profile_show();
  if (operation == "clear") return profile_clear();
  throw UsageError("unknown profile operation: " + std::string(operation));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 1) {
      print_usage(std::cout);
      return 0;
    }

    const std::string_view command = argv[1];
    if (command == "--help" || command == "-h" || command == "help") {
      print_usage(std::cout);
      return 0;
    }
    if (command == "--version" || command == "version") {
      std::cout << "generativeqc " << GENERATIVEQC_CLI_VERSION << " (ABI "
                << GENERATIVEQC_ABI_VERSION << ")\n";
      return 0;
    }
    if (command == "methods") {
      bool json = false, libxc = false, compositions = false;
      for (int index = 2; index < argc; ++index) {
        const std::string_view flag = argv[index];
        if (flag == "--json" && !json)
          json = true;
        else if (flag == "--libxc" && !libxc)
          libxc = true;
        else if (flag == "--compositions" && !compositions)
          compositions = true;
        else
          throw UsageError("methods accepts --json, --libxc or --compositions");
      }
      if (libxc && compositions)
        throw UsageError("--libxc and --compositions are distinct catalogs");
      if (compositions)
        print_compositions(json);
      else
        print_methods(json, libxc);
      return 0;
    }
    if (command == "basis") return basis_command(argc, argv);
    if (command == "saddle") {
      if (argc == 3 &&
          (std::string_view(argv[2]) == "--help" || std::string_view(argv[2]) == "-h")) {
        print_usage(std::cout);
        return 0;
      }
      auto invocation = generativeqc::cli::parse_saddle_invocation(argc, argv);
      std::vector<char*> arguments;
      for (auto& argument : invocation.derivatives.run_arguments)
        arguments.push_back(argument.data());
      const auto options = parse_run(static_cast<int>(arguments.size()), arguments.data());
      return generativeqc::cli::saddle_command(options, read_xyz(options), invocation);
    }
    if (command == "hessian" || command == "hvp") {
      if (argc == 3 &&
          (std::string_view(argv[2]) == "--help" || std::string_view(argv[2]) == "-h")) {
        print_usage(std::cout);
        return 0;
      }
      auto invocation = generativeqc::cli::parse_hessian_invocation(argc, argv);
      std::vector<char*> arguments;
      for (auto& argument : invocation.run_arguments) arguments.push_back(argument.data());
      const auto options = parse_run(static_cast<int>(arguments.size()), arguments.data());
      return generativeqc::cli::hessian_command(options, read_xyz(options), std::move(invocation));
    }
    if (command == "run") {
      if (argc == 3 &&
          (std::string_view(argv[2]) == "--help" || std::string_view(argv[2]) == "-h")) {
        print_usage(std::cout);
        return 0;
      }
      const auto options = parse_run(argc, argv);
      if (options.backend == GENERATIVEQC_BACKEND_CUDA &&
          options.density_fitting != GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE)
        generativeqc::cli::activate_local_profile(argc, argv, options.device_id);
      return run(options);
    }
    if (command == "optimize") {
      if (argc == 3 &&
          (std::string_view(argv[2]) == "--help" || std::string_view(argv[2]) == "-h")) {
        print_usage(std::cout);
        return 0;
      }
      const auto options = parse_run(argc, argv);
      if (!options.optimization_plan_only && options.backend == GENERATIVEQC_BACKEND_CUDA &&
          options.density_fitting != GENERATIVEQC_DENSITY_FITTING_CPU_REFERENCE)
        generativeqc::cli::activate_local_profile(argc, argv, options.device_id);
      return generativeqc::cli::geometry_command(options, read_xyz(options));
    }
    if (command == "profile") return profile_command(argc, argv);
    if (command == "resources") {
      if (argc == 3 &&
          (std::string_view(argv[2]) == "--help" || std::string_view(argv[2]) == "-h")) {
        print_usage(std::cout);
        return 0;
      }
      generativeqc::cli::HessianInvocation derivative;
      const auto options = parse_run(argc, argv, &derivative);
      return generativeqc::cli::resources_command(
          options, read_xyz(options), derivative.operation.empty() ? nullptr : &derivative);
    }

    throw UsageError("unknown command: " + std::string(command) +
                     "; explicit compiler searches use generativeqc-tune");
  } catch (const UsageError& error) {
    std::cerr << "generativeqc: " << error.what() << "\n\n";
    print_usage(std::cerr);
    return 2;
  } catch (const generativeqc::Error& error) {
    std::cerr << "generativeqc: " << error.what() << " (status " << error.status() << ")\n";
    return 1;
  } catch (const std::exception& error) {
    std::cerr << "generativeqc: " << error.what() << '\n';
    return 1;
  }
}
