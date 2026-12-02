#ifndef GENERATIVEQC_GENERATIVEQC_HPP
#define GENERATIVEQC_GENERATIVEQC_HPP

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "generativeqc/generativeqc.h"
#include "generativeqc/ks_hessian.h"

namespace generativeqc {

/** Exception retaining the native status associated with a failed call. */
/** @native-contract generativeqc::Error
 * @behavior Native failure exception derived from std::runtime_error.
 * @outputs what() retains the supplied message; status() returns its associated
 * generativeqc_status.
 * @lifetime Owns a copied message and status independently of native handles.
 * @errors Constructing the exception can allocate and throw a standard allocation exception.
 */
class Error : public std::runtime_error {
 public:
  /** @native-contract generativeqc::Error::Error
   * @behavior Construct an exception with a native status and copied diagnostic message.
   * @inputs status is preserved verbatim; message is a std::string and may be empty.
   * @lifetime Copies the message, so the source string need not outlive the exception.
   * @errors std::runtime_error construction may throw std::bad_alloc.
   */
  Error(generativeqc_status status, const std::string& message)
      : std::runtime_error(message), status_(status) {}
  /** @native-contract generativeqc::Error::status
   * @behavior Read the native status stored in this exception.
   * @outputs Returns the exact construction status by value.
   * @errors noexcept; does not throw.
   * @execution Const synchronous read; no native handle access.
   */
  [[nodiscard]] generativeqc_status status() const noexcept { return status_; }

 private:
  generativeqc_status status_;
};

/** @native-contract generativeqc::check
 * @behavior Convert a failed C status into Error.
 * @inputs Any native status code; SUCCESS is the only nonthrowing value.
 * @errors Throws Error for non-SUCCESS, using generativeqc_status_message; exception
 * construction may throw std::bad_alloc.
 * @execution Synchronous scalar check; does not execute or query a native owner.
 */
inline void check(generativeqc_status status) {
  if (status != GENERATIVEQC_STATUS_SUCCESS) {
    throw Error(status, generativeqc_status_message(status));
  }
}

/** @native-contract generativeqc::MethodCapabilities
 * @behavior Value snapshot of native method-registry capabilities.
 * @outputs method and family identify the registry entry; supported_properties is a bitmask,
 * available and supports_batch are registry booleans. They do not establish every
 * device/basis/precision combination.
 * @lifetime Self-contained value; default initialization yields zero/false fields and is not a
 * successful query.
 */
struct MethodCapabilities {
  generativeqc_method method{};
  generativeqc_method_family family{};
  generativeqc_property_flags supported_properties{};
  bool available{};
  bool supports_batch{};
};

/** Query the native registry without preparing a system or calculation. */
/** @native-contract generativeqc::method_capabilities
 * @behavior Return an owned registry capability value for a method.
 * @inputs A generated generativeqc_method identifier; no context is required.
 * @outputs Returns MethodCapabilities after internally initializing/copying the C descriptor.
 * @lifetime Returned value owns its scalars; no native resource is retained.
 * @errors Throws Error for unknown method or failed query; ordinary allocation exceptions may
 * propagate.
 * @execution Synchronous registry query; no numerical execution.
 */
inline MethodCapabilities method_capabilities(generativeqc_method method) {
  generativeqc_method_capabilities_descriptor native{
      sizeof(generativeqc_method_capabilities_descriptor), GENERATIVEQC_ABI_VERSION, 0, 0, 0, 0, 0};
  check(generativeqc_method_get_capabilities(method, &native));
  return {native.method, native.family, native.supported_properties, native.available != 0,
          native.supports_batch != 0};
}

/** Resolve only names in the compiled native provider manifest.
 * Compiler-only MethodIR aliases such as pbe0-rks require explicit KS composition. */
/** @native-contract generativeqc::resolve_method
 * @behavior Resolve an exact canonical name in the generated native provider manifest.
 * @inputs canonical_name is a complete string view, with no embedded or trailing NUL.
 * @outputs Returns the native method identifier; this does not establish contextual support.
 * @lifetime Copies the view for the synchronous C query; retains no caller storage.
 * @errors Throws Error with INVALID_ARGUMENT for empty, unknown, or NUL-containing names;
 * string allocation may throw std::bad_alloc.
 * @execution Immutable registry query without numerical execution or a context.
 */
inline generativeqc_method resolve_method(std::string_view canonical_name) {
  if (canonical_name.find('\0') != std::string_view::npos)
    throw Error(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "native method name contains NUL");
  generativeqc_method method{};
  const std::string name(canonical_name);
  check(generativeqc_method_from_name(name.c_str(), &method));
  return method;
}

/** A zero-initialized descriptor with the required ABI header.
 * Method-specific zero fields retain the native default contract. */
/** @native-contract generativeqc::default_method_descriptor
 * @behavior Build a zero-initialized method descriptor for an exact native manifest name.
 * @inputs name obeys resolve_method's complete-string, no-NUL contract.
 * @outputs Sets struct_size, abi_version, and method; all other fields remain zero/null and
 * retain their method-specific native default meaning.
 * @lifetime Returns an owned value and retains no name storage or native handles.
 * @errors Propagates resolve_method's Error or allocation exception; native preparation still
 * validates the completed descriptor, backend, system, and requested properties.
 * @execution Synchronous registry query; no calculation is prepared or executed.
 */
inline generativeqc_method_descriptor default_method_descriptor(std::string_view name) {
  generativeqc_method_descriptor descriptor{};
  descriptor.struct_size = sizeof(descriptor);
  descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
  descriptor.method = resolve_method(name);
  return descriptor;
}

/** @native-contract generativeqc::ResponseResult
 * @behavior Move-only owner of a completed shared CPU GMRES result, including failures
 * such as workspace refusal and iteration exhaustion; convergence must be inspected.
 * @lifetime Owns the C result independently of input callbacks, arrays and contexts.
 * Borrowed data() views expire on destruction. Copying and move assignment are deleted;
 * after move construction only destruction is supported on the source.
 * @errors Construction/query errors throw Error. Destruction/move construction do not throw.
 * @execution Synchronous CPU controller; this class does not supply molecular equations,
 * assert symmetry, or establish a complete native Hessian/HVP endpoint.
 */
class ResponseResult {
 public:
  /** @native-contract generativeqc::ResponseResult::ResponseResult
   * @behavior Execute the shared CPU GMRES owner and retain its immutable result.
   * @inputs A complete current-ABI descriptor obeying the C action/options contracts.
   * @lifetime Borrows inputs only for this call; result arrays are owned by this object.
   * @errors Throws Error on API/callback failure; nonconvergence is a result, not an exception.
   * @execution Synchronous CPU work; no Python, compiler, device or execution context required.
   */
  explicit ResponseResult(const generativeqc_response_gmres_descriptor_v1& descriptor) {
    check(generativeqc_response_solve_v1(&descriptor, &handle_));
  }
  /** @native-contract generativeqc::ResponseResult::~ResponseResult
   * @behavior Release owned solve output; a moved-from object is a no-op.
   * @lifetime Invalidates every borrowed result view; never throws.
   * @execution Synchronous CPU cleanup without numerical callbacks.
   */
  ~ResponseResult() { generativeqc_response_result_destroy(handle_); }
  /** @native-contract generativeqc::ResponseResult::ResponseResult-copy
   * @behavior Copy construction is deleted; result handles have one owner.
   * @errors Copy construction fails at compile time.
   * @execution No executable operation or scientific work exists.
   */
  ResponseResult(const ResponseResult&) = delete;
  /** @native-contract generativeqc::ResponseResult::operator=-copy
   * @behavior Copy assignment is deleted; result ownership cannot be duplicated.
   * @errors Copy assignment fails at compile time.
   * @execution No executable operation or scientific work exists.
   */
  ResponseResult& operator=(const ResponseResult&) = delete;
  /** @native-contract generativeqc::ResponseResult::operator=-move
   * @behavior Move assignment is deleted; transfer ownership by move construction.
   * @errors Move assignment fails at compile time.
   * @execution No executable operation or scientific work exists.
   */
  ResponseResult& operator=(ResponseResult&&) = delete;
  /** @native-contract generativeqc::ResponseResult::ResponseResult-move
   * @behavior Transfer the result owner without executing a solve or copying arrays.
   * @inputs A distinct live or moved-from source wrapper.
   * @lifetime Destination takes ownership; source becomes null and supports destruction only.
   * @errors Nonthrowing.
   * @execution CPU handle transfer; no callbacks, allocations or scientific execution.
   */
  ResponseResult(ResponseResult&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}
  /** @native-contract generativeqc::ResponseResult::data
   * @behavior Borrow the completed solution, convergence/work and optional trace diagnostics.
   * @outputs Returns a view value; its arrays remain owned by this result. Inspect converged
   * and reason independently of successful API completion, including workspace refusal.
   * @lifetime The result must remain live; copy arrays needed after destruction.
   * @errors Throws Error for an invalid handle or failed C view query.
   * @execution Synchronous CPU read without allocation or numerical execution.
   */
  generativeqc_response_result_view_v1 data() const {
    generativeqc_response_result_view_v1 view{};
    view.struct_size = sizeof(view);
    view.abi_version = GENERATIVEQC_ABI_VERSION;
    check(generativeqc_response_result_view_v1_get(handle_, &view));
    return view;
  }

 private:
  generativeqc_response_result* handle_{};
};

/** Move-only context owner; dependent native objects must be destroyed first. */
/** @native-contract generativeqc::Context
 * @behavior Move-constructible RAII context owner; copying is deleted.
 * @lifetime Owns one native context; dependent calculation/batch/correction plans must be
 * destroyed first. Moving transfers the handle; the source has a null handle and is only
 * supported for destruction. No move assignment is provided.
 * @errors Constructors/operations can throw Error for native failure and standard allocation
 * exceptions. Destruction and the move constructor are nonthrowing.
 * @execution Serialize operations and lifetime changes involving the same object/context. RAII
 * does not provide independent thread-safe execution.
 */
class Context {
 public:
  /** @native-contract generativeqc::Context::Context
   * @behavior Construct and own a prepared native context.
   * @inputs Supply an initialized generativeqc_context_descriptor. C descriptor
   * initialization/admission rules apply.
   * @lifetime Copies descriptor options and owns the created context.
   * @errors Throws Error on native validation/preparation failure; no live wrapper is returned.
   * Allocation failures may throw standard exceptions.
   * @execution Synchronous construction; serialize with operations on the same Context.
   * @units Uses C descriptor atomic units: Bohr geometry, Hartree energies and Hartree/Bohr
   * forces; memory limits are bytes.
   */
  explicit Context(const generativeqc_context_descriptor& descriptor) {
    check(generativeqc_context_create(&descriptor, &handle_));
  }
  /** @native-contract generativeqc::Context::~Context
   * @behavior Destroy the owned native context and release resources.
   * @lifetime Owns one native context; dependent calculation/batch/correction plans must be
   * destroyed first. A moved-from object holds NULL and destruction is harmless.
   * @errors Nonthrowing destructor; calls the matching C destroy function.
   * @execution Synchronous; never race destruction with an operation or borrowed-handle use.
   */
  ~Context() { generativeqc_context_destroy(handle_); }
  /** @native-contract generativeqc::Context::Context-copy
   * @behavior Deleted copy operation: native ownership cannot be duplicated.
   * @lifetime Use move construction for exclusive ownership transfer; this declaration cannot
   * be called.
   * @errors Attempting this operation is a compile-time error, not a runtime Error.
   */
  Context(const Context&) = delete;
  /** @native-contract generativeqc::Context::operator=-copy
   * @behavior Deleted copy operation: native ownership cannot be duplicated.
   * @lifetime Use move construction for exclusive ownership transfer; this declaration cannot
   * be called.
   * @errors Attempting this operation is a compile-time error, not a runtime Error.
   */
  Context& operator=(const Context&) = delete;
  /** @native-contract generativeqc::Context::Context-move
   * @behavior Transfer exclusive ownership from other.
   * @inputs An rvalue Context; caller prevents concurrent use or destruction during transfer.
   * @lifetime Destination acquires the native handle and associated metadata; other retains no
   * owning handle. Existing dependent native objects still require their context to remain
   * alive.
   * @errors noexcept; no native preparation is repeated.
   * @execution Synchronous ownership transfer; moved-from operations other than destruction are
   * outside the wrapper contract.
   */
  Context(Context&& other) noexcept : handle_(std::exchange(other.handle_, nullptr)) {}
  /** @native-contract generativeqc::Context::get
   * @behavior Borrow the underlying native handle.
   * @outputs Returns the held pointer, or NULL after move construction.
   * @lifetime Does not transfer ownership; never destroy the returned handle independently.
   * Valid only while the owning wrapper/native resource remains alive.
   * @errors noexcept; does not validate the native handle.
   * @execution Synchronous read; serialize against moves/destruction.
   */
  [[nodiscard]] generativeqc_context* get() const noexcept { return handle_; }

 private:
  generativeqc_context* handle_ = nullptr;
};

/** Move-only owner of copied system data; preparation consumers copy it again. */
/** @native-contract generativeqc::System
 * @behavior Move-constructible RAII system owner; copying is deleted.
 * @lifetime Owns a copied native system. Successful prepared consumers have their own system
 * data. Moving transfers the handle; the source has a null handle and is only supported for
 * destruction. No move assignment is provided.
 * @errors Constructors/operations can throw Error for native failure and standard allocation
 * exceptions. Destruction and the move constructor are nonthrowing.
 * @execution Serialize operations and lifetime changes involving the same object/context. RAII
 * does not provide independent thread-safe execution.
 */
class System {
 public:
  /** @native-contract generativeqc::System::System-named-ks
   * @behavior Create a system using a named composite's exact defining orbital basis.
   * @inputs context is live; atoms are in the method's admitted element domain. name selects
   * a complete basis-bound program. Charge and multiplicity have their ordinary semantics.
   * @lifetime Copies all inputs and owns the system handle.
   * @errors Throws Error for unavailable/basis-unbound methods or failed native validation.
   * @execution Synchronous C API expansion and normalization without Python or file access.
   * @units Coordinates in Bohr, charge in electron-charge units.
   */
  System(Context& context, std::span<const generativeqc_atom> atoms,
         const generativeqc_named_ks_descriptor& name, std::int32_t charge = 0,
         std::uint32_t multiplicity = 1) {
    if (atoms.size() > std::numeric_limits<std::uint32_t>::max())
      throw Error(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "invalid named-system dimensions");
    atom_count_ = static_cast<std::uint32_t>(atoms.size());
    generativeqc_system_descriptor descriptor{};
    descriptor.struct_size = sizeof(descriptor);
    descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
    descriptor.atoms = atoms.data();
    descriptor.atom_count = atom_count_;
    descriptor.charge = charge;
    descriptor.multiplicity = multiplicity;
    const auto status =
        generativeqc_system_create_named_ks_v1(context.get(), &descriptor, &name, &handle_);
    if (status != GENERATIVEQC_STATUS_SUCCESS)
      throw Error(status, generativeqc_context_get_last_detail(context.get()));
  }

  /** @native-contract generativeqc::System::System
   * @behavior Construct and own a prepared native system.
   * @inputs Supply a live Context and initialized generativeqc_system_descriptor. C descriptor
   * initialization/admission rules apply.
   * @lifetime Copies the system buffers; the descriptor may be released after construction.
   * @errors Throws Error on native validation/preparation failure; no live wrapper is returned.
   * Allocation failures may throw standard exceptions.
   * @execution Synchronous construction; serialize with operations on the same Context.
   * @units Uses C descriptor atomic units: Bohr geometry, Hartree energies and Hartree/Bohr
   * forces; memory limits are bytes.
   */
  System(Context& context, const generativeqc_system_descriptor& descriptor)
      : atom_count_(descriptor.atom_count) {
    check(generativeqc_system_create(context.get(), &descriptor, &handle_));
  }
  /** @native-contract generativeqc::System::System-bundled
   * @behavior Expand a compiled bundled basis and own the normalized native system.
   * @inputs A live Context, nonempty native-domain atom span, bundled basis name, ionic charge,
   * positive multiplicity and Cartesian/spherical representation. Embedded NUL names are
   * rejected. Defaults are neutral closed-shell Cartesian. C bundled-constructor rules apply.
   * @lifetime Copies atoms and basis data; input buffers and basis_name need not outlive the
   * constructor. Prepared consumers retain their own system copies.
   * @errors Throws Error for dimension/name/descriptor or native scientific/backend failures;
   * local string allocation may throw standard allocation exceptions. No owner on failure.
   * @execution Synchronous; serialize with other operations on the Context. No Python or I/O.
   * @units Atom coordinates are Bohr, charge is in electron-charge units.
   */
  System(Context& context, std::span<const generativeqc_atom> atoms, std::string_view basis_name,
         std::int32_t charge = 0, std::uint32_t multiplicity = 1,
         generativeqc_basis_representation representation = GENERATIVEQC_BASIS_CARTESIAN) {
    if (atoms.size() > std::numeric_limits<std::uint32_t>::max() ||
        basis_name.find('\0') != std::string_view::npos)
      throw Error(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "invalid bundled system dimensions/name");
    atom_count_ = static_cast<std::uint32_t>(atoms.size());
    const std::string name(basis_name);
    generativeqc_system_descriptor descriptor{};
    descriptor.struct_size = sizeof(descriptor);
    descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
    descriptor.atoms = atoms.data();
    descriptor.atom_count = atom_count_;
    descriptor.charge = charge;
    descriptor.multiplicity = multiplicity;
    descriptor.basis_representation = representation;
    check(generativeqc_system_create_bundled(context.get(), &descriptor, name.c_str(), nullptr,
                                             &handle_));
  }
  /** @native-contract generativeqc::System::System-basis-template
   * @behavior Expand caller-supplied element templates and own the normalized system,
   * retaining general contraction and scalar ECP source-channel semantics.
   * @inputs A live Context, nonempty native-domain atom span, initialized v1 template
   * descriptor, charge, positive multiplicity and Cartesian/spherical representation.
   * The C template-constructor validation and backend/scientific admission rules apply.
   * @lifetime Copies all required atom/basis/ECP data; input arrays may die on return.
   * Prepared consumers retain their own copies after the System is destroyed.
   * @errors Throws Error for dimension/ABI/record errors or native execution preparation
   * failures; native allocation errors retain their mapped status. No owner on failure.
   * @execution Synchronous; serialize with this Context. No I/O, Python or compiler.
   * @units Coordinates and Gaussian/ECP arrays follow the C atomic-unit contracts.
   */
  System(Context& context, std::span<const generativeqc_atom> atoms,
         const generativeqc_basis_template_descriptor_v1& basis, std::int32_t charge = 0,
         std::uint32_t multiplicity = 1,
         generativeqc_basis_representation representation = GENERATIVEQC_BASIS_CARTESIAN) {
    if (atoms.size() > std::numeric_limits<std::uint32_t>::max())
      throw Error(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "invalid template system dimensions");
    atom_count_ = static_cast<std::uint32_t>(atoms.size());
    generativeqc_system_descriptor descriptor{};
    descriptor.struct_size = sizeof(descriptor);
    descriptor.abi_version = GENERATIVEQC_ABI_VERSION;
    descriptor.atoms = atoms.data();
    descriptor.atom_count = atom_count_;
    descriptor.charge = charge;
    descriptor.multiplicity = multiplicity;
    descriptor.basis_representation = representation;
    check(
        generativeqc_system_create_basis_template_v1(context.get(), &descriptor, &basis, &handle_));
  }
  /** @native-contract generativeqc::System::System-ecp
   * @behavior Create an owned scalar-ECP system through the native ECP constructor.
   * @inputs Core counts must match atom_count; scalar term admission follows the C API.
   * @lifetime Copies all basis/core/term arrays; the Context must outlive this owner.
   * @errors Throws Error on invalid dimensions or native preparation/admission failure.
   * @execution Synchronous; serialize operations involving this owner and its Context.
   * @units Coordinates and Gaussian residual terms use atomic units.
   */
  System(Context& context, const generativeqc_system_descriptor& descriptor,
         std::span<const std::int32_t> core_electrons, std::span<const generativeqc_ecp_term> terms)
      : atom_count_(descriptor.atom_count) {
    if (core_electrons.size() != descriptor.atom_count)
      throw Error(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "ECP core count must match atom count");
    check(generativeqc_system_create_ecp(context.get(), &descriptor, core_electrons.data(),
                                         terms.data(), terms.size(), &handle_));
  }
  /** @native-contract generativeqc::System::~System
   * @behavior Destroy the owned native system and release resources.
   * @lifetime Owns a copied native system. Successful prepared consumers have their own system
   * data. A moved-from object holds NULL and destruction is harmless.
   * @errors Nonthrowing destructor; calls the matching C destroy function.
   * @execution Synchronous; never race destruction with an operation or borrowed-handle use.
   */
  ~System() { generativeqc_system_destroy(handle_); }
  /** @native-contract generativeqc::System::System-copy
   * @behavior Deleted copy operation: native ownership cannot be duplicated.
   * @lifetime Use move construction for exclusive ownership transfer; this declaration cannot
   * be called.
   * @errors Attempting this operation is a compile-time error, not a runtime Error.
   */
  System(const System&) = delete;
  /** @native-contract generativeqc::System::operator=-copy
   * @behavior Deleted copy operation: native ownership cannot be duplicated.
   * @lifetime Use move construction for exclusive ownership transfer; this declaration cannot
   * be called.
   * @errors Attempting this operation is a compile-time error, not a runtime Error.
   */
  System& operator=(const System&) = delete;
  /** @native-contract generativeqc::System::System-move
   * @behavior Transfer exclusive ownership from other.
   * @inputs An rvalue System; caller prevents concurrent use or destruction during transfer.
   * @lifetime Destination acquires the native handle and associated metadata; other retains no
   * owning handle. Existing dependent native objects still require their context to remain
   * alive.
   * @errors noexcept; no native preparation is repeated.
   * @execution Synchronous ownership transfer; moved-from operations other than destruction are
   * outside the wrapper contract.
   */
  System(System&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)), atom_count_(other.atom_count_) {}
  /** @native-contract generativeqc::System::get
   * @behavior Borrow the underlying native handle.
   * @outputs Returns the held pointer, or NULL after move construction.
   * @lifetime Does not transfer ownership; never destroy the returned handle independently.
   * Valid only while the owning wrapper/native resource remains alive.
   * @errors noexcept; does not validate the native handle.
   * @execution Synchronous read; serialize against moves/destruction.
   */
  [[nodiscard]] generativeqc_system* get() const noexcept { return handle_; }
  /** @native-contract generativeqc::System::atom_count
   * @behavior Return the copied input atom count.
   * @outputs Returns the construction descriptor atom_count by value; it does not query a
   * native owner.
   * @errors noexcept; no allocation.
   * @execution Const synchronous metadata read; serialize against lifetime changes.
   */
  [[nodiscard]] std::uint32_t atom_count() const noexcept { return atom_count_; }

 private:
  generativeqc_system* handle_ = nullptr;
  std::uint32_t atom_count_{};
};

/** Native calculation values; analytic forces are optional and in Hartree/Bohr. */
/** @native-contract generativeqc::CalculationResult
 * @behavior Self-contained result of a successful Calculation::execute.
 * @outputs energy is total energy; forces is absent unless requested, otherwise flat atom/xyz
 * -dE/dR. iterations and executed_backend report actual work. density_rms and legacy
 * reference_residual alias the native method convergence aggregate. physical_residual_rms is
 * optional separate FDS-SDF RMS; correlation is optional method-specific diagnostics.
 * @lifetime Owns force vectors and copied diagnostics; remains valid after calculation
 * destruction. Default zero initialization alone does not mean a solve succeeded.
 * @units Energy is Hartree and forces Hartree/Bohr; residual meanings remain method-specific,
 * with SCF density-update and physical measures separate.
 */
struct CalculationResult {
  double energy{};
  std::optional<std::vector<double>> forces;
  std::uint32_t iterations{};
  double reference_residual{};
  generativeqc_backend executed_backend{};
  std::optional<generativeqc_correlation_diagnostic> correlation;
  /** Native method convergence aggregate; reference_residual retains its legacy alias. */
  double density_rms{};
  /** Separate physical commutator, absent when the method does not report it. */
  std::optional<double> physical_residual_rms;
};

/** @native-contract generativeqc::HostResources
 * @behavior Own the metadata handle for a shared modeled native host cap.
 * @lifetime Prepared owners retain their leases independently of this handle.
 * @execution Do not race destruction with borrowing or querying the handle.
 */
class HostResources {
 public:
  /** @native-contract generativeqc::HostResources::HostResources
   * @behavior Construct a metadata-only shared host cap.
   * @inputs maximum_bytes is the effective modeled cap; zero is valid.
   * @errors Throws Error if the native handle could not be created.
   * @execution Synchronous; initializes no compute backend.
   */
  explicit HostResources(std::uint64_t maximum_bytes) {
    generativeqc_host_resources* raw = nullptr;
    check(generativeqc_host_resources_create_v1(maximum_bytes, &raw));
    handle_.reset(raw);
  }

  /** @native-contract generativeqc::HostResources::snapshot
   * @behavior Read one coherent modeled-reservation snapshot.
   * @outputs Retained bytes, largest serialized workspace, cap and owner count.
   * @errors Throws Error on native failure or a moved-from object.
   * @execution Safe with native preparation and execution on separate contexts.
   */
  generativeqc_host_resource_snapshot snapshot() const {
    generativeqc_host_resource_snapshot output{};
    output.struct_size = sizeof(output);
    output.abi_version = GENERATIVEQC_ABI_VERSION;
    check(generativeqc_host_resources_snapshot_v1(handle_.get(), &output));
    return output;
  }

  /** @native-contract generativeqc::HostResources::get
   * @behavior Borrow the native metadata handle for synchronous preparation.
   * @outputs A non-owning handle, or NULL after move.
   * @lifetime The wrapper must outlive uses of the borrowed handle.
   */
  const generativeqc_host_resources* get() const noexcept { return handle_.get(); }

 private:
  std::unique_ptr<generativeqc_host_resources, decltype(&generativeqc_host_resources_destroy_v1)>
      handle_{nullptr, generativeqc_host_resources_destroy_v1};
};

/** @native-contract generativeqc::KsDiagnostics
 * @behavior Own the last physical KS summary and iteration history copied by Calculation.
 * @outputs summary carries aggregate diagnostics; iterations contains physical SCF rows in report
 * order.
 * @lifetime Values remain valid independently of the Calculation and its Context.
 * @units Energies are in Hartree; density and residual conventions follow the native records.
 */
struct KsDiagnostics {
  generativeqc_ks_diagnostic summary{};
  std::vector<generativeqc_ks_iteration> iterations;
};

/** Native single-system plan; context must outlive it. Unsupported properties
 * fail before
 * execution, and absent forces are represented explicitly. */
/** @native-contract generativeqc::Calculation
 * @behavior Move-constructible RAII calculation owner; copying is deleted.
 * @lifetime Owns one native calculation; associated Context must outlive execution and
 * destruction. Moving transfers the handle; the source has a null handle and is only supported
 * for destruction. No move assignment is provided.
 * @errors Constructors/operations can throw Error for native failure and standard allocation
 * exceptions. Destruction and the move constructor are nonthrowing.
 * @execution Serialize operations and lifetime changes involving the same object/context. RAII
 * does not provide independent thread-safe execution.
 */
class Calculation {
 public:
  /** @native-contract generativeqc::Calculation::Calculation
   * @behavior Construct and own a prepared native calculation.
   * @inputs Supply a live Context, System and initialized method descriptor. C descriptor
   * initialization/admission rules apply. Optional device resources select native CUDA
   * admission during preparation and execution; unsupported requests fail without retry.
   * @lifetime Copies system/method configuration and retains the context; the System may be
   * destroyed after construction. A supplied resource owner is shared internally, so its
   * metadata handle may be destroyed after construction without detaching retained charges.
   * @errors Throws Error on native validation/preparation failure; no live wrapper is returned.
   * Allocation failures may throw standard exceptions.
   * @execution Synchronous construction; serialize with operations on the same Context.
   * @units Uses C descriptor atomic units: Bohr geometry, Hartree energies and Hartree/Bohr
   * forces; memory limits are bytes.
   */
  Calculation(Context& context, const System& system, const generativeqc_method_descriptor& method,
              const generativeqc_device_resources* resources = nullptr)
      : context_(context.get()),
        atom_count_(system.atom_count()),
        capabilities_(method_capabilities(method.method)) {
    if (resources)
      check(generativeqc_calculation_prepare_with_device_resources(context_, system.get(), &method,
                                                                   resources, &handle_));
    else
      check(generativeqc_calculation_prepare(context_, system.get(), &method, &handle_));
  }
  /** @native-contract generativeqc::Calculation::Calculation-host-resources
   * @behavior Prepare qualified FP64 CPU RHF/UHF (Direct all-electron/ECP or all-electron
   * CPU density-fitted, with admitted preliminary guesses) under a shared host lease.
   * @inputs Supply a live context, system, method descriptor and host cap. The v1 C
   * admission rules apply.
   * @lifetime The lease survives closing the metadata handle and ends with the calculation.
   * The context must outlive the calculation.
   * @errors Throws Error with native detail on capacity or preparation failure.
   * @execution Synchronous; the shared cap serializes workspace across its owners.
   * @units Bytes of modeled capacity; not process RSS or allocator telemetry.
   */
  Calculation(Context& context, const System& system, const generativeqc_method_descriptor& method,
              const HostResources& resources)
      : context_(context.get()),
        atom_count_(system.atom_count()),
        capabilities_(method_capabilities(method.method)) {
    const auto status = generativeqc_calculation_prepare_with_host_resources_v1(
        context_, system.get(), &method, resources.get(), &handle_);
    if (status != GENERATIVEQC_STATUS_SUCCESS)
      throw Error(status, generativeqc_context_get_last_detail(context_));
  }
  /** @native-contract generativeqc::Calculation::Calculation-named-ks
   * @behavior Prepare a complete named KS graph through the native C API.
   * @inputs method supplies the matching spin carrier and solver controls; name supplies
   * a catalog selector, optional exact identity and correction capacity.
   * @lifetime Copies inputs; context must outlive this calculation.
   * @errors Throws Error with native detail on identity, capability or preparation failure.
   * @execution Synchronous preparation, without numerical work in this wrapper.
   */
  Calculation(Context& context, const System& system, const generativeqc_method_descriptor& method,
              const generativeqc_named_ks_descriptor& name)
      : context_(context.get()),
        atom_count_(system.atom_count()),
        capabilities_(method_capabilities(method.method)) {
    const auto status = generativeqc_calculation_prepare_named_ks_v1(context_, system.get(),
                                                                     &method, &name, &handle_);
    if (status != GENERATIVEQC_STATUS_SUCCESS)
      throw Error(status, generativeqc_context_get_last_detail(context_));
  }
  /** @native-contract generativeqc::Calculation::~Calculation
   * @behavior Destroy the owned native calculation and release resources.
   * @lifetime Owns one native calculation; associated Context must outlive execution and
   * destruction. A moved-from object holds NULL and destruction is harmless.
   * @errors Nonthrowing destructor; calls the matching C destroy function.
   * @execution Synchronous; never race destruction with an operation or borrowed-handle use.
   */
  ~Calculation() { generativeqc_calculation_destroy(handle_); }
  /** @native-contract generativeqc::Calculation::Calculation-copy
   * @behavior Deleted copy operation: native ownership cannot be duplicated.
   * @lifetime Use move construction for exclusive ownership transfer; this declaration cannot
   * be called.
   * @errors Attempting this operation is a compile-time error, not a runtime Error.
   */
  Calculation(const Calculation&) = delete;
  /** @native-contract generativeqc::Calculation::operator=-copy
   * @behavior Deleted copy operation: native ownership cannot be duplicated.
   * @lifetime Use move construction for exclusive ownership transfer; this declaration cannot
   * be called.
   * @errors Attempting this operation is a compile-time error, not a runtime Error.
   */
  Calculation& operator=(const Calculation&) = delete;
  /** @native-contract generativeqc::Calculation::Calculation-move
   * @behavior Transfer exclusive ownership from other.
   * @inputs An rvalue Calculation; caller prevents concurrent use or destruction during
   * transfer.
   * @lifetime Destination acquires the native handle and associated metadata; other retains no
   * owning handle. Existing dependent native objects still require their context to remain
   * alive.
   * @errors noexcept; no native preparation is repeated.
   * @execution Synchronous ownership transfer; moved-from operations other than destruction are
   * outside the wrapper contract.
   */
  Calculation(Calculation&& other) noexcept
      : context_(other.context_),
        handle_(std::exchange(other.handle_, nullptr)),
        atom_count_(other.atom_count_),
        capabilities_(other.capabilities_) {}
  /** @native-contract generativeqc::Calculation::supported_properties
   * @behavior Query the exact prepared method/backend/system property contract.
   * @inputs The live Calculation owner; no execution is requested.
   * @outputs Returns context-qualified energy/force property bits by value.
   * @lifetime The returned flags are independent of the owner; the native handle
   * remains borrowed by this wrapper during the call.
   * @errors Throws Error if the native context query fails.
   * @execution Synchronous, Python-free; serialize against execute/destruction.
   */
  [[nodiscard]] generativeqc_property_flags supported_properties() const {
    generativeqc_property_flags properties{};
    check(generativeqc_calculation_get_supported_properties_v1(handle_, &properties));
    return properties;
  }

  /** @native-contract generativeqc::Calculation::ks_diagnostics
   * @behavior Copy the last completed KS summary and its physical iteration history.
   * @inputs Live Calculation; non-KS or execution without a completed record returns nullopt.
   * @outputs Owns the summary and all history rows; no native buffers remain borrowed.
   * @lifetime The result survives later execution and owner destruction.
   * @errors Throws Error on query failure other than NOT_IMPLEMENTED; allocation can throw.
   * @execution Synchronous; serialize with execution and destruction of the same owner.
   * @units Energies in Hartree; see native descriptor for density and residual semantics.
   */
  [[nodiscard]] std::optional<KsDiagnostics> ks_diagnostics() const {
    KsDiagnostics result;
    result.summary.struct_size = sizeof(result.summary);
    result.summary.abi_version = GENERATIVEQC_ABI_VERSION;
    const auto status =
        generativeqc_calculation_get_ks_diagnostic(handle_, &result.summary, nullptr, 0);
    if (status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED) return std::nullopt;
    check(status);
    result.iterations.resize(result.summary.history_count);
    for (auto& record : result.iterations) {
      record.struct_size = sizeof(record);
      record.abi_version = GENERATIVEQC_ABI_VERSION;
    }
    if (!result.iterations.empty())
      check(generativeqc_calculation_get_ks_diagnostic(
          handle_, &result.summary, result.iterations.data(), result.summary.history_count));
    return result;
  }

  /** @native-contract generativeqc::Calculation::initial_guess_diagnostic
   * @behavior Copy the most recent native preliminary-density diagnostic.
   * @inputs A live Calculation; no preparation or execution is requested.
   * @outputs Returns an owned scalar record, or nullopt when no record exists.
   * Preparation failure/budget refusal is recorded separately from target SCF
   * convergence; an absent record must not be interpreted as successful preparation.
   * @lifetime The returned value survives the calculation and subsequent execution.
   * @errors Throws Error on query failure other than NOT_IMPLEMENTED.
   * @execution Synchronous and Python-free; serialize against execute/destruction.
   * @units Numeric capacity is bytes; preparation time is seconds.
   */
  [[nodiscard]] std::optional<generativeqc_initial_guess_diagnostic> initial_guess_diagnostic()
      const {
    generativeqc_initial_guess_diagnostic diagnostic{};
    diagnostic.struct_size = sizeof(diagnostic);
    diagnostic.abi_version = GENERATIVEQC_ABI_VERSION;
    const auto status = generativeqc_calculation_get_initial_guess_diagnostic(handle_, &diagnostic);
    if (status == GENERATIVEQC_STATUS_NOT_IMPLEMENTED) return std::nullopt;
    check(status);
    return diagnostic;
  }

  /** @native-contract generativeqc::Calculation::execute
   * @behavior Run a prepared method and return a value result.
   * @inputs properties defaults to ENERGY; nonzero supported flag combinations are required.
   * FORCES requests 3*N internally owned doubles; omitting it performs the C energy-only path.
   * @outputs Returns CalculationResult only on a successful solve and supported diagnostic
   * queries. Optional physical residual/correlation remain absent when no record is supplied.
   * @lifetime Returned values own their buffers. This wrapper retains the Context, and
   * execution updates its native result state.
   * @errors Throws Error on unsupported/zero properties, failed execution (including
   * NOT_CONVERGED), or failed SCF diagnostic queries except NOT_IMPLEMENTED. Correlation copy
   * failure leaves correlation absent. No partially filled result is returned; allocation
   * exceptions propagate.
   * @execution Synchronous; serialize calls involving the same owner/context, including queries
   * and destruction. No concurrent execute/query or destroy/use is supported.
   * @units Energy Hartree, forces -dE/dR Hartree/Bohr, atom-major xyz order.
   */
  CalculationResult execute(generativeqc_property_flags properties = GENERATIVEQC_PROPERTY_ENERGY) {
    CalculationResult result;
    if (!properties || (properties & ~supported_properties()))
      throw Error(GENERATIVEQC_STATUS_NOT_IMPLEMENTED, "requested method property is unsupported");
    if (properties & GENERATIVEQC_PROPERTY_FORCES) result.forces.emplace(atom_count_ * 3);
    generativeqc_result_descriptor output{
        sizeof(generativeqc_result_descriptor),
        GENERATIVEQC_ABI_VERSION,
        0,
        result.forces ? result.forces->data() : nullptr,
        result.forces ? static_cast<std::uint32_t>(result.forces->size()) : 0,
        0,
        0,
        0,
        0,
        GENERATIVEQC_BACKEND_CPU_REFERENCE};
    const auto status = generativeqc_calculation_execute(handle_, &output);
    if (status != GENERATIVEQC_STATUS_SUCCESS)
      throw Error(status, generativeqc_context_get_last_detail(context_));
    result.energy = output.energy;
    result.iterations = output.iterations;
    result.reference_residual = output.density_rms;
    result.density_rms = output.density_rms;
    result.executed_backend = output.executed_backend;
    generativeqc_scf_diagnostic scf_diagnostic{sizeof(generativeqc_scf_diagnostic),
                                               GENERATIVEQC_ABI_VERSION, 0, 0};
    const auto scf_status = generativeqc_calculation_get_scf_diagnostic(handle_, &scf_diagnostic);
    if (scf_status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED) {
      check(scf_status);
      result.physical_residual_rms = scf_diagnostic.physical_residual_rms;
    }
    generativeqc_correlation_diagnostic diagnostic{};
    diagnostic.struct_size = sizeof(diagnostic);
    diagnostic.abi_version = GENERATIVEQC_ABI_VERSION;
    if (generativeqc_calculation_get_correlation_diagnostic(handle_, &diagnostic) ==
        GENERATIVEQC_STATUS_SUCCESS)
      result.correlation = diagnostic;
    return result;
  }

 private:
  generativeqc_context* context_{};
  generativeqc_calculation* handle_{};
  std::uint32_t atom_count_{};
  MethodCapabilities capabilities_;
};

/** One input-indexed fleet result with independent success and diagnostics. */
/** @native-contract generativeqc::BatchItemResult
 * @behavior Input-indexed outcome from Batch::execute.
 * @outputs status and converged determine scientific success. energy, iterations,
 * energy_change, density_rms and executed_backend copy native scalars. bucket_id is scheduling
 * metadata; warm_start_used/warm_start_fallback describe warm attempts. physical_residual_rms
 * and correlation are optional diagnostics. forces holds flat atom/xyz values for success and
 * is cleared for failed items.
 * @lifetime Owns its vector/optional records independently of the Batch. Default fields do not
 * represent a completed execution.
 * @errors Per-item failure is represented by status; Batch::execute may separately throw a
 * whole-call/query Error.
 * @units energy and energy_change Hartree, forces -dE/dR Hartree/Bohr. density_rms is the
 * legacy method-dependent convergence aggregate; physical_residual_rms is separate.
 */
struct BatchItemResult {
  generativeqc_status status{GENERATIVEQC_STATUS_INTERNAL_ERROR};
  double energy{};
  std::vector<double> forces;
  std::uint32_t iterations{};
  double energy_change{};
  double density_rms{};
  bool converged{};
  generativeqc_backend executed_backend{GENERATIVEQC_BACKEND_CPU_REFERENCE};
  std::uint32_t bucket_id{};
  bool warm_start_used{};
  bool warm_start_fallback{};
  std::optional<double> physical_residual_rms;
  std::optional<generativeqc_correlation_diagnostic> correlation;
};

/** CUDA DF value/J/K plan evidence; peaks exclude generated-force staging. */
/** @native-contract generativeqc::DensityFittingMetricDiagnostic
 * @behavior Copied CUDA DF conditioning and allocation evidence.
 * @outputs bucket_id/system_index identify the diagnostic owner. effective_rank and
 * absolute_threshold describe retained metric modes; condition_number describes conditioning.
 * solver_device_workspace_bytes/solver_host_workspace_bytes report solver workspace;
 * device_resident_bytes/host_resident_bytes retained numeric payload;
 * peak_device_bytes/peak_host_bytes planned peaks. auxiliary_tile is the auxiliary-index tile
 * extent; streamed marks streaming.
 * @lifetime Self-contained scalar record; no device allocation or batch handle is retained.
 * @units *_bytes are bytes; indices/rank/tile are dimensionless counts. Threshold follows the
 * Coulomb-metric eigenvalue scale; condition_number is dimensionless. Peak evidence excludes
 * generated-force staging.
 */
struct DensityFittingMetricDiagnostic {
  std::uint32_t bucket_id{};
  std::uint32_t system_index{};
  std::uint64_t effective_rank{};
  double absolute_threshold{};
  double condition_number{};
  std::uint64_t solver_device_workspace_bytes{};
  std::uint64_t solver_host_workspace_bytes{};
  std::uint64_t device_resident_bytes{};
  std::uint64_t peak_device_bytes{};
  std::uint64_t host_resident_bytes{};
  std::uint64_t peak_host_bytes{};
  std::uint64_t auxiliary_tile{};
  bool streamed{};
};

/** Move-only ragged-batch owner whose Context outlives it. */
/** @native-contract generativeqc::Batch
 * @behavior Move-constructible RAII batch owner; copying is deleted.
 * @lifetime Owns one native batch; associated Context must outlive execution and destruction.
 * Moving transfers the handle; the source has a null handle and is only supported for
 * destruction. No move assignment is provided.
 * @errors Constructors/operations can throw Error for native failure and standard allocation
 * exceptions. Destruction and the move constructor are nonthrowing.
 * @execution Serialize operations and lifetime changes involving the same object/context. RAII
 * does not provide independent thread-safe execution.
 */
class Batch {
 public:
  /** @native-contract generativeqc::Batch::Batch
   * @behavior Construct and own a prepared native batch.
   * @inputs Supply a live Context, a nonempty span of nonnull System pointers, initialized
   * method descriptor and batch flags. C descriptor initialization/admission rules apply.
   * Optional device resources select native CUDA admission for the entire fleet; unsupported
   * requests fail without an unbudgeted retry.
   * @lifetime Copies every system and method configuration; the span and source Systems may be
   * destroyed after construction. Retains the context and shares any supplied resource owner;
   * the frontend resource metadata handle may be destroyed after construction.
   * @errors Throws Error on native failure; no live wrapper is returned. Batch also rejects a
   * null System element before preparation; allocation failures may throw standard exceptions.
   * @execution Synchronous construction; serialize with operations on the same Context.
   * @units Uses C descriptor atomic units: Bohr geometry, Hartree energies and Hartree/Bohr
   * forces; memory limits are bytes.
   */
  Batch(Context& context, std::span<const System* const> systems,
        const generativeqc_method_descriptor& method,
        generativeqc_batch_flags flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
        const generativeqc_device_resources* resources = nullptr)
      : atom_counts_(systems.size()) {
    const auto handles = batch_system_handles(systems);
    if (resources)
      check(generativeqc_batch_prepare_with_device_resources(
          context.get(), handles.data(), static_cast<std::uint32_t>(handles.size()), &method, flags,
          resources, &handle_));
    else
      check(generativeqc_batch_prepare(context.get(), handles.data(),
                                       static_cast<std::uint32_t>(handles.size()), &method, flags,
                                       &handle_));
  }

  /** @native-contract generativeqc::Batch::prepare_named_ks
   * @behavior Prepare a batch using the native named KS graph and correction catalog.
   * @inputs Live context, nonempty systems, solver controls, named selector and optional
   * exact MethodIR identity; optional resources select retained CUDA admission.
   * An optional CPU DF host limit in the named descriptor binds fleet capacity
   * and the allowed replay properties.
   * @outputs Returns the owning native Batch.
   * @lifetime Native preparation copies inputs and shares supplied resources; the context
   * must outlive the batch. Descriptors and their pointer fields are borrowed only here.
   * @errors Invalid inputs or native refusal throw Error; no unbudgeted or alternate retry.
   * @execution Synchronous preparation and ordinary native batch replay.
   * @units Geometry in Bohr, energies in Hartree and capacities in bytes.
   */
  static Batch prepare_named_ks(
      Context& context, std::span<const System* const> systems,
      const generativeqc_method_descriptor& method, const generativeqc_named_ks_descriptor& name,
      generativeqc_batch_flags flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS,
      const generativeqc_device_resources* resources = nullptr) {
    Batch batch;
    batch.atom_counts_.resize(systems.size());
    const auto handles = batch.batch_system_handles(systems);
    const auto count = static_cast<std::uint32_t>(handles.size());
    if (resources)
      check(generativeqc_batch_prepare_named_ks_with_device_resources_v1(
          context.get(), handles.data(), count, &method, &name, flags, resources, &batch.handle_));
    else
      check(generativeqc_batch_prepare_named_ks_v1(context.get(), handles.data(), count, &method,
                                                   &name, flags, &batch.handle_));
    return batch;
  }

  /** @native-contract generativeqc::Batch::prepare_named_ks_with_direct_host_resources
   * @behavior Own a named Direct CPU KS batch under a shared host lease.
   * @inputs Live CPU context, named systems, solver controls, host pool, a local byte cap
   * no greater than INT64_MAX and ENERGY or ENERGY | FORCES. Force budgets require KS export.
   * @outputs Returns the owning batch. An energy-only owner cannot replay forces.
   * @lifetime Copies inputs and shares the ledger; destroying resources does not close the batch.
   * The context must outlive the returned Batch.
   * @errors Throws Error on invalid input, unqualified program or insufficient capacity;
   * no alternate retry is attempted.
   * @execution Synchronous preparation; replay serializes with other users of the pool's scratch.
   * @units Coordinate lengths in Bohr, energies in Hartree, forces in Hartree/Bohr and caps in
   * bytes.
   */
  static Batch prepare_named_ks_with_direct_host_resources(
      Context& context, std::span<const System* const> systems,
      const generativeqc_method_descriptor& method, const generativeqc_named_ks_descriptor& name,
      const HostResources& resources, std::uint64_t maximum_bytes,
      generativeqc_property_flags properties,
      generativeqc_batch_flags flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS) {
    Batch batch;
    batch.atom_counts_.resize(systems.size());
    const auto handles = batch.batch_system_handles(systems);
    check(generativeqc_batch_prepare_named_ks_with_direct_host_resources_v1(
        context.get(), handles.data(), static_cast<std::uint32_t>(handles.size()), &method, &name,
        flags, resources.get(), maximum_bytes, properties, &batch.handle_));
    return batch;
  }

  /** @native-contract generativeqc::Batch::prepare_with_host_resources
   * @behavior Own a qualified FP64 CPU RHF/UHF batch under a shared host lease.
   * @inputs Live CPU context, validated systems, HF method descriptor (Direct all-electron
   * or scalar ECP, or all-electron CPU density-fitted, plus admitted preliminary guesses),
   * host pool, local byte cap <= INT64_MAX, and ordinary HF batch flags.
   * @outputs Returns the owning batch covering energy and analytic force replay.
   * @lifetime Copies inputs and shares the ledger; destroying resources does not close the batch.
   * The context must outlive the returned Batch.
   * @errors Throws Error with native detail on invalid input, unqualified method, or short
   * capacity; no alternate retry is attempted.
   * @execution Synchronous preparation; replay serializes with other users of the pool's scratch.
   * @units Coordinate lengths in Bohr, energies in Hartree, forces in Hartree/Bohr, caps in bytes.
   */
  static Batch prepare_with_host_resources(
      Context& context, std::span<const System* const> systems,
      const generativeqc_method_descriptor& method, const HostResources& resources,
      std::uint64_t maximum_bytes,
      generativeqc_batch_flags flags = GENERATIVEQC_BATCH_ENABLE_WARM_STARTS) {
    Batch batch;
    batch.atom_counts_.resize(systems.size());
    const auto handles = batch.batch_system_handles(systems);
    const auto status = generativeqc_batch_prepare_with_host_resources_v1(
        context.get(), handles.data(), static_cast<std::uint32_t>(handles.size()), &method, flags,
        resources.get(), maximum_bytes, &batch.handle_);
    if (status != GENERATIVEQC_STATUS_SUCCESS)
      throw Error(status, generativeqc_context_get_last_detail(context.get()));
    return batch;
  }

  /** @native-contract generativeqc::Batch::~Batch
   * @behavior Destroy the owned native batch and release resources.
   * @lifetime Owns one native batch; associated Context must outlive execution and destruction.
   * A moved-from object holds NULL and destruction is harmless.
   * @errors Nonthrowing destructor; calls the matching C destroy function.
   * @execution Synchronous; never race destruction with an operation or borrowed-handle use.
   */
  ~Batch() { generativeqc_batch_destroy(handle_); }
  /** @native-contract generativeqc::Batch::Batch-copy
   * @behavior Deleted copy operation: native ownership cannot be duplicated.
   * @lifetime Use move construction for exclusive ownership transfer; this declaration cannot
   * be called.
   * @errors Attempting this operation is a compile-time error, not a runtime Error.
   */
  Batch(const Batch&) = delete;
  /** @native-contract generativeqc::Batch::operator=-copy
   * @behavior Deleted copy operation: native ownership cannot be duplicated.
   * @lifetime Use move construction for exclusive ownership transfer; this declaration cannot
   * be called.
   * @errors Attempting this operation is a compile-time error, not a runtime Error.
   */
  Batch& operator=(const Batch&) = delete;
  /** @native-contract generativeqc::Batch::Batch-move
   * @behavior Transfer exclusive ownership from other.
   * @inputs An rvalue Batch; caller prevents concurrent use or destruction during transfer.
   * @lifetime Destination acquires the native handle and associated metadata; other retains no
   * owning handle. Existing dependent native objects still require their context to remain
   * alive.
   * @errors noexcept; no native preparation is repeated.
   * @execution Synchronous ownership transfer; moved-from operations other than destruction are
   * outside the wrapper contract.
   */
  Batch(Batch&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)),
        atom_counts_(std::move(other.atom_counts_)) {}

  /** @native-contract generativeqc::Batch::size
   * @behavior Return the number of original input systems.
   * @outputs Returns copied atom-count-vector size as std::size_t.
   * @errors noexcept; no native query/allocation.
   * @execution Synchronous read; serialize against lifetime changes.
   */
  [[nodiscard]] std::size_t size() const noexcept { return atom_counts_.size(); }

  /** @native-contract generativeqc::Batch::ks_hessian
   * @behavior Compute the raw CUDA KS Hessian from the item's current accepted SCF state.
   * @inputs Original input index, disjoint output span of exactly (3*N)^2 doubles, and
   * optional bounded response controls. Execute the batch successfully first.
   * @outputs Row-major matrix in the span and a detached work receipt as the return value.
   * @errors Throws Error on native failure; output remains unchanged.
   * @lifetime Borrows only for the synchronous call; serialize batch and context operations.
   * @units Matrix in Hartree/Bohr^2; capacities in bytes.
   */
  generativeqc_ks_hessian_receipt_v2 ks_hessian(
      std::size_t index, std::span<double> output,
      const generativeqc_ks_hessian_options_v2* options = nullptr) {
    generativeqc_ks_hessian_options_v2 defaults{};
    if (!options) check(generativeqc_ks_hessian_default_options_v2(&defaults));
    generativeqc_ks_hessian_receipt_v2 receipt{};
    receipt.struct_size = sizeof(receipt);
    receipt.abi_version = GENERATIVEQC_ABI_VERSION;
    check(generativeqc_ks_hessian_cuda_v2(handle_, index, options ? options : &defaults, nullptr, 0,
                                          output.data(), output.size(), &receipt));
    return receipt;
  }

  /** @native-contract generativeqc::Batch::ks_hvp
   * @behavior Apply the CUDA KS Hessian without constructing a dense matrix.
   * @inputs Original input index, finite direction and disjoint output spans of exactly 3*N
   * doubles each, and optional bounded response controls. Execute the batch first.
   * @outputs Atom-major Cartesian action and a detached work receipt as the return value.
   * @errors Throws Error on native failure or empty direction; output remains unchanged.
   * @lifetime Borrows only for the synchronous call; serialize batch and context operations.
   * @units Hartree/Bohr^2 action on the supplied direction; capacities in bytes.
   */
  generativeqc_ks_hessian_receipt_v2 ks_hvp(
      std::size_t index, std::span<const double> direction, std::span<double> output,
      const generativeqc_ks_hessian_options_v2* options = nullptr) {
    if (direction.empty())
      throw Error(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "CUDA KS HVP requires a direction");
    generativeqc_ks_hessian_options_v2 defaults{};
    if (!options) check(generativeqc_ks_hessian_default_options_v2(&defaults));
    generativeqc_ks_hessian_receipt_v2 receipt{};
    receipt.struct_size = sizeof(receipt);
    receipt.abi_version = GENERATIVEQC_ABI_VERSION;
    check(generativeqc_ks_hessian_cuda_v2(handle_, index, options ? options : &defaults,
                                          direction.data(), direction.size(), output.data(),
                                          output.size(), &receipt));
    return receipt;
  }

  /** @native-contract generativeqc::Batch::ks_cpu_hessian
   * @behavior Compute the raw CPU KS Hessian from the item's current accepted SCF state.
   * @inputs Original input index, disjoint output span of exactly (3*N)^2 doubles, and
   * initialized CPU options identifying the accepted system. Execute the batch first.
   * @outputs Row-major matrix and a detached work receipt as the return value.
   * @errors Throws Error on native failure; output remains unchanged, with no fallback.
   * @lifetime Borrows only for the synchronous call; serialize batch and context operations.
   * @units Matrix in Hartree/Bohr^2; capacities in bytes.
   */
  generativeqc_ks_host_hessian_receipt_v1 ks_cpu_hessian(
      std::size_t index, std::span<double> output,
      const generativeqc_ks_host_hessian_options_v1& options) {
    generativeqc_ks_host_hessian_receipt_v1 receipt{};
    receipt.struct_size = sizeof(receipt);
    receipt.abi_version = GENERATIVEQC_ABI_VERSION;
    check(generativeqc_ks_hessian_cpu_v1(handle_, index, &options, nullptr, 0, output.data(),
                                         output.size(), &receipt));
    return receipt;
  }

  /** @native-contract generativeqc::Batch::ks_cpu_hessian_recycled
   * @behavior Compute a raw LDA/PBE CPU RKS Hessian with recycled RHS groups and Cartesian or
   * real-spherical AOs; PBE may include linked D3(BJ).
   * @inputs Same options and output as ks_cpu_hessian, plus a group size between two and four.
   * @outputs Row-major matrix and a detached work receipt.
   * @errors Throws Error on refusal without changing output; never substitutes another schedule.
   * @lifetime Vectors are local to one group on one accepted state.
   * @units Matrix in Hartree/Bohr^2; capacities in bytes.
   */
  generativeqc_ks_host_hessian_receipt_v1 ks_cpu_hessian_recycled(
      std::size_t index, std::span<double> output,
      const generativeqc_ks_host_hessian_options_v1& options, std::size_t block_size) {
    generativeqc_ks_host_hessian_receipt_v1 receipt{};
    receipt.struct_size = sizeof(receipt);
    receipt.abi_version = GENERATIVEQC_ABI_VERSION;
    check(generativeqc_ks_hessian_cpu_recycled_v1(handle_, index, &options, block_size,
                                                  output.data(), output.size(), &receipt));
    return receipt;
  }

  /** @native-contract generativeqc::Batch::ks_cpu_hessian_sequential
   * @behavior Compute a raw LDA/PBE CPU RKS Hessian with one independent CPKS solve at a time.
   * @inputs Same accepted state, options and dense output as ks_cpu_hessian. Supports Cartesian
   * and real-spherical AOs, with linked PBE-D3(BJ) correction when prepared.
   * @outputs Row-major matrix and a detached work receipt.
   * @errors Throws Error on refusal without changing output; never substitutes another schedule.
   * @lifetime Borrows only for the synchronous call; serialize batch and context operations.
   * @units Matrix in Hartree/Bohr^2; capacities in bytes.
   */
  generativeqc_ks_host_hessian_receipt_v1 ks_cpu_hessian_sequential(
      std::size_t index, std::span<double> output,
      const generativeqc_ks_host_hessian_options_v1& options) {
    generativeqc_ks_host_hessian_receipt_v1 receipt{};
    receipt.struct_size = sizeof(receipt);
    receipt.abi_version = GENERATIVEQC_ABI_VERSION;
    check(generativeqc_ks_hessian_cpu_sequential_v1(handle_, index, &options, output.data(),
                                                    output.size(), &receipt));
    return receipt;
  }

  /** @native-contract generativeqc::Batch::ks_cpu_hvp
   * @behavior Apply the CPU KS Hessian without constructing a dense matrix.
   * @inputs Original input index, finite direction and disjoint output spans of exactly 3*N
   * doubles each, and initialized CPU options identifying the accepted system.
   * @outputs Atom-major Cartesian action and a detached work receipt as the return value.
   * @errors Throws Error on native failure or empty direction; output remains unchanged.
   * @lifetime Borrows only for the synchronous call; serialize batch and context operations.
   * @units Hartree/Bohr^2 action on the supplied direction; capacities in bytes.
   */
  generativeqc_ks_host_hessian_receipt_v1 ks_cpu_hvp(
      std::size_t index, std::span<const double> direction, std::span<double> output,
      const generativeqc_ks_host_hessian_options_v1& options) {
    if (direction.empty())
      throw Error(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "CPU KS HVP requires a direction");
    generativeqc_ks_host_hessian_receipt_v1 receipt{};
    receipt.struct_size = sizeof(receipt);
    receipt.abi_version = GENERATIVEQC_ABI_VERSION;
    check(generativeqc_ks_hessian_cpu_v1(handle_, index, &options, direction.data(),
                                         direction.size(), output.data(), output.size(), &receipt));
    return receipt;
  }

  /** @native-contract generativeqc::Batch::ks_cpu_hvp_batch
   * @behavior Apply one accepted CPU KS Hessian to multiple independent Cartesian directions.
   * @inputs Same state and options as ks_cpu_hvp; disjoint packed input and output spans with
   * equal sizes and one or more complete 3*N directions for N atoms.
   * @outputs Direction-major actions and a detached aggregate work receipt.
   * @errors Throws Error on malformed or failed requests without changing output.
   * @lifetime Synchronous; serialize batch and context operations.
   * @units Hartree/Bohr^2 action on each supplied direction; capacities in bytes.
   */
  generativeqc_ks_host_hessian_receipt_v1 ks_cpu_hvp_batch(
      std::size_t index, std::span<const double> directions, std::span<double> output,
      const generativeqc_ks_host_hessian_options_v1& options) {
    generativeqc_ks_host_hessian_receipt_v1 receipt{};
    receipt.struct_size = sizeof(receipt);
    receipt.abi_version = GENERATIVEQC_ABI_VERSION;
    check(generativeqc_ks_hvp_cpu_batch_v1(handle_, index, &options, directions.data(),
                                           directions.size(), output.data(), output.size(),
                                           &receipt));
    return receipt;
  }

  /** @native-contract generativeqc::Batch::ks_cpu_hvp_batch_minimum_bytes
   * @behavior Quote an action panel directly from the accepted CPU KS item.
   * @inputs Original item index, positive direction count, and expected geometry/options
   * as for ks_cpu_hvp_batch.
   * @outputs Width-one reservation floor, including complete action publication.
   * @errors Throws Error if the accepted item or budget is inadmissible.
   * @lifetime Synchronous; serialize batch and context operations.
   * @execution Borrows the native normalized sources; does not run SCF or response.
   * @units Capacity in bytes; direction count is dimensionless.
   */
  std::size_t ks_cpu_hvp_batch_minimum_bytes(
      std::size_t index, std::size_t directions,
      const generativeqc_ks_host_hessian_options_v1& options) {
    std::size_t minimum{};
    check(generativeqc_ks_hvp_cpu_prepared_minimum_bytes_v1(handle_, index, directions, &options,
                                                            &minimum));
    return minimum;
  }

  /** @native-contract generativeqc::Batch::execute
   * @behavior Run the fleet and return input-ordered per-item results.
   * @inputs coordinates is empty to reuse all prepared geometries, or has size() optional
   * vectors. nullopt selects that item's prepared geometry; a supplied vector has exactly 3*N
   * Bohr values in atom/xyz order. Pass compute_forces=false for energy-only preparation.
   * @outputs Returns a vector of BatchItemResult with one status per input. Force vectors
   * are empty for energy-only calls and failures. The wrapper also queries per-item SCF
   * and correlation records.
   * @lifetime Temporary coordinate buffers are borrowed during the synchronous call; returned
   * vectors own all copied output.
   * @errors Throws Error for wrong outer coordinate count, whole-call native failure, or
   * diagnostic-query failure other than NOT_IMPLEMENTED. Individual scientific statuses do not
   * by themselves throw. Standard allocation exceptions may propagate; no partial result vector
   * is returned on exception.
   * @execution Synchronous; serialize calls involving the same owner/context, including queries
   * and destruction. No concurrent execute/query or destroy/use is supported.
   * @units Coordinates Bohr, energies/energy_change Hartree, forces -dE/dR Hartree/Bohr.
   */
  std::vector<BatchItemResult> execute(
      const std::vector<std::optional<std::vector<double>>>& coordinates = {},
      bool compute_forces = true) {
    if (!coordinates.empty() && coordinates.size() != size()) {
      throw Error(GENERATIVEQC_STATUS_INVALID_ARGUMENT,
                  "coordinate list does not match batch size");
    }
    std::vector<generativeqc_batch_input_descriptor> inputs;
    if (!coordinates.empty()) {
      inputs.resize(size());
      for (std::size_t i = 0; i < size(); ++i) {
        inputs[i] = {sizeof(generativeqc_batch_input_descriptor), GENERATIVEQC_ABI_VERSION,
                     coordinates[i] ? coordinates[i]->data() : nullptr,
                     coordinates[i] ? static_cast<std::uint32_t>(coordinates[i]->size()) : 0};
      }
    }

    std::vector<BatchItemResult> results(size());
    std::vector<generativeqc_batch_item_result_descriptor> native(size());
    for (std::size_t i = 0; i < size(); ++i) {
      if (compute_forces) results[i].forces.resize(static_cast<std::size_t>(atom_counts_[i]) * 3);
      native[i] = {sizeof(generativeqc_batch_item_result_descriptor),
                   GENERATIVEQC_ABI_VERSION,
                   GENERATIVEQC_STATUS_INTERNAL_ERROR,
                   0.0,
                   compute_forces ? results[i].forces.data() : nullptr,
                   static_cast<std::uint32_t>(results[i].forces.size()),
                   0,
                   0.0,
                   0.0,
                   0,
                   GENERATIVEQC_BACKEND_CPU_REFERENCE,
                   0,
                   0,
                   0};
    }
    check(generativeqc_batch_execute(handle_, inputs.empty() ? nullptr : inputs.data(),
                                     static_cast<std::uint32_t>(inputs.size()), native.data(),
                                     static_cast<std::uint32_t>(native.size())));
    for (std::size_t i = 0; i < size(); ++i) {
      results[i].status = native[i].status;
      results[i].energy = native[i].energy;
      results[i].iterations = native[i].iterations;
      results[i].energy_change = native[i].energy_change;
      results[i].density_rms = native[i].density_rms;
      results[i].converged = native[i].converged != 0;
      results[i].executed_backend = native[i].executed_backend;
      results[i].bucket_id = native[i].bucket_id;
      results[i].warm_start_used = native[i].warm_start_used != 0;
      results[i].warm_start_fallback = native[i].warm_start_fallback != 0;
      generativeqc_scf_diagnostic diagnostic{sizeof(generativeqc_scf_diagnostic),
                                             GENERATIVEQC_ABI_VERSION, 0, 0};
      const auto status = generativeqc_batch_get_scf_diagnostic(handle_, i, &diagnostic);
      if (status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED) {
        check(status);
        results[i].physical_residual_rms = diagnostic.physical_residual_rms;
      }
      generativeqc_correlation_diagnostic correlation{};
      correlation.struct_size = sizeof(correlation);
      correlation.abi_version = GENERATIVEQC_ABI_VERSION;
      const auto correlation_status =
          generativeqc_batch_get_correlation_diagnostic(handle_, i, &correlation);
      if (correlation_status == GENERATIVEQC_STATUS_SUCCESS)
        results[i].correlation = correlation;
      else if (correlation_status != GENERATIVEQC_STATUS_NOT_IMPLEMENTED)
        check(correlation_status);
      if (native[i].status != GENERATIVEQC_STATUS_SUCCESS) results[i].forces.clear();
    }
    return results;
  }

  /** @native-contract generativeqc::Batch::clear_warm_starts
   * @behavior Discard all retained batch warm seeds.
   * @outputs Later execution cannot reuse cleared snapshots; exported result values are
   * unaffected.
   * @lifetime Mutates only the owned batch warm-state cache.
   * @errors Throws Error if the native clear fails.
   * @execution Synchronous; serialize calls involving the same owner/context, including queries
   * and destruction. No concurrent execute/query or destroy/use is supported.
   */
  void clear_warm_starts() { check(generativeqc_batch_clear_warm_starts(handle_)); }

  /** @native-contract generativeqc::Batch::set_warm_start_updates
   * @behavior Freeze or resume replacement of retained warm seeds.
   * @inputs enabled=false freezes current seeds; true advances them after successful execution.
   * @outputs Does not create or discard existing snapshots.
   * @lifetime Setting persists on this batch until changed or destroyed.
   * @errors Throws Error if the native setting call fails.
   * @execution Synchronous; serialize calls involving the same owner/context, including queries
   * and destruction. No concurrent execute/query or destroy/use is supported.
   */
  void set_warm_start_updates(bool enabled) {
    check(generativeqc_batch_set_warm_start_updates(handle_, enabled ? 1 : 0));
  }

  /** Return CUDA DF metric/allocation records from the most recent execution. */
  /** @native-contract generativeqc::Batch::last_density_fitting_metric_diagnostics
   * @behavior Return copied latest CUDA DF metric/allocation records.
   * @outputs Queries count, allocates that many rows, copies them and returns
   * DensityFittingMetricDiagnostic values. When no record exists the native query returns
   * NOT_IMPLEMENTED, which this wrapper throws as Error.
   * @lifetime Returned values own their scalars; caller must serialize both count and copy
   * against execution/destruction.
   * @errors Throws Error on either native query failure or count changing between queries;
   * allocation exceptions propagate.
   * @execution Synchronous; serialize calls involving the same owner/context, including queries
   * and destruction. No concurrent execute/query or destroy/use is supported.
   * @units Byte/rank/threshold/conditioning semantics are those of
   * DensityFittingMetricDiagnostic; peaks exclude generated-force staging.
   */
  std::vector<DensityFittingMetricDiagnostic> last_density_fitting_metric_diagnostics() const {
    std::uint32_t count = 0;
    check(generativeqc_batch_get_last_density_fitting_metric_diagnostics(handle_, nullptr, 0,
                                                                         &count));
    std::vector<generativeqc_density_fitting_metric_diagnostic> native(count);
    std::uint32_t written = 0;
    check(generativeqc_batch_get_last_density_fitting_metric_diagnostics(handle_, native.data(),
                                                                         count, &written));
    if (written != count) {
      throw Error(GENERATIVEQC_STATUS_INTERNAL_ERROR,
                  "CUDA DF metric diagnostic count changed during copy");
    }
    std::vector<DensityFittingMetricDiagnostic> result;
    result.reserve(count);
    for (const auto& input : native) {
      result.push_back({input.bucket_id, input.system_index, input.effective_rank,
                        input.absolute_threshold, input.condition_number,
                        input.solver_device_workspace_bytes, input.solver_host_workspace_bytes,
                        input.device_resident_bytes, input.peak_device_bytes,
                        input.host_resident_bytes, input.peak_host_bytes, input.auxiliary_tile,
                        input.streamed != 0});
    }
    return result;
  }

 private:
  Batch() = default;

  std::vector<const generativeqc_system*> batch_system_handles(
      std::span<const System* const> systems) {
    std::vector<const generativeqc_system*> handles(systems.size());
    for (std::size_t index = 0; index < systems.size(); ++index) {
      if (!systems[index])
        throw Error(GENERATIVEQC_STATUS_INVALID_ARGUMENT, "null system in batch");
      handles[index] = systems[index]->get();
      atom_counts_[index] = systems[index]->atom_count();
    }
    return handles;
  }

  generativeqc_batch* handle_ = nullptr;
  std::vector<std::uint32_t> atom_counts_;
};

}  // namespace generativeqc

#endif
