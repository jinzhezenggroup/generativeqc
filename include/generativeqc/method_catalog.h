#ifndef GENERATIVEQC_METHOD_CATALOG_H
#define GENERATIVEQC_METHOD_CATALOG_H

#include "generativeqc/generativeqc.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @native-contract generativeqc_r2scan3c_basis_record_v1
 * @behavior Return the complete canonical basis DTO owned by the pinned r2SCAN-3c method.
 * @inputs No arguments or context are required; this query is only for the method-specific
 * def2-mTZVPP H-Ar spherical fixed-basis record.
 * @outputs Returns the exact UTF-8 canonical basis JSON embedded from the source catalog,
 * or NULL when the installed method catalog does not contain its matching fixed-basis owner.
 * The DTO carries its ordinary canonical basis identity and provenance; this query does not
 * use or alter the generic bundled basis-pack checksum.
 * @lifetime The immutable NUL-terminated string belongs to the loaded library and remains
 * valid until that library is unloaded.
 * @errors Missing or mismatched method ownership returns NULL; no alternate basis is selected.
 * @execution Synchronous immutable metadata lookup with no context, device, compiler, Python,
 * runtime file access, provider initialization or numerical execution.
 * @units Decimal strings preserve the canonical source values; the record is spherical and
 * basis exponents use inverse Bohr squared.
 */
GENERATIVEQC_API const char* generativeqc_r2scan3c_basis_record_v1(void);

/** @native-contract generativeqc_bound_basis_record_v1
 * @behavior Return the complete canonical basis DTO owned by a basis-bound named KS method.
 * @inputs method_name is a NUL-terminated public named KS selector (for example
 * "r2scan-3c-rks", "r2scan-3c", "gqc-rxn-3c-rks", or "gqc-rxn-3c").
 * @outputs Returns the exact UTF-8 canonical basis JSON embedded from the source catalog,
 * or NULL when method_name is NULL/unknown or does not own a pinned defining orbital basis.
 * The DTO carries its ordinary canonical basis identity, spherical representation, scalar
 * ECP metadata (when defined by the method), and provenance.
 * @lifetime The immutable NUL-terminated string belongs to the loaded library and remains
 * valid until that library is unloaded.
 * @errors NULL, unknown, or non-basis-bound method selectors return NULL; no alternate
 * basis is selected.
 * @execution Synchronous immutable metadata lookup with no context, device, compiler, Python,
 * runtime file access, provider initialization or numerical execution.
 * @units Decimal strings preserve the canonical source values; basis exponents use inverse
 * Bohr squared.
 */
GENERATIVEQC_API const char* generativeqc_bound_basis_record_v1(const char* method_name);

#ifdef __cplusplus
}
#endif

#endif
