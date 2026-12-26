#ifndef GENERATIVEQC_C_API_MLIP_CUDA_H
#define GENERATIVEQC_C_API_MLIP_CUDA_H

/*
 * Model-agnostic GenerativeQC Native CUDA MLIP C ABI (zero LibTorch).
 *
 * Every MLIP compiled by GenerativeQC's Array API -> TensorIR -> Dynamic CUDA
 * pipeline (DPA4C, DPA4, DPA3, or any custom Array-API potential) exports
 * these five C symbols from its standalone shared library (<model>.so).
 * External MD engines such as LAMMPS / Kokkos load any compiled model via
 * dlopen without model-specific headers or Python/PyTorch dependencies.
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GQC_MLIP_CUDA_ABI_VERSION 1u

/** Capability bitmask reported by gqc_mlip_cuda_info_t::capabilities. */
enum {
  GQC_MLIP_CUDA_CAP_DEVICE_EVAL = 1u << 0,
  GQC_MLIP_CUDA_CAP_HOST_EVAL = 1u << 1,
  GQC_MLIP_CUDA_CAP_VIRIAL = 1u << 2,
  GQC_MLIP_CUDA_CAP_ATOM_ENERGY = 1u << 3,
  GQC_MLIP_CUDA_CAP_CUDA_GRAPH = 1u << 4,
  GQC_MLIP_CUDA_CAP_CHARGE_SPIN = 1u << 5,
  /** Runtime supports one-shot GPU 3D cell-list -> radial-bucketed CSR directly from d_x. */
  GQC_MLIP_CUDA_CAP_CELL_AUTO = 1u << 6
};

/** Neighbor-list memory layout selector for gqc_mlip_cuda_nlist_view_t. */
enum {
  /** 2D row-major matrix indexed by atom i = d_ilist ? d_ilist[ii] : ii: neighbors[i * neigh_stride
     + jj]. */
  GQC_MLIP_NLIST_LAYOUT_ROW_MAJOR = 0,
  /** 2D column-major matrix (Kokkos LayoutLeft) indexed by atom i: neighbors[jj * neigh_stride +
     i]. */
  GQC_MLIP_NLIST_LAYOUT_COL_MAJOR = 1,
  /** Pre-built CSR arrays: d_row_ptr[inum + 1] and d_col_idx[n_edges]. */
  GQC_MLIP_NLIST_LAYOUT_CSR = 2,
  /** One-shot GPU 3D cell-list -> radial-bucketed CSR built directly from d_x[0..nall) inside the
     compiled runtime (ignores d_ilist/d_numneigh/d_neighbors/d_row_ptr; optional skin in
     milli-Angstrom may be passed via neigh_stride, e.g. 1000 = 1.0 A, 0 = 0.0 A). */
  GQC_MLIP_NLIST_LAYOUT_CELL_AUTO = 3
};

/** Immutable compile-time metadata exported by a compiled MLIP library. */
typedef struct gqc_mlip_cuda_info_t {
  uint32_t abi_version;
  uint32_t capabilities;
  double rcut_angstrom;
  int32_t n_types;
  const char* const* type_names;
  const char* model_id;
  const char* architecture;
  const char* precision_mode;
  uint64_t weights_bytes;
  const char* weights_sha256;
} gqc_mlip_cuda_info_t;

/**
 * Device-resident neighbor list and atomic configuration view.
 *
 * Designed for zero-copy handoff from LAMMPS/Kokkos CUDA views or any
 * GPU-resident molecular dynamics engine. All coordinates are in Angstrom;
 * energies are returned in eV, forces in eV/Angstrom, and virial in eV
 * (LAMMPS symmetric convention: xx, yy, zz, xy, xz, yz).
 */
typedef struct gqc_mlip_cuda_nlist_view_t {
  int32_t nlocal;
  int32_t nall;
  int32_t inum;
  /** Device array [inum] mapping neighbor-list row ii -> atom index i (may be NULL if identity). */
  const int32_t* d_ilist;
  /** Device array [nlocal] giving neighbor count for each atom index i = d_ilist[ii]. */
  const int32_t* d_numneigh;
  /** Device 2D neighbor array (ROW_MAJOR / COL_MAJOR) or CSR col_idx (CSR layout). */
  const int32_t* d_neighbors;
  /** Device CSR row_ptr [inum + 1] when neigh_layout == GQC_MLIP_NLIST_LAYOUT_CSR; NULL otherwise.
   */
  const int32_t* d_row_ptr;
  /** Leading stride for 2D layouts, or total edge count E for CSR layout. */
  int32_t neigh_stride;
  /** One of GQC_MLIP_NLIST_LAYOUT_*. */
  int32_t neigh_layout;
  /** Bitmask applied to raw neighbor entries (e.g. LAMMPS NEIGHMASK = 0x3FFFFFFF; 0 means no mask).
   */
  int32_t neigh_mask;
  /** Device coordinates [nall, 3] in Angstrom (double* if x_is_f32 == 0, float* if x_is_f32 != 0).
   */
  const void* d_x;
  int32_t x_is_f32;
  /** Device atom types [nall] in model indexing [0, n_types), or engine indexing if d_type_remap !=
   * NULL. */
  const int32_t* d_type;
  /** Optional device remap table mapping engine type -> model type index [0, n_types). */
  const int32_t* d_type_remap;
  int32_t type_remap_len;
  /** Optional single-rank periodic ghost-to-local folding metadata (LAMMPS map_array). */
  const void* d_tag;
  const int32_t* d_map_array;
  int32_t tag_size;
  int32_t map_tag_max;
  /** Unit conversion scales (0.0 defaults to 1.0: Angstrom, eV, eV/Angstrom, eV). */
  double coord_to_angstrom;
  double energy_from_ev;
  double force_from_ev_ang;
  double virial_from_ev;
  /** >0 indicates neighbor-list topology, atom types, and type remappings are unchanged since the
   * previous rebuild (ago == 0), enabling CUDA Graph replay. */
  int32_t ago;
  /** Non-zero requests total potential energy readback into h_etotal. */
  int32_t compute_energy;
  /** Non-zero requests 6-component global virial accumulation into h_virial6. */
  int32_t compute_virial;
  /** Non-zero indicates engine expects forces on ghost atoms too (multi-rank or newton on). */
  int32_t newton_pair;
  /** Frame-level total charge (e) and spin multiplicity (2S+1) for charge/spin-conditioned models.
   */
  double total_charge;
  double spin_multiplicity;
} gqc_mlip_cuda_nlist_view_t;

/** Host-resident neighbor list view for non-Kokkos CPU LAMMPS pair styles. */
typedef struct gqc_mlip_cuda_host_view_t {
  int32_t nlocal;
  int32_t nall;
  int32_t inum;
  const int32_t* ilist;
  const int32_t* numneigh;
  const int32_t* const* firstneigh;
  int32_t neigh_mask;
  /** Host coordinates [nall][3] as contiguous double[3 * nall]. */
  const double* x;
  /** Host atom types [nall] mapped to model type index [0, n_types). */
  const int32_t* type;
  /** Optional single-rank ghost-to-local owner map [nall] (owner[j] in [0, nlocal) or -1). */
  const int32_t* ghost_owner;
  /** Unit conversion scales (0.0 defaults to 1.0: Angstrom, eV, eV/Angstrom, eV). */
  double coord_to_angstrom;
  double energy_from_ev;
  double force_from_ev_ang;
  double virial_from_ev;
  int32_t compute_energy;
  int32_t compute_virial;
  int32_t newton_pair;
  double total_charge;
  double spin_multiplicity;
} gqc_mlip_cuda_host_view_t;

typedef struct gqc_mlip_cuda_context_t* gqc_mlip_cuda_handle_t;

/** Return static immutable metadata for this compiled MLIP library. */
const gqc_mlip_cuda_info_t* gqc_mlip_cuda_get_info(void);

/**
 * Create a GPU runtime context and load external weights into device memory.
 *
 * If \p weights_path is NULL or empty, the library locates
 * ``<library_stem>.weights.bin`` beside the loaded shared object automatically.
 * Returns 0 on success, non-zero error code on failure.
 */
int32_t gqc_mlip_cuda_create(const char* weights_path, gqc_mlip_cuda_handle_t* out_handle);

/** Destroy a GPU runtime context and release all device/graph resources. */
void gqc_mlip_cuda_destroy(gqc_mlip_cuda_handle_t handle);

/**
 * Evaluate energy, conservative forces, optional per-atom energies, and
 * optional global 6-component virial directly on device-resident arrays.
 *
 * \p d_f accumulates (+=) into [nall, 3] double (or [nlocal, 3] when
 * newton_pair == 0 and no ghost scatter is needed; always safe to pass [nall, 3]).
 * \p d_e_atom, if non-NULL, receives per-atom energies [nlocal] in double (eV).
 * \p h_etotal receives total potential energy (eV).
 * \p h_virial6, if non-NULL and view->compute_virial != 0, receives [xx,yy,zz,xy,xz,yz] (eV).
 * \p cuda_stream is a ``cudaStream_t`` cast to ``void*`` (NULL uses default stream 0).
 */
int32_t gqc_mlip_cuda_eval_device(gqc_mlip_cuda_handle_t handle,
                                  const gqc_mlip_cuda_nlist_view_t* view, double* d_f,
                                  double* d_e_atom, double* h_etotal, double* h_virial6,
                                  void* cuda_stream);

/**
 * Host-array convenience wrapper uploading coordinates/neighbor list to the GPU,
 * running the compiled CUDA pipeline, and accumulating results back to host arrays.
 */
int32_t gqc_mlip_cuda_eval_host(gqc_mlip_cuda_handle_t handle,
                                const gqc_mlip_cuda_host_view_t* view, double* h_f,
                                double* h_e_atom, double* h_etotal, double* h_virial6);

/** Return a human-readable diagnostic for the most recent error on \p handle (or global). */
const char* gqc_mlip_cuda_last_error(gqc_mlip_cuda_handle_t handle);

/* Function-pointer typedefs for clean dlopen/dlsym consumers (e.g. lammps-gqc). */
typedef const gqc_mlip_cuda_info_t* (*gqc_mlip_cuda_get_info_fn)(void);
typedef int32_t (*gqc_mlip_cuda_create_fn)(const char*, gqc_mlip_cuda_handle_t*);
typedef void (*gqc_mlip_cuda_destroy_fn)(gqc_mlip_cuda_handle_t);
typedef int32_t (*gqc_mlip_cuda_eval_device_fn)(gqc_mlip_cuda_handle_t,
                                                const gqc_mlip_cuda_nlist_view_t*, double*, double*,
                                                double*, double*, void*);
typedef int32_t (*gqc_mlip_cuda_eval_host_fn)(gqc_mlip_cuda_handle_t,
                                              const gqc_mlip_cuda_host_view_t*, double*, double*,
                                              double*, double*);
typedef const char* (*gqc_mlip_cuda_last_error_fn)(gqc_mlip_cuda_handle_t);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* GENERATIVEQC_C_API_MLIP_CUDA_H */
