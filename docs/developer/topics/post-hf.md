# Post-HF subsystem

MP2, RCCSD, UCCSD, triples, Lambda, correlated nuclear gradients, explicitly correlated F12 methods, and native smooth local correlation. Read the shared post-HF architecture before an individual solver or response stage.

**Suggested starting path:** [Post-HF overview](../posthf.md) → [RCCSD](../rccsd.md) → [DF-CCSD(T)](../df_ccsdt.md) → [F12 methods](../f12.md). For local occupied/pair spaces and native Smooth PNO/DLPNO, see [Local spaces and Smooth PNO](../local_spaces.md).

## Browse this subsystem

```{toctree}
:maxdepth: 1
:caption: Post-HF methods

../posthf
../mp2
../ump2_adjoints
../rccsd
../rccsd_bc
../rccsd_gpu
../rccsd_lambda
../uccsd_equations
../uccsd_layout
../uccsd_solver
../uccsd_lambda
../uccsd_physical_response
../uccsd_t_owner
../uccsd_triples
../rccsd_t
../rccsd_t_api
../ccsd_gradient
../df_ccsdt
../df_ccsdt_gradient
../df_hf_preconvergence
../f12
```
