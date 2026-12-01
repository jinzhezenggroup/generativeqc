# Host ωB97X-D3 energy and force

Bind the original Lin et al. ωB97X-D3 electronic fit (Libxc 399) to its
own two-body zero-damping D3 correction. This is not ωB97X-D3(BJ) and
must not inherit the D3 parameters of plain ωB97X. The existing host
D3 owner contributes the complete geometry-dependent analytic gradient.

Qualification: both LiH RKS and LiH+ UKS against PySCF/Libxc and independent
simple-dftd3, plus reconverged energy differences (validation only).
