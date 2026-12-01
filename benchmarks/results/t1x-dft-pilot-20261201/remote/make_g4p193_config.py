"""Campaign config whose GPU4PySCF arm loads release 1.9.3 ahead of the 1.9.0 reference site (everything else unchanged)."""
import json, sys
src, site, dst = sys.argv[1:]
c = json.load(open(src))
path = c["arm_environment"]["gpu4pyscf"]["PYTHONPATH"]
c["arm_environment"]["gpu4pyscf"]["PYTHONPATH"] = site + ":" + path
c["gpu4pyscf_override"] = {"site": site, "release": "gpu4pyscf-cuda12x==1.9.3", "libxc": "gpu4pyscf-libxc-cuda12x==0.8.1",
                           "note": "cupy, cutensor and dftd4 still come from the 1.9.0 reference site; pyscf from the base environment"}
json.dump(c, open(dst, "x"), indent=1)
print(c["arm_environment"]["gpu4pyscf"]["PYTHONPATH"].split(":")[:2])
