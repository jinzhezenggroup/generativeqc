# Build G configuration

Build G is GenerativeQC `0f79e8c2f80a186ba1d2b0f636bfad522f964796`. The configure options in [build.json](build.json)
equal build F's (`../../t1x-wb97x-h100-20261208/build/build.json`) once local paths are reduced to the tool
name; `../../t1x-wb97x-h100-20261208/build/config-items.md` lists them. The AOT audit
([aot-audit.json](aot-audit.json)) returned `PASS` for `sm_90`, and no artifact
requires driver PTX JIT.
