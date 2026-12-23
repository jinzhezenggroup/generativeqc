/** On-demand Computational Chemistry Skills registry (built-in + custom user SOPs).
 *
 * Pure ES module with zero DOM dependencies:
 * - Provides 6 concise, original, GenerativeQC-native computational chemistry skills.
 * - Uses progressive disclosure: only a 6-line skill index enters the system prompt,
 *   and the AI Copilot loads full instructions via `load_qc_skill` only when relevant.
 * - Persists user custom group SOP skills in `localStorage["gqc.agentCustomSkills"]`.
 */

export const AGENT_CUSTOM_SKILLS_KEY = "gqc.agentCustomSkills";
export const AGENT_DISABLED_SKILLS_KEY = "gqc.agentDisabledSkills";
const MAX_CUSTOM_SKILLS = 30;

/** Six original, concise GenerativeQC-native computational chemistry SOP skills. */
export const BUILTIN_QC_SKILLS = Object.freeze([
  Object.freeze({
    id: "method-basis-selection",
    builtin: true,
    titleZh: "方法与基组选择",
    titleEn: "Method & Basis Selection",
    summaryZh: "按体系大小、元素与精度选 GQC-Rxn-3c / HARP / DPA4 / GFN2-xTB / r²SCAN-3c / B3LYP-D3 / ωB97M-V、弥散基组与 RI-J",
    summaryEn: "Choose GQC-Rxn-3c / HARP / DPA4 / GFN2-xTB / r²SCAN-3c / B3LYP-D3 / ωB97M-V, diffuse bases, C-PCM, and RI-J",
    tags: ["dft", "basis", "mlip", "harp", "gqc-rxn-3c", "xtb", "solvation"],
    contentZh: [
      "# 方法与基组选择（GenerativeQC 工作台）",
      "1. **构象筛选、快速预优化与反应过渡态机器学习势**：通用体系（H–Og、任意电荷/自旋）用 `AI 快算`（DPA4-OMol25，约 ωB97M-V/def2-TZVPD 精度）或 `GFN2-xTB`；**中性单重态 H/C/N/O 化学反应与过渡态快速搜索**优先选用原创方法 `harp`（HARP DPA3-EFH，与 `gqc-rxn-3c` 同列「原创方法」，经 HORM Transition1x ωB97X/6-31G(d) 训练且内置解析 HVP Hessian）。注意 MLIP 不输出轨道/ESP/密度，算波函数性质需切回 DFT。",
      "2. **化学反应、能垒与过渡态首选 DFT（原创方法 `gqc-rxn-3c`）**：计算化学反应能垒、过渡态、CI-NEB 或 IRC 需要第一性原理 DFT 精度（或涉及非 H/C/N/O 元素、带电/开壳层、过渡金属反应）时，**首选 `gqc-rxn-3c`**（GenerativeQC 原创力监督范围分离杂化复合泛函，内置 `ma-def2-SVP-pol + def2-ECP + D4 + 1-SRB`，覆盖 H–La 与 Hf–Rn 全部 72 种元素）。",
      "3. **日常平衡结构与高基组基准**：主族 H–Ar 常规平衡构型可用 `r2scan-3c`（内置 mTZVPP，注意仅限 H–Ar；含 `Z > 18` 重元素或过渡金属请改用 `gqc-rxn-3c`、`PBE-D3(BJ)/def2-SVP` 或 `B3LYP-D3(BJ)/def2-TZVP`）；需要超精细单点基准时可提级到 `ωB97M-V/def2-TZVPP`。",
      "4. **阴离子 / 弱相互作用 / 激发态**：必须加弥散函数（如 `aug-cc-pVDZ`、`def2-TZVPD`），否则电子亲和能、氢键能与 Rydberg 激发态显著失真。",
      "5. **加速与溶剂**：浏览器中默认开启 RI-J / DF 密度拟合与 WebGPU 加速；涉及离子、两性离子或极性过渡态时开启 C-PCM 隐式溶剂化。不确定当前后端支持列表时先调用 `list_available_methods`。",
    ].join("\n"),
    contentEn: [
      "# Method & Basis Selection (GenerativeQC Workbench)",
      "1. **Fast screening, pre-optimization & reactive TS MLIPs**: For general molecules (H–Og, any charge/spin), use `AI Fast` (DPA4-OMol25, ~ωB97M-V/def2-TZVPD accuracy) or `GFN2-xTB`. For fast **neutral singlet H/C/N/O reactions and transition-state searches**, prefer the Original Method `harp` (HARP DPA3-EFH, listed under Original Methods alongside `gqc-rxn-3c`, trained on HORM Transition1x ωB97X/6-31G(d) with analytic HVP Hessians). Switch to DFT for MO/ESP/density wavefunction analysis.",
      "2. **Premier first-principles DFT for reactions & barriers (`gqc-rxn-3c`)**: For DFT-level reaction barriers, transition states, CI-NEB, or IRC — including charged, open-shell, heteroatom, or transition-metal reactions — **prefer `gqc-rxn-3c`** (GenerativeQC's original force-supervised RSH composite functional with built-in 72-element `ma-def2-SVP-pol + def2-ECP + D4 + 1-SRB` covering H–La and Hf–Rn).",
      "3. **Standard equilibrium geometries & benchmark single points**: For main-group H–Ar equilibrium geometries, `r2scan-3c` (built-in mTZVPP, H–Ar only) is fast; for heavier elements (`Z > 18`), use `gqc-rxn-3c`, `PBE-D3(BJ)/def2-SVP`, or `B3LYP-D3(BJ)/def2-TZVP`. Upgrade single-point benchmarks to `ωB97M-V/def2-TZVPP` when needed.",
      "4. **Anions, non-covalent complexes & excited states**: Always include diffuse functions (`aug-cc-pVDZ`, `def2-TZVPD`) to capture diffuse electron tails and Rydberg character.",
      "5. **Acceleration & solvation**: Keep RI-J / DF density fitting enabled for browser WASM/WebGPU speed; use C-PCM implicit solvation for ions, zwitterions, and polar TSs. Call `list_available_methods` when unsure.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "ts-neb-irc-workflow",
    builtin: true,
    titleZh: "过渡态、NEB 与 IRC 反应机理流程",
    titleEn: "TS, NEB & IRC Reaction Workflow",
    summaryZh: "GQC-Rxn-3c / HARP 端点优化 → IDPP+CI-NEB → P-RFO 过渡态精修 → 唯一虚频确认 → 双向 IRC 与动力学",
    summaryEn: "GQC-Rxn-3c / HARP endpoint opt → IDPP+CI-NEB → P-RFO TS refinement → unique imaginary mode → IRC & Eyring TST",
    tags: ["ts", "neb", "irc", "harp", "gqc-rxn-3c", "hessian", "barrier", "kinetics"],
    contentZh: [
      "# 过渡态与反应路径标准流程（TS / NEB / IRC）",
      "1. **方法选择（原创双首选 `gqc-rxn-3c` 与 `harp`）**：① 需要第一性原理 DFT 反应能垒/过渡态精度，或涉及非 H/C/N/O 元素、带电/开壳层、过渡金属反应时，**首选 `gqc-rxn-3c`**（专为反应优化的力监督范围分离杂化复合泛函，内置 72 元素 `ma-def2-SVP-pol + def2-ECP + D4 + 1-SRB`）；② 对**中性单重态 H/C/N/O** 有机反应做极速初筛与解析 Hessian 搜索时，**优先使用 `harp`**（DPA3-EFH，含解析 HVP Hessian 与 Bofill 拟牛顿更新），随后可用 `gqc-rxn-3c` 单点或精修提级；通用快速初筛也可用 `dpa4-neo-omol25` 或 `gfn2-xtb`。",
      "2. **端点与初猜**：优化反应物 (R) 与产物 (P) 并确认无虚频；多键协同反应直接调用 `run_reaction_path({kind:'neb', method:'harp'|'gqc-rxn-3c', ..., refine_ts:true})`（内置示例含 `hcn-hnc`、`ch3nc-ch3cn`、`h2co-h2-co`、`sn2-f-ch3f`），单键反应可先做 1D 势能面扫描取峰顶。",
      "3. **一阶鞍点精修与虚频核验**：对初猜执行 `run_calculation({mode:'ts'})`（HARP 自动使用解析 HVP Hessian + Bofill 更新并在收敛处重新计算精确解析 Hessian；`gqc-rxn-3c` 等 DFT 执行 P-RFO 鞍点精修）。合法 TS 必须满足 `ts.verified === true` 且**恰好 1 个显著虚频**（通常 `|ν| > 100 cm⁻¹`），并用 `visualize_result(view='vibration', mode_index=...)` 确认振动方向连接断/成键。",
      "4. **双向质量加权 IRC**：调用 `run_reaction_path({kind:'irc', method:...})`（与 TS 相同的理论水平）沿唯一虚频正/反追踪，验证两端确实落回目标 R 与 P。",
      "5. **自由能图谱与速率常数**：在同一理论水平下汇总 `ΔG‡` 与 `ΔG_rxn`（kcal/mol），按 Eyring 方程 `k = (k_B T / h) exp(-ΔG‡ / RT)` 估算反应速率；推荐用 `gqc-rxn-3c` 对 HARP/xTB 收敛的 TS 与端点做第一性原理 DFT 能垒提级。",
    ].join("\n"),
    contentEn: [
      "# Reaction Mechanism SOP (TS / NEB / IRC)",
      "1. **Method choice (Original Reaction Methods `gqc-rxn-3c` & `harp`)**: (a) For first-principles DFT reaction barriers/TSs — or any charged, open-shell, heteroatom, or transition-metal reaction — **prefer `gqc-rxn-3c`** (GenerativeQC's reaction-focused force-supervised RSH composite functional with built-in 72-element `ma-def2-SVP-pol + def2-ECP + D4 + 1-SRB`). (b) For ultra-fast **neutral singlet H/C/N/O** TS discovery, **prefer `harp`** (HARP DPA3-EFH with analytic HVP Hessians and Bofill updates), optionally upgrading final barriers/TSs with `gqc-rxn-3c`. Use `dpa4-neo-omol25` or `gfn2-xtb` for broad fast screening.",
      "2. **Endpoints & TS guess**: Verify R and P minima (`imaginaryCount === 0`); for concerted reactions call `run_reaction_path({kind:'neb', method:'harp'|'gqc-rxn-3c', ..., refine_ts:true})` (presets: `hcn-hnc`, `ch3nc-ch3cn`, `h2co-h2-co`, `sn2-f-ch3f`), or run a 1D PES scan for simple bond cleavage.",
      "3. **First-order saddle refinement**: Run `run_calculation({mode:'ts'})` (HARP automatically uses analytic HVP Hessians + Bofill updates and exact fresh final Hessian verification; `gqc-rxn-3c` and other DFT methods run P-RFO refinement). Confirm `ts.verified === true` and **exactly one significant imaginary mode** (`|ν| > 100 cm⁻¹`); animate it via `visualize_result(view='vibration', mode_index=...)`.",
      "4. **Bidirectional mass-weighted IRC**: Call `run_reaction_path({kind:'irc', method:...})` (matching the TS method) to prove connectivity to intended R and P.",
      "5. **Free-energy profile & kinetics**: Combine consistent-level Gibbs free energies into `ΔG‡` and `ΔG_rxn` (kcal/mol) and evaluate Eyring TST rates `k = (k_B T / h) exp(-ΔG‡ / RT)`; recommend upgrading HARP/xTB TS & endpoint energies with `gqc-rxn-3c` for first-principles DFT barriers.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "wavefunction-analysis",
    builtin: true,
    titleZh: "波函数、键级与实空间分析",
    titleEn: "Wavefunction, Bonding & Real-Space Analysis",
    summaryZh: "Mayer/Wiberg 键级、Hirshfeld/ADCH/CHELPG/RESP 电荷、QTAIM、RDG-NCI/IGMH、ELF/LOL、ESP 与 CDFT 反应性",
    summaryEn: "Mayer/Wiberg bond orders, Hirshfeld/RESP charges, QTAIM, RDG-NCI/IGMH, ELF/LOL, ESP & CDFT",
    tags: ["orbitals", "esp", "elf", "nci", "qtaim", "charges"],
    contentZh: [
      "# 波函数与实空间分析指南",
      "1. **成键强度**：优先用 Mayer / Wiberg 键级评估共价键级（单键 ~1.0，芳环 C–C ~1.4，双键 ~1.8–2.0），比单纯看键长更能区分共轭与配位键。",
      "2. **原子电荷选型**：避免仅凭 Mulliken 电荷（对弥散/大基组极敏感）；定性极性看 Hirshfeld / ADCH，拟合静电势与力场参数看 CHELPG / RESP，并配合 `visualize_result(view='charges')` 与 `view='dipole'` 联动 3D 视图。",
      "3. **弱相互作用与氢键**：先用工作台的 3D RDG-NCI 表面与 2D `sign(λ₂)ρ` 散点图区分蓝色强吸引（氢键/卤键）、绿色范德华和红色位阻排斥；分子间定向分解结合 IGMH；定量氢键能可用 QTAIM 键临界点 (BCP) 势能密度 `E_HB ≈ V(r_BCP)/2`（Espinosa 经验关系）。",
      "4. **电子局域化与反应位点**：在“电子性质”页签绘制 2D ELF / LOL 切面定位孤对电子与成键电子对；绘制 3D ESP 表面定位亲电/亲核极值点（Politzer `V_s,max / V_s,min`）；结合 HOMO/LUMO（`visualize_result(view='orbital', orbital='HOMO')`）与概念 DFT Fukui 函数 `f⁺ / f⁻`、双描述符 `Δf(r)` 预测区域选择性。",
    ].join("\n"),
    contentEn: [
      "# Wavefunction & Real-Space Analysis SOP",
      "1. **Bonding analysis**: Prefer Mayer / Wiberg bond orders (~1.0 single, ~1.4 aromatic, ~1.8–2.0 double) over raw distances alone to characterize conjugation, hyperconjugation, and coordination bonds.",
      "2. **Atomic charges**: Avoid relying solely on Mulliken charges (strongly basis-dependent with diffuse functions). Prefer Hirshfeld / ADCH for chemical polarity and CHELPG / RESP for electrostatic fitting; pair with `visualize_result(view='charges')` and `view='dipole'`.",
      "3. **Non-covalent interactions & H-bonds**: Use the workbench 3D RDG-NCI isosurface + 2D `sign(λ₂)ρ` scatter (blue = H-bond/strong attraction, green = vdW, red = steric clash), IGMH for inter-fragment decomposition, and QTAIM BCP diagnostics (`∇²ρ`, Espinosa `E_HB ≈ V(r_BCP)/2`).",
      "4. **Localization & reactivity**: Render 2D ELF / LOL slices for lone pairs and covalent basins, 3D ESP extrema (`V_s,max`, `V_s,min`) for electrostatic recognition, and combine frontier MOs (`visualize_result(view='orbital', orbital='HOMO')`) with CDFT Fukui (`f⁺`, `f⁻`) and Dual Descriptor `Δf(r)` to predict regioselectivity.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "thermo-solvation",
    builtin: true,
    titleZh: "热化学、qRRHO 与隐式溶剂化",
    titleEn: "Thermochemistry, qRRHO & Solvation",
    summaryZh: "气相 vs C-PCM 溶剂化、qRRHO 低频处理、1 atm → 1 mol/L 标准态校正 (+1.8943 kcal/mol) 与频率缩放因子",
    summaryEn: "Gas vs C-PCM solvation, Grimme/Shermo qRRHO low-frequency entropy, 1 M correction (+1.8943 kcal/mol)",
    tags: ["thermo", "gibbs", "entropy", "qrrho", "cpcm"],
    contentZh: [
      "# 热化学校正与隐式溶剂化规范",
      "1. **何时必须用隐式溶剂化 (C-PCM)**：任何带净电荷离子、两性离子、酸碱解离 (`pKa`)、质子转移或强极性过渡态，在气相下会严重高估静电吸引并可能改变最稳构型，必须开启对应溶剂的 C-PCM。",
      "2. **低频熵发散与 qRRHO**：标准谐振子近似 (RRHO) 在低频模式（`< 100 cm⁻¹`）处会令振动熵发散。报道溶液/柔性分子的 `G` 时，应采用 Grimme / Shermo 准谐振子 (qRRHO) 插值阻尼低频熵贡献。",
      "3. **溶液相标准态校正 (`1 atm → 1 mol/L`)**：理想气体热化学默认标准态为 `1 atm`（298.15 K 下 `24.465 L/mol`）。对于分子数变化的双分子缔合/解离反应，在 298.15 K 需对每个溶质物种计入 `RT ln(24.465) = +1.8943 kcal/mol`（`+7.926 kJ/mol`），双分子缔合 `A + B → C` 的 `ΔG` 校正为 `-1.8943 kcal/mol`。",
      "4. **复合热化学与频率缩放**：推荐 `G = E_high(SP) + [G_corr(opt/freq)]` 组合方案；高精度 ZPE/光谱对比可按对应泛函应用文献经验频率缩放因子（如 B3LYP 约 0.96–0.98）。务必在报告中明确写出温度、压力/浓度标准态与理论水平。",
    ].join("\n"),
    contentEn: [
      "# Thermochemistry, qRRHO & Solvation SOP",
      "1. **Gas vs C-PCM solvation**: Always enable C-PCM implicit solvation for ions, zwitterions, `pKa` equilibria, proton transfers, and polar TSs; gas-phase calculations severely overestimate charge-charge attraction and can invert conformer ordering.",
      "2. **Low-frequency entropy (qRRHO)**: Pure harmonic RRHO entropy diverges as `ν → 0` for modes `< 100 cm⁻¹`. Use Grimme / Shermo quasi-RRHO damping whenever reporting free energies for flexible molecules or bimolecular complexes.",
      "3. **Solution standard-state correction (`1 atm → 1 mol/L`)**: Ideal-gas thermochemistry uses `1 atm` (`24.465 L/mol` at 298.15 K). Converting to `1 M` adds `RT ln(24.465) = +1.8943 kcal/mol` (`+7.926 kJ/mol`) per solute molecule (so `A + B → C` shifts `ΔG` by `-1.8943 kcal/mol`).",
      "4. **Composite Gibbs energy & scaling**: Combine high-level single-point electronic energy with lower-level thermal corrections: `G = E_high + G_corr_low`. State temperature, concentration standard state, and any empirical harmonic frequency scale factor explicitly.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "spectra-excited",
    builtin: true,
    titleZh: "激发态与光谱分析 (TD-DFT / IR / NMR)",
    titleEn: "Excited States & Spectroscopy (TD-DFT / IR / NMR)",
    summaryZh: "TDA vs RPA TD-DFT、亮/暗态、3D NTO 与空穴-电子 Sr/D/t、ECD、IR/Raman 互补与 NMR 屏蔽",
    summaryEn: "TDA vs RPA TD-DFT, dark vs bright states, NTO & Hole-Electron Sr/D/t, ECD, IR/Raman & NMR",
    tags: ["tddft", "uvvis", "ir", "raman", "nmr", "nto", "ecd"],
    contentZh: [
      "# 激发态与多模态光谱解读规范",
      "1. **TD-DFT 泛函与 TDA/RPA**：电荷转移 (CT) 激发态必须选用范围分离杂化泛函（如 `CAM-B3LYP`、`ωB97X-D`、`ωB97M-V`），避免纯 GGA 严重低估 CT 激发能；存在三重态不稳定性时优先启用 TDA (Tamm-Dancoff)。",
      "2. **亮态、暗态与激发本质**：结合振子强度 `f` 区分暗 `n → π*` 态（`f ≈ 0`）与强允许 `π → π*` 亮态；用自然跃迁轨道 (NTO) 及空穴-电子分析指标（重叠指数 `S_r`、质心距 `D`、分离度 `t`）定量判定局域激发 (LE) 还是电荷转移 (CT)。",
      "3. **手性 ECD 光谱**：依据旋转强度 `R`（优先对比速度规范与长度规范一致性）指认绝对构型，并对室温构象集合做玻尔兹曼加权平均。",
      "4. **振动与核磁光谱**：对称分子利用 IR（偶极矩变化）与 Raman（极化率变化）的互斥/互补规律指认特征峰，并用 `visualize_result(view='vibration', mode_index=k)` 展示简正模式；NMR 化学位移 `δ = σ_ref - σ_sample` 需用同一泛函/基组/溶剂下的参比物（如 TMS）屏蔽常数做线性标定。",
    ].join("\n"),
    contentEn: [
      "# Excited States & Spectroscopy SOP",
      "1. **TD-DFT functional & TDA vs RPA**: Use range-separated hybrids (`CAM-B3LYP`, `ωB97X-D`, `ωB97M-V`) for charge-transfer (CT) excitations so CT energies are not artificially collapsed; prefer TDA when triplet instabilities appear.",
      "2. **Bright vs dark states & LE/CT character**: Use oscillator strength `f` to separate dark `n → π*` transitions (`f ≈ 0`) from bright `π → π*` bands. Characterize excitation nature via NTOs and Hole–Electron indices (`S_r` overlap, `D` centroid distance, `t` separation index).",
      "3. **Chiral ECD**: Check rotatory strengths `R` (comparing length and velocity gauges for basis completeness) and Boltzmann-average across low-energy conformers.",
      "4. **IR/Raman & NMR**: Exploit IR (dipole derivative) vs Raman (polarizability derivative) complementarity and animate modes with `visualize_result(view='vibration', mode_index=k)`. Compute NMR chemical shifts `δ = σ_ref - σ_sample` using a consistent-level reference (e.g. TMS) or linear scaling.",
    ].join("\n"),
  }),
  Object.freeze({
    id: "troubleshooting",
    builtin: true,
    titleZh: "电子态、SCF、虚频与稳定性排错",
    titleEn: "Spin, SCF, Imaginary Mode & Stability Troubleshooting",
    summaryZh: "电荷/多重度奇偶校验、SCF 振荡阻尼、优化后意外虚频沿模态微扰、断键/双自由基 Seeger-Pople 稳定性检查",
    summaryEn: "Charge/spin parity fixes, SCF oscillation damping, nudging imaginary modes, Seeger-Pople stability",
    tags: ["scf", "spin", "imaginary", "stability", "uhf", "error"],
    contentZh: [
      "# 常见量子化学计算排错手册",
      "1. **电荷与自旋多重度奇偶冲突**：总电子数 `N_e = ΣZ - charge` 必须与 `multiplicity - 1` 同奇同偶（偶电子 → 单重态 1 / 三重态 3；奇电子自由基 → 双重态 2 / 四重态 4）。先调用 `get_workbench_state` 核对电荷与原子数。",
      "2. **几何冲突导致 SCF 不收敛或发散**：用 `measure_geometry` 检查是否存在原子间距 `< 0.7 Å` 的严重碰撞；先用 `edit_geometry_and_symmetry(action='clean_geometry')` 或 GFN2-xTB / DPA4 预优化再切回 DFT。",
      "3. **SCF 振荡 / 难收敛（金属、小能隙、自由基）**：提高 `max_scf_iter`、增大 DFT 积分网格（`grid >= 3`）、或先以小基组/低档位收敛初猜再升级到目标水平；开壳层体系确认使用 UKS/UHF。",
      "4. **优化收敛但出现意外虚频**：极小点不应有虚频。微小平动/转动残留（`|ν| < 30 cm⁻¹`）通常通过提高 DFT 网格（`grid >= 4`）与收紧优化力阈值消除；显著虚频则沿虚频简正坐标微扰几何打破对称性后重新优化。",
      "5. **断键与双自由基波函数稳定性**：闭壳层 RHF/RKS 在键拉伸或双自由基处常存在 RHF→UHF 内部不稳定性，应执行 Seeger-Pople 稳定性检查，必要时采用破缺对称性 (BS-UKS/UHF) 描述静态相关。",
    ].join("\n"),
    contentEn: [
      "# Quantum Chemistry Troubleshooting SOP",
      "1. **Electron-count / spin-parity mismatch**: Total electrons `N_e = ΣZ - charge` must have the same parity as `multiplicity - 1` (even electrons → singlet 1 / triplet 3; odd radicals → doublet 2 / quartet 4). Verify via `get_workbench_state`.",
      "2. **Clashing geometry causing SCF blowup**: Check short contacts (`< 0.7 Å`) with `measure_geometry`; run `edit_geometry_and_symmetry(action='clean_geometry')` or pre-optimize with GFN2-xTB / DPA4 before running DFT.",
      "3. **SCF oscillation / slow convergence**: Increase `max_scf_iter`, tighten DFT quadrature (`grid >= 3`), or pre-converge at a lighter level; ensure open-shell species use unrestricted UKS/UHF.",
      "4. **Unexpected imaginary frequencies at a minimum**: Tiny modes (`|ν| < 30 cm⁻¹`) are often numerical grid noise — re-optimize with `grid >= 4` and tighter force tolerance. Larger imaginary modes mean a symmetric saddle point: nudge along the imaginary mode to break symmetry and re-optimize.",
      "5. **Bond dissociation & diradical stability**: Closed-shell RHF/RKS frequently suffers RHF→UHF instability on stretched bonds or diradicals. Run a Seeger-Pople wavefunction stability check and switch to broken-symmetry UKS/UHF when unstable.",
    ].join("\n"),
  }),
]);

const builtinById = new Map(BUILTIN_QC_SKILLS.map(s => [s.id, s]));

function slugifySkillId(text) {
  const slug = String(text ?? "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 36);
  return slug ? `custom-${slug}` : `custom-skill-${Date.now().toString(36)}`;
}

/** Load user-defined custom skills from localStorage (`gqc.agentCustomSkills`). */
export function loadCustomSkills(store = globalThis.localStorage) {
  try {
    const raw = store?.getItem?.(AGENT_CUSTOM_SKILLS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(s => s && typeof s === "object" && String(s.title || s.titleEn || s.titleZh || "").trim() && String(s.content || s.contentEn || s.contentZh || "").trim())
      .slice(0, MAX_CUSTOM_SKILLS)
      .map(s => {
        const title = String(s.title || s.titleZh || s.titleEn).trim().slice(0, 80);
        const summary = String(s.summary || s.summaryZh || s.summaryEn || title).trim().slice(0, 160);
        const content = String(s.content || s.contentZh || s.contentEn).trim().slice(0, 6000);
        const tags = Array.isArray(s.tags)
          ? s.tags.map(t => String(t).trim().toLowerCase()).filter(Boolean).slice(0, 8)
          : ["custom"];
        return {
          id: String(s.id || slugifySkillId(title)).trim(),
          builtin: false,
          titleZh: title,
          titleEn: title,
          summaryZh: summary,
          summaryEn: summary,
          tags,
          contentZh: content,
          contentEn: content,
        };
      });
  } catch {
    return [];
  }
}

/** Save user-defined custom skills to localStorage. */
export function saveCustomSkills(skills, store = globalThis.localStorage) {
  const clean = (Array.isArray(skills) ? skills : []).slice(0, MAX_CUSTOM_SKILLS).map(s => ({
    id: String(s.id || slugifySkillId(s.title || s.titleEn || s.titleZh)),
    title: String(s.title || s.titleZh || s.titleEn || "").trim().slice(0, 80),
    summary: String(s.summary || s.summaryZh || s.summaryEn || "").trim().slice(0, 160),
    tags: Array.isArray(s.tags) ? s.tags.slice(0, 8) : ["custom"],
    content: String(s.content || s.contentZh || s.contentEn || "").trim().slice(0, 6000),
  })).filter(s => s.title && s.content);
  try {
    store?.setItem?.(AGENT_CUSTOM_SKILLS_KEY, JSON.stringify(clean));
  } catch {
    // Ignore private-browsing or quota errors.
  }
  return loadCustomSkills(store);
}

/** Load the set of disabled skill IDs from localStorage. */
export function loadDisabledSkillIds(store = globalThis.localStorage) {
  try {
    const raw = store?.getItem?.(AGENT_DISABLED_SKILLS_KEY);
    if (!raw) return new Set();
    const parsed = JSON.parse(raw);
    return new Set(Array.isArray(parsed) ? parsed.map(String) : []);
  } catch {
    return new Set();
  }
}

/** Save disabled skill IDs to localStorage. */
export function saveDisabledSkillIds(idSet, store = globalThis.localStorage) {
  const arr = [...(idSet instanceof Set ? idSet : new Set(idSet || []))].map(String);
  try {
    store?.setItem?.(AGENT_DISABLED_SKILLS_KEY, JSON.stringify(arr));
  } catch {
    // Ignore storage errors.
  }
  return new Set(arr);
}

/** Toggle a skill's enabled state. */
export function setSkillEnabled(skillId, enabled, store = globalThis.localStorage) {
  const disabled = loadDisabledSkillIds(store);
  if (enabled) disabled.delete(String(skillId));
  else disabled.add(String(skillId));
  return saveDisabledSkillIds(disabled, store);
}

/** Add or update a user custom skill. */
export function upsertCustomSkill({id, title, summary = "", content, tags = ["custom"]}, store = globalThis.localStorage) {
  const cleanTitle = String(title ?? "").trim();
  const cleanContent = String(content ?? "").trim();
  if (!cleanTitle) throw new Error("Skill title is required.");
  if (!cleanContent) throw new Error("Skill instructions are required.");
  const existing = loadCustomSkills(store);
  let targetId = String(id ?? "").trim();
  if (!targetId || builtinById.has(targetId)) {
    targetId = slugifySkillId(cleanTitle);
    const used = new Set(existing.map(s => s.id));
    let n = 2;
    let candidate = targetId;
    while (used.has(candidate) || builtinById.has(candidate)) {
      candidate = `${targetId}-${n++}`;
    }
    targetId = candidate;
  }
  const cleanSummary = String(summary ?? "").trim() || cleanTitle;
  const cleanTags = Array.isArray(tags)
    ? tags.map(t => String(t).trim().toLowerCase()).filter(Boolean)
    : String(tags ?? "").split(/[,，\s]+/).map(t => t.trim().toLowerCase()).filter(Boolean);
  const next = existing.filter(s => s.id !== targetId);
  next.push({
    id: targetId,
    title: cleanTitle,
    summary: cleanSummary,
    tags: cleanTags.length ? cleanTags : ["custom"],
    content: cleanContent,
  });
  saveCustomSkills(next, store);
  return loadCustomSkills(store).find(s => s.id === targetId) ?? null;
}

/** Delete a custom skill by ID (built-in skills cannot be deleted, only toggled off). */
export function deleteCustomSkill(skillId, store = globalThis.localStorage) {
  const id = String(skillId ?? "").trim();
  if (builtinById.has(id)) return false;
  const existing = loadCustomSkills(store);
  const next = existing.filter(s => s.id !== id);
  if (next.length === existing.length) return false;
  saveCustomSkills(next, store);
  const disabled = loadDisabledSkillIds(store);
  if (disabled.delete(id)) saveDisabledSkillIds(disabled, store);
  return true;
}

/** Merge built-in and custom skills with their current enabled flag. */
export function getAllQcSkills({store = globalThis.localStorage, includeDisabled = false} = {}) {
  const disabled = loadDisabledSkillIds(store);
  const merged = [...BUILTIN_QC_SKILLS, ...loadCustomSkills(store)].map(skill => ({
    ...skill,
    enabled: !disabled.has(skill.id),
  }));
  return includeDisabled ? merged : merged.filter(s => s.enabled);
}

/** Return the compact progressive-disclosure skill index for tool calls (`list_qc_skills`). */
export function listQcSkillsIndex({lang = "zh", query = "", store = globalThis.localStorage} = {}) {
  const isZh = lang === "zh";
  const q = String(query ?? "").trim().toLowerCase();
  const enabled = getAllQcSkills({store, includeDisabled: false});
  const matched = q
    ? enabled.filter(s => (
      s.id.toLowerCase().includes(q) ||
      s.titleZh.toLowerCase().includes(q) ||
      s.titleEn.toLowerCase().includes(q) ||
      s.summaryZh.toLowerCase().includes(q) ||
      s.summaryEn.toLowerCase().includes(q) ||
      (s.tags || []).some(t => t.includes(q))
    ))
    : enabled;
  return {
    count: matched.length,
    skills: matched.map(s => ({
      id: s.id,
      title: isZh ? s.titleZh : s.titleEn,
      summary: isZh ? s.summaryZh : s.summaryEn,
      builtin: s.builtin,
      tags: s.tags,
    })),
  };
}

/** Load the full actionable instructions for one enabled skill (`load_qc_skill`). */
export function loadQcSkillContent(skillId, {lang = "zh", store = globalThis.localStorage} = {}) {
  const isZh = lang === "zh";
  const id = String(skillId ?? "").trim();
  const enabled = getAllQcSkills({store, includeDisabled: false});
  const found = enabled.find(s => s.id === id);
  if (!found) {
    return {
      error: `QC skill '${id}' not found or disabled.`,
      availableSkillIds: enabled.map(s => s.id),
    };
  }
  return {
    id: found.id,
    title: isZh ? found.titleZh : found.titleEn,
    builtin: found.builtin,
    tags: found.tags,
    instructions: isZh ? found.contentZh : found.contentEn,
  };
}

/** Build the tiny progressive-disclosure index block for the Copilot system prompt. */
export function formatSkillsPromptIndex(skills, lang = "zh") {
  const list = Array.isArray(skills) ? skills.filter(s => s.enabled !== false) : [];
  if (!list.length) return "";
  const isZh = lang === "zh";
  const header = isZh
    ? "按需量子化学技能库（仅在问题相关时调用 load_qc_skill 读取详细 SOP，切勿盲目全部加载）："
    : "On-demand QC Skills (call load_qc_skill only for the 1–2 skills relevant to the user's request):";
  const rows = list.map(s => `- \`${s.id}\`: ${isZh ? s.summaryZh : s.summaryEn}`);
  return [header, ...rows].join("\n");
}
