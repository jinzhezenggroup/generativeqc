# Transition1x ωB97X/6-31G(d) measure block

L3 is the primary grid and L5 is the pre-specified second grid.
Both use the protocol in [the measure draft](../PROTOCOL-wb97x-measure-draft.md).
The two Jobs used pinned source `589b5c13e5328cdb108712a7b17f0d97cde2325e`,
library SHA-256 `b70a24a65d62a04e2f431a44292282e366978bd10384281b4341e1d20b164ca0`,
native source identity `1bf369e615b82c964bd94e0edb919e7fba01b80a8b50fd1ffb653906b10518c4`
and campaign config SHA-256 `9cf394473252ce4d27bd5a6fce8964da279175b37d157880e8599ced270c78e3`.
The reference site is GPU4PySCF 1.9.3 with gpu4pyscf-libxc 0.9.0.
The ωB97X and ωB97M-V results use differently configured builds.
See the [pinned configuration and acceptance](../build-589b5c1/) and
[goal round 1](../RESULTS-wb97x-589b5c1.md).

At submission, `origin/master` was `bf3c888e0`, seven commits ahead of
the pinned source. The drift was **read from source, not measured**.
It includes #3523, which changes the Direct range-separated J/K engine
and touches the machinery shared with the DF exact-LR fallback. The
[protocol drift inventory](../PROTOCOL-wb97x-measure-draft.md#pinned-build-and-source-drift)
lists all seven commits.

## Job receipts


| Level | Job | Node | Platform start UTC | Platform finish UTC | Worker start UTC | Worker finish UTC | Platform H100 card-hours |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L3 | t1x-wb97x-measure-l3-589b5c1 | qb-prod-gpu002 | 2026-12-04T07:31:56Z | 2026-12-04T15:44:55Z | 2026-12-04T07:32:02Z | 2026-12-04T15:44:36Z | 8.216388888888888 |
| L5 | t1x-wb97x-measure-l5-589b5c1 | qb-prod-gpu027 | 2026-12-04T07:32:22Z | 2026-12-04T15:51:11Z | 2026-12-04T07:32:29Z | 2026-12-04T15:50:57Z | 8.313611111111111 |

The two Jobs used **16.53 H100 card-hours** from the platform worker-container start and status finish receipts. Both Jobs reported SUCCEEDED. Sources [platform-job.json](measure-wb97x-l3-589b5c1/platform-job.json), [platform-job.json](measure-wb97x-l5-589b5c1/platform-job.json).

L3 exits from the raw step receipts and CPU launcher. `analysis.exit` = 0, `build-identity.exit` = 0, `measure.exit` = 0, `startup-empty.exit` = 0, `startup-warm.exit` = 0, `threads-1.exit` = 0, `threads-8.exit` = 0.

Launch identity check from [build-identity.txt](measure-wb97x-l3-589b5c1/build-identity.txt).

```text
build_identity library_sha256=b70a24a65d62a04e2f431a44292282e366978bd10384281b4341e1d20b164ca0 config/receipt=b70a24a65d62a04e2f431a44292282e366978bd10384281b4341e1d20b164ca0 1bf369e615b82c964bd94e0edb919e7fba01b80a8b50fd1ffb653906b10518c4 b70a24a65d62a04e2f431a44292282e366978bd10384281b4341e1d20b164ca0 1bf369e615b82c964bd94e0edb919e7fba01b80a8b50fd1ffb653906b10518c4
```


| Step | UTC start | UTC finish | Elapsed s | Exit |
| --- | --- | --- | --- | --- |
| measure | 2026-12-04T07:32:02Z | 2026-12-04T14:13:52Z | 24110 | 0 |
| startup-empty | 2026-12-04T14:13:52Z | 2026-12-04T14:37:33Z | 1421 | 0 |
| startup-warm | 2026-12-04T14:37:33Z | 2026-12-04T14:56:58Z | 1165 | 0 |
| threads-1 | 2026-12-04T14:56:58Z | 2026-12-04T15:21:08Z | 1450 | 0 |
| threads-8 | 2026-12-04T15:21:08Z | 2026-12-04T15:44:36Z | 1408 | 0 |

L5 exits from the raw step receipts and CPU launcher. `analysis.exit` = 0, `build-identity.exit` = 0, `measure.exit` = 0, `startup-empty.exit` = 0, `startup-warm.exit` = 0.

Launch identity check from [build-identity.txt](measure-wb97x-l5-589b5c1/build-identity.txt).

```text
build_identity library_sha256=b70a24a65d62a04e2f431a44292282e366978bd10384281b4341e1d20b164ca0 config/receipt=b70a24a65d62a04e2f431a44292282e366978bd10384281b4341e1d20b164ca0 1bf369e615b82c964bd94e0edb919e7fba01b80a8b50fd1ffb653906b10518c4 b70a24a65d62a04e2f431a44292282e366978bd10384281b4341e1d20b164ca0 1bf369e615b82c964bd94e0edb919e7fba01b80a8b50fd1ffb653906b10518c4
```


| Step | UTC start | UTC finish | Elapsed s | Exit |
| --- | --- | --- | --- | --- |
| measure | 2026-12-04T07:32:29Z | 2026-12-04T15:04:40Z | 27131 | 0 |
| startup-empty | 2026-12-04T15:04:40Z | 2026-12-04T15:30:01Z | 1521 | 0 |
| startup-warm | 2026-12-04T15:30:01Z | 2026-12-04T15:50:57Z | 1256 | 0 |

## L3 measure

Steady times are per returned endpoint. The configuration-weighted attempted-label seconds and QC-passed throughput use all attempts. Peak device memory is sampled separately. Sources [stream_analyze.json](measure-wb97x-l3-589b5c1/stream_analyze.json) and [memory_peaks.json](measure-wb97x-l3-589b5c1/memory_peaks.json).


| Arm | Sampled → returned → converged → QC | Steady mean s | Steady p50 s | Steady p90 s | Weighted s/attempt | QC labels/H100-h | SCF iterations p50 | Sampled peak MiB | Post-call max process MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gqc-df | 1200 → 1200 → 1200 → 1200 | 0.8740616497398392 | 0.7839445680147037 | 1.0222574202110992 | 0.874715738109545 | 4115.622759664071 | 13.0 | 12663 | 742 |
| gpu4pyscf-df | 1200 → 1200 → 1200 → 1200 | 0.8838819980807603 | 0.8900602764915675 | 0.992336174286902 | 0.8899415060215268 | 4045.2096858520044 | 11.0 | 2453 | 1296 |
| gqc-direct | 1200 → 1200 → 1200 → 1200 | 6.231546688337015 | 6.298442150000483 | 8.525004271161743 | 6.291799421929543 | 572.1733575060418 | 13.0 | 20141 | 628 |
| gpu4pyscf-direct | 1200 → 1200 → 1200 → 1200 | 7.901554078022406 | 7.789237992488779 | 8.904768125736155 | 7.915928802162744 | 454.77922932005515 | 11.0 | 3159 | 2480 |

Throughput is GenerativeQC divided by GPU4PySCF. The cold and warm dataset-hours ratios use GPU4PySCF divided by GenerativeQC. The throughput calculation is common to both cache projections. The warm-cache hours interval pairs arms within each bootstrap cohort and independently resamples the measure streams and eligible short-tune start-up streams within bins. Sources [stream_analyze.json](measure-wb97x-l3-589b5c1/stream_analyze.json) and [warm_cache_ratios.json](measure-wb97x-l3-589b5c1/warm_cache_ratios.json).


| Metric | J/K | Ratio | 95% CI low | 95% CI high | 95% CI relative width |
| --- | --- | --- | --- | --- | --- |
| Steady throughput | df | 1.0174065324866433 | 0.9771059028224561 | 1.058259343436499 | 0.07976500840396201 |
| Cold-cache dataset hours | df | 1.0326189211848815 | 0.991926307010703 | 1.0737645360119423 | 0.07925307906166766 |
| Steady throughput | direct | 1.2581343223645103 | 1.2089250228872646 | 1.3131583809696428 | 0.08284755946128575 |
| Cold-cache dataset hours | direct | 1.2598476912900132 | 1.2106173748687812 | 1.314882710850983 | 0.08276027070815208 |
| Warm-cache dataset hours | df | 1.0173030734120203 | 0.97716996629661 | 1.0578911674626386 | 0.07934823286760627 |
| Warm-cache dataset hours | direct | 1.2579800389379263 | 1.208813146738259 | 1.3129792420312711 | 0.0828042513146364 |

Dataset GPU-hours terms from [stream_analyze.json](measure-wb97x-l3-589b5c1/stream_analyze.json) and [dataset_hours.json](measure-wb97x-l3-589b5c1/dataset_hours.json).


| Arm | Steady h | Cold start-up h | Cold total h | Warm start-up h | One-time compilation h | Warm total h |
| --- | --- | --- | --- | --- | --- | --- |
| gpu4pyscf-df | 2379.2571331127087 | 54.62266964452177 | 2433.8798027572307 | 10.870110885498386 | 0.0036579235819123707 | 2390.1309019217892 |
| gpu4pyscf-direct | 21163.222459367422 | 69.45967422648093 | 21232.682133593902 | 29.50699731377917 | 0.003213174710558219 | 21192.73266985591 |
| gqc-df | 2338.5510679763047 | 18.446032139262634 | 2356.997100115567 | 10.926650647244726 | -2.1104909529006393e-06 | 2349.477716513058 |
| gqc-direct | 16821.115268196267 | 32.25699290049468 | 16853.37226109676 | 25.521453868103272 | -3.95393567077458e-05 | 16846.63668252501 |

Short-tune start-up from [startup_analyze.json](measure-wb97x-l3-589b5c1/startup_analyze.json). Times are seconds. Warm aggregates exclude the first persistent-cache process. Compilation is the paired mean of empty minus warm overhead.


| Arm | Empty / warm n | Overhead mean, empty / warm | Import mean, empty / warm | Setup mean, empty / warm | Warm-up mean, empty / warm | First persistent-cache overhead | Compilation mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gpu4pyscf-df | 12 / 11 | 16.93877393233318 / 3.8981485771205784 | 0.06829822194413282 / 0.06758786564354193 | 1.2383406450680923 / 1.242590140762993 | 15.061069488263456 / 1.9865502352847464 | [17.063678579055704] | 13.168524894884534 |
| gpu4pyscf-direct | 12 / 11 | 22.303721435338957 / 10.781270041003484 | 0.06932857499729532 / 0.06797480816021562 | 1.260795407734501 / 1.2419839953813194 | 20.34939822758315 / 8.85214752018113 | [22.058444141992368] | 11.56742895800959 |
| gqc-df | 12 / 11 | 3.914441984069223 / 3.975452783581039 | 0.06931047902132075 / 0.06837566499598324 | 2.059395990218036 / 2.060758858538148 | 1.188452072237851 / 1.25438745661681 | [3.9846358611248434] | -0.007597767430442301 |
| gqc-direct | 12 / 11 | 9.094067629572237 / 9.423655621326445 | 0.06751702418356824 / 0.06691036288711158 | 2.0178291640768293 / 2.0370805650123986 | 6.37884760266752 / 6.536246329450726 | [6.884003971121274] | -0.1423416841478849 |

## L5 measure

Steady times are per returned endpoint. The configuration-weighted attempted-label seconds and QC-passed throughput use all attempts. Peak device memory is sampled separately. Sources [stream_analyze.json](measure-wb97x-l5-589b5c1/stream_analyze.json) and [memory_peaks.json](measure-wb97x-l5-589b5c1/memory_peaks.json).


| Arm | Sampled → returned → converged → QC | Steady mean s | Steady p50 s | Steady p90 s | Weighted s/attempt | QC labels/H100-h | SCF iterations p50 | Sampled peak MiB | Post-call max process MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gqc-df | 1200 → 1200 → 1200 → 1200 | 1.3295180765135834 | 1.2483155995141715 | 1.5923354246187955 | 1.333793409473524 | 2699.068667179121 | 13.0 | 12691 | 742 |
| gpu4pyscf-df | 1200 → 1200 → 1200 → 1200 | 1.364510573532122 | 1.3778800326399505 | 1.551745949080214 | 1.375881935711759 | 2616.503572406945 | 11.0 | 2479 | 1612 |
| gqc-direct | 1200 → 1200 → 1200 → 1200 | 6.850949580236726 | 6.971085914876312 | 9.274905415158718 | 6.9146846822563806 | 520.6311155789765 | 13.0 | 20167 | 628 |
| gpu4pyscf-direct | 1200 → 1200 → 1200 → 1200 | 8.587781367629068 | 8.403916486073285 | 9.688676272798332 | 8.621118804541638 | 417.57921235275245 | 11.0 | 3453 | 2774 |

Throughput is GenerativeQC divided by GPU4PySCF. The cold and warm dataset-hours ratios use GPU4PySCF divided by GenerativeQC. The throughput calculation is common to both cache projections. The warm-cache hours interval pairs arms within each bootstrap cohort and independently resamples the measure streams and eligible short-tune start-up streams within bins. Sources [stream_analyze.json](measure-wb97x-l5-589b5c1/stream_analyze.json) and [warm_cache_ratios.json](measure-wb97x-l5-589b5c1/warm_cache_ratios.json).


| Metric | J/K | Ratio | 95% CI low | 95% CI high | 95% CI relative width |
| --- | --- | --- | --- | --- | --- |
| Steady throughput | df | 1.0315555062270463 | 1.0032413773386468 | 1.0602635111281327 | 0.05527781437379601 |
| Cold-cache dataset hours | df | 1.0414705768449424 | 1.0130380831465997 | 1.0703630527704244 | 0.055042332350364084 |
| Steady throughput | direct | 1.2467840835409458 | 1.201112104021851 | 1.296194400885609 | 0.07626203936909282 |
| Cold-cache dataset hours | direct | 1.2483286479959856 | 1.2026777009956875 | 1.297716515660044 | 0.07613284756135967 |
| Warm-cache dataset hours | df | 1.0313928593473938 | 1.0031762651064196 | 1.0599860013339468 | 0.0550805987385575 |
| Warm-cache dataset hours | direct | 1.2466412449426276 | 1.2010327582023523 | 1.296007527240507 | 0.07618452335300802 |

Dataset GPU-hours terms from [stream_analyze.json](measure-wb97x-l5-589b5c1/stream_analyze.json) and [dataset_hours.json](measure-wb97x-l5-589b5c1/dataset_hours.json).


| Arm | Steady h | Cold start-up h | Cold total h | Warm start-up h | One-time compilation h | Warm total h |
| --- | --- | --- | --- | --- | --- | --- |
| gpu4pyscf-df | 3678.418061988829 | 56.66406557759865 | 3735.0821275664275 | 11.757750214859907 | 0.0034352597785229336 | 3690.179247463467 |
| gpu4pyscf-direct | 23048.546755410727 | 72.29001677314494 | 23120.836772183873 | 30.49065369551303 | 0.0031591506835397785 | 23079.040568256925 |
| gqc-df | 3565.89445723845 | 20.45950283364334 | 3586.353960072094 | 11.965522974903125 | 1.1757505620180657e-05 | 3577.8599919708586 |
| gqc-direct | 18486.397973537965 | 35.03611299132497 | 18521.43408652929 | 26.578922270664414 | 2.624613404593835e-06 | 18512.976898433244 |

Short-tune start-up from [startup_analyze.json](measure-wb97x-l5-589b5c1/startup_analyze.json). Times are seconds. Warm aggregates exclude the first persistent-cache process. Compilation is the paired mean of empty minus warm overhead.


| Arm | Empty / warm n | Overhead mean, empty / warm | Import mean, empty / warm | Setup mean, empty / warm | Warm-up mean, empty / warm | First persistent-cache overhead | Compilation mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gpu4pyscf-df | 12 / 11 | 16.56130332616158 / 4.231640279208395 | 0.06678521749563515 / 0.0667401800270785 | 1.3060011309571564 / 1.267158045645126 | 14.583633199023703 / 2.2962029023857955 | [16.17196612805128] | 12.36693520268256 |
| gpu4pyscf-direct | 12 / 11 | 22.250859801967938 / 10.91317361453548 | 0.06771653525841732 / 0.06665396216240796 | 1.2776293825202931 / 1.2566330251283944 | 20.280443378530133 / 9.001509790139442 | [21.818631429225206] | 11.372942460743202 |
| gqc-df | 12 / 11 | 4.341493946616538 / 4.330058666665784 | 0.06757735810242593 / 0.06572637021202933 | 2.0897342431902266 / 2.0257324245335027 | 1.6093735325848684 / 1.6446940443817188 | [4.098704075440764] | 0.042327020232650364 |
| gqc-direct | 12 / 11 | 9.599438024451956 / 9.81470610294491 | 0.0659965982583041 / 0.06570991238748486 | 2.067562062138071 / 2.028609080663459 | 6.898846204353807 / 7.122461112808775 | [7.106039477977902] | 0.009448608256537806 |

## L3 thread sensitivity

Common returned short-tune endpoints from [compare_runs.json](measure-wb97x-l3-589b5c1/compare_runs.json).


| Arm | Paired n | 1-thread mean s | 8-thread mean s | 8 / 1 | Passed 1 / 8 | Max abs ΔE (Eh) | Max abs ΔF (Eh/Bohr) | Mean iterations 1 / 8 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gpu4pyscf-df | 36 | 0.9006870728076642 | 0.8665869302219815 | 0.962139855655545 | 36 / 36 | 1.1368683772161603e-12 | 5.800284696988456e-10 | 11.61111111111111 / 11.61111111111111 |
| gpu4pyscf-direct | 36 | 8.345314432992987 | 7.720914009551052 | 0.9251795209808531 | 36 / 36 | 1.8189894035458565e-12 | 3.6770586575585185e-13 | 11.61111111111111 / 11.61111111111111 |
| gqc-df | 36 | 0.7620989618202051 | 0.759275336048126 | 0.9962949355483505 | 36 / 36 | 0.0 | 1.1546319456101628e-13 | 13.416666666666666 / 13.416666666666666 |
| gqc-direct | 36 | 6.074273232972094 | 6.043196665313896 | 0.9948839035607571 | 36 / 36 | 2.8421709430404007e-13 | 1.6058265828178264e-12 | 13.416666666666666 / 13.416666666666666 |


| J/K | Paired n | GPU4PySCF / GQC, 1 thread | GPU4PySCF / GQC, 8 threads |
| --- | --- | --- | --- |
| df | 36 | 1.1818505442606217 | 1.1413342289404402 |
| direct | 36 | 1.3738786704050998 | 1.2776208416096635 |

## Goal-round tune and measure comparison

Tune source files are `R/analysis/retune-wb97x-589b5c1/tune-l{3,5}-estimate.json`. The measure sources are the two linked `stream_analyze.json` files above.


| Level | J/K | Metric | Goal round 1, tune block [95% CI] | Measure block [95% CI] |
| --- | --- | --- | --- | --- |
| L3 | df | Steady throughput | 1.1220116027024096 [1.0709722170145435, 1.1788924817547202] | 1.0174065324866433 [0.9771059028224561, 1.058259343436499] |
| L3 | df | Cold-cache dataset hours | 1.1265065702741037 [1.0755502520048215, 1.1833957808656757] | 1.0326189211848815 [0.991926307010703, 1.0737645360119423] |
| L3 | direct | Steady throughput | 1.267499141849633 [1.1776088504076563, 1.3739141029146458] | 1.2581343223645103 [1.2089250228872646, 1.3131583809696428] |
| L3 | direct | Cold-cache dataset hours | 1.269306987092241 [1.179371571093183, 1.3758038812497773] | 1.2598476912900132 [1.2106173748687812, 1.314882710850983] |
| L5 | df | Steady throughput | 1.111036486362112 [1.0812120697602445, 1.1425998829812274] | 1.0315555062270463 [1.0032413773386468, 1.0602635111281327] |
| L5 | df | Cold-cache dataset hours | 1.1148109355872207 [1.0852264624476033, 1.1463658364532234] | 1.0414705768449424 [1.0130380831465997, 1.0703630527704244] |
| L5 | direct | Steady throughput | 1.2015452734507994 [1.1129070243537114, 1.305839151184326] | 1.2467840835409458 [1.201112104021851, 1.296194400885609] |
| L5 | direct | Cold-cache dataset hours | 1.203376041677823 [1.1146763816515488, 1.307722923277264] | 1.2483286479959856 [1.2026777009956875, 1.297716515660044] |

Extension rule at 25% relative width. Triggering primary ratios: 0.

## Engine agreement

Frozen caps are from the pre-measure freeze. The baseline candidate DF energy cap is 3e-8 Eh. Exceedances use absolute energy and maximum absolute force-component differences. Sources [cap_sensitivity.json](measure-wb97x-l3-589b5c1/cap_sensitivity.json) and [engine_agreement.json](measure-wb97x-l3-589b5c1/engine_agreement.json), [cap_sensitivity.json](measure-wb97x-l5-589b5c1/cap_sensitivity.json) and [engine_agreement.json](measure-wb97x-l5-589b5c1/engine_agreement.json).


| Level | J/K | Paired n | Max abs ΔE | Frozen E cap | Baseline E candidate | Max abs ΔF | Frozen F cap | Frozen E exceedances | Baseline E exceedances | Frozen F exceedances |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L3 | df | 1200 | 2.2759877538192086e-08 | 4e-08 | 3e-08 | 1.3829088786110333e-05 | 5e-05 | 0 | 0 | 0 |
| L3 | direct | 1200 | 5.126707947056275e-10 | 5e-09 | — | 1.3824167121812003e-05 | 5e-05 | 0 | — | 0 |
| L5 | df | 1200 | 2.2758342765882844e-08 | 4e-08 | 3e-08 | 1.3823050973971185e-05 | 5e-05 | 0 | 0 | 0 |
| L5 | direct | 1200 | 5.125571078679059e-10 | 5e-09 | — | 1.3818030299206363e-05 | 5e-05 | 0 | — | 0 |

Exceedance IDs for either DF energy value, the Direct energy cap or the force caps: none.

## Quiet-period activity

The quiet window was 2026-12-04T07:32:02Z to 2026-12-04T15:51:11Z (L5 worker finish 2026-12-04T15:50:57Z). Known project GPU, build or bulk shared-mount I/O overlaps: 0. The scan covered the recorded START/END windows, matching t1x and HORM Jobs and the project notebooks. The replay notebook was idle after 07:13Z on qb-prod-gpu013. Its prior GPU window and the platform's later idle-reclaim, image commit and registry push are recorded with source lines. The window diagnostic was skipped. Activity by the user's own Codex sessions and by njzjz-bot is unknown. [Activity scan](activity-wb97x-589b5c1.json)

## Exact long-range route accounting

The separate replay ran from 2026-12-04T15:58:23Z to 2026-12-04T16:52:21Z on qb-prod-gpu081 for 0.8994444444444445 H100 card-hours. It exited 0. The recorded goal-round replay used 590 s for 550 production IDs. The same per-ID rate projects 2574.545 s (0.715152 H100 card-h) for 2,400 measure IDs. Stream startup and the two diagnostic roles per stream can add time. The adapted goal-round sidecar called the frozen measure worker's GQC DF E+F runner and read its KS route diagnostic. It joined the sidecar to the timed records by stream, structure ID and role. The shared binary, campaign config and frozen gates passed preflight. [Replay window](route-replay-wb97x-589b5c1/replay.window)

The historical `fallback_accounting.py` CLI is limited to the ωB97M-V builds. The paired-removal sensitivity follows its removal and overhead accounting and calls the frozen `stream_analyze.dataset_estimate` with the same manifest, bins and paired bootstrap. It drops each exact-LR production ID from both DF arms. Unknown routes, if present, stay in the estimate. The timed full-cohort results above are retained.

### L3 route replay


| Route | Production | Warm-up | Repeat-first |
| --- | --- | --- | --- |
| fitted | 1184 | 60 | 58 |
| exact | 16 | 0 | 2 |
| unknown | 0 | 0 | 0 |

Exact-LR production IDs: `t1x:C3H7NO/rxn3582:79`, `t1x:C4H3NO/rxn9431:53`, `t1x:C4H5N3/rxn6769:2544`, `t1x:C4H5NO2/rxn5175:1205`, `t1x:C4H6N2/rxn1009:1218`, `t1x:C4H6O2/rxn9186:1772`, `t1x:C4H6O2/rxn9324:362`, `t1x:C5H11NO/rxn10024:1561`, `t1x:C5H12O2/rxn9646:3594`, `t1x:C5H12O2/rxn9652:1022`, `t1x:C5H7NO/rxn8559:561`, `t1x:C5H8O/rxn4770:374`, `t1x:C5H9NO/rxn5222:1016`, `t1x:C5H9NO/rxn6736:436`, `t1x:C7H14/rxn5889:1358`, `t1x:C7H14/rxn5889:613`.

Production maxima and flags from [accounting-l3.json](route-replay-wb97x-589b5c1/accounting-l3.json).


| Statistic | Compared n | Maximum | ID | Flag threshold |
| --- | --- | --- | --- | --- |
| abs_energy_delta_eh | 1200 | 2.2737367544323206e-13 | t1x:C5H11NO/rxn10024:1561 | 1e-08 |
| max_force_delta_eh_per_bohr | 1200 | 1.7994494783124537e-12 | t1x:C5H7NO/rxn8559:561 | 1e-06 |

Replay-vs-measure tolerance flags: none.

Timed production seconds from the measure runs, stratified by the GQC route.


| GQC route | Arm | n | Mean s | Median s | P10 s | P90 s |
| --- | --- | --- | --- | --- | --- | --- |
| fitted | gqc-df | 1184 | 0.8026230538685136 | 0.779976872028783 | 0.5522862262674607 | 1.0114268359495326 |
| fitted | gpu4pyscf-df | 1184 | 0.8836380755658595 | 0.8900576284504496 | 0.7554272305220365 | 0.9925638640765101 |
| exact | gqc-df | 16 | 6.160517744217941 | 6.428940399957355 | 4.208669843501411 | 7.896693698479794 |
| exact | gpu4pyscf-df | 16 | 0.9019322641834151 | 0.9103098405175842 | 0.8087077550007962 | 0.9803315189783461 |
| unknown | gqc-df | 0 | — | — | — | — |
| unknown | gpu4pyscf-df | 0 | — | — | — | — |


| Coverage | Metric | DF ratio | 95% CI low | 95% CI high | 95% CI relative width |
| --- | --- | --- | --- | --- | --- |
| all | Steady throughput | 1.0174065324866433 | 0.9771059028224561 | 1.058259343436499 | 0.07976500840396201 |
| all | Cold-cache dataset hours | 1.0326189211848815 | 0.991926307010703 | 1.0737645360119423 | 0.07925307906166766 |
| without_exact | Steady throughput | 1.1000122463545092 | 1.0746974834667702 | 1.1271714403203072 | 0.04770306605898084 |
| without_exact | Cold-cache dataset hours | 1.1157508888838759 | 1.0901535209085245 | 1.143204991807215 | 0.047547773815138666 |
| all | Warm-cache dataset hours | 1.0173030734120203 | 0.97716996629661 | 1.0578911674626386 | 0.07934823286760627 |
| without_exact | Warm-cache dataset hours | 1.0994852192478195 | 1.074261389606579 | 1.1266001505393548 | 0.04760296911365659 |

### L5 route replay


| Route | Production | Warm-up | Repeat-first |
| --- | --- | --- | --- |
| fitted | 1184 | 60 | 58 |
| exact | 16 | 0 | 2 |
| unknown | 0 | 0 | 0 |

Exact-LR production IDs: `t1x:C3H7NO/rxn3582:79`, `t1x:C4H3NO/rxn9431:53`, `t1x:C4H5N3/rxn6769:2544`, `t1x:C4H5NO2/rxn5175:1205`, `t1x:C4H6N2/rxn1009:1218`, `t1x:C4H6O2/rxn9186:1772`, `t1x:C4H6O2/rxn9324:362`, `t1x:C5H11NO/rxn10024:1561`, `t1x:C5H12O2/rxn9646:3594`, `t1x:C5H12O2/rxn9652:1022`, `t1x:C5H7NO/rxn8559:561`, `t1x:C5H8O/rxn4770:374`, `t1x:C5H9NO/rxn5222:1016`, `t1x:C5H9NO/rxn6736:436`, `t1x:C7H14/rxn5889:1358`, `t1x:C7H14/rxn5889:613`.

Production maxima and flags from [accounting-l5.json](route-replay-wb97x-589b5c1/accounting-l5.json).


| Statistic | Compared n | Maximum | ID | Flag threshold |
| --- | --- | --- | --- | --- |
| abs_energy_delta_eh | 1200 | 2.2737367544323206e-13 | t1x:C5H12O2/rxn9652:1022 | 1e-08 |
| max_force_delta_eh_per_bohr | 1200 | 3.0304647680168273e-12 | t1x:C4H3NO/rxn9431:53 | 1e-06 |

Replay-vs-measure tolerance flags: none.

Timed production seconds from the measure runs, stratified by the GQC route.


| GQC route | Arm | n | Mean s | Median s | P10 s | P90 s |
| --- | --- | --- | --- | --- | --- | --- |
| fitted | gqc-df | 1184 | 1.2574210275669355 | 1.2424657701049 | 0.8909409007057547 | 1.5826434263028204 |
| fitted | gpu4pyscf-df | 1184 | 1.3637762291669984 | 1.3772409630473703 | 1.144527975935489 | 1.549529618723318 |
| exact | gqc-df | 16 | 6.664699698565528 | 6.9139380026608706 | 4.614535920554772 | 8.428499733563513 |
| exact | gpu4pyscf-df | 16 | 1.418852056551259 | 1.4502645879983902 | 1.2342159999534488 | 1.5556021390948445 |
| unknown | gqc-df | 0 | — | — | — | — |
| unknown | gpu4pyscf-df | 0 | — | — | — | — |


| Coverage | Metric | DF ratio | 95% CI low | 95% CI high | 95% CI relative width |
| --- | --- | --- | --- | --- | --- |
| all | Steady throughput | 1.0315555062270463 | 1.0032413773386468 | 1.0602635111281327 | 0.05527781437379601 |
| all | Cold-cache dataset hours | 1.0414705768449424 | 1.0130380831465997 | 1.0703630527704244 | 0.055042332350364084 |
| without_exact | Steady throughput | 1.0851392925821635 | 1.066791034111118 | 1.1048208877413181 | 0.03504605711927132 |
| without_exact | Cold-cache dataset hours | 1.095245005541912 | 1.0768161067256243 | 1.1150808915533463 | 0.03493719180101544 |
| all | Warm-cache dataset hours | 1.0313928593473938 | 1.0031762651064196 | 1.0599860013339468 | 0.0550805987385575 |
| without_exact | Warm-cache dataset hours | 1.084779743293671 | 1.066512693650561 | 1.104362984722891 | 0.03489214405627352 |

## Comparison with the published labels

L3. `measure-production` contains 1200 distinct production configurations. The published ORCA labels are converted from eV and eV/Å with the same CODATA 2014 factors as the tune analysis. The conversion factors are 27.211386024367243 eV/Eh and 0.5291772105638411 Å/Bohr. Each comparison uses QC-passing matched IDs, and energy offsets are removed separately by reaction. Signed offsets are label minus computed for the program comparison and first minus second for paired methods. Source [label_comparison.json.xz](measure-wb97x-l3-589b5c1/label_comparison.json.xz).


| Comparison group | Arm or pair | n | Min stream offset (Eh) | Max stream offset (Eh) | Centered E RMS (Eh) | Centered E max (Eh) | Force RMS (Eh/Bohr) | Force max (Eh/Bohr) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| programs | gqc-df | 1200 | -0.0003120929487891999 | -4.216262438205831e-05 | 2.7110004869207972e-05 | 0.0001507623852035067 | 7.47036185471341e-05 | 0.0004974846631334946 |
| programs | gpu4pyscf-df | 1200 | -0.00031209345361276063 | -4.216246765054166e-05 | 2.7109901246607956e-05 | 0.00015076137124481193 | 7.467901260797969e-05 | 0.0005009237345944368 |
| programs | gqc-direct | 1200 | -0.0004324123629885435 | -0.00010019222996504595 | 2.864873437891819e-05 | 0.000183506906051889 | 7.835589321537767e-05 | 0.0004944829537382274 |
| programs | gpu4pyscf-direct | 1200 | -0.0004324123922060608 | -0.00010019221920742893 | 2.8648729574352684e-05 | 0.00018350702910936435 | 7.833127666484191e-05 | 0.0004979208425065591 |
| between_programs | gqc-df_minus_gpu4pyscf-df | 1200 | -5.4351573908206776e-09 | 8.674135187902721e-10 | 2.092188966564156e-09 | 2.068206015337637e-08 | 8.995509261418673e-07 | 1.3829088786110333e-05 |
| between_programs | gqc-direct_minus_gpu4pyscf-direct | 1200 | -9.395364486408652e-11 | 5.786091605841648e-11 | 8.545250381125415e-11 | 5.418456794359372e-10 | 8.971199680623228e-07 | 1.3824167121812003e-05 |
| direct_minus_df | gqc | 1200 | 3.127703763254886e-05 | 0.0001425084801212506 | 6.7251151518468566e-06 | 3.274452084838231e-05 | 1.1733297412742347e-05 | 6.146006550444838e-05 |
| direct_minus_df | gpu4pyscf | 1200 | 3.127233483724012e-05 | 0.00014250837863869493 | 6.7251647513250406e-06 | 3.274565786455241e-05 | 1.1731968483450997e-05 | 6.145589701489484e-05 |

L5. `measure-production` contains 1200 distinct production configurations. The published ORCA labels are converted from eV and eV/Å with the same CODATA 2014 factors as the tune analysis. The conversion factors are 27.211386024367243 eV/Eh and 0.5291772105638411 Å/Bohr. Each comparison uses QC-passing matched IDs, and energy offsets are removed separately by reaction. Signed offsets are label minus computed for the program comparison and first minus second for paired methods. Source [label_comparison.json.xz](measure-wb97x-l5-589b5c1/label_comparison.json.xz).


| Comparison group | Arm or pair | n | Min stream offset (Eh) | Max stream offset (Eh) | Centered E RMS (Eh) | Centered E max (Eh) | Force RMS (Eh/Bohr) | Force max (Eh/Bohr) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| programs | gqc-df | 1200 | -0.00031420298176385584 | -5.725369393019264e-05 | 2.970500400655622e-05 | 0.0001311299569692892 | 8.06796740497208e-05 | 0.000495268841800892 |
| programs | gpu4pyscf-df | 1200 | -0.00031420348692563494 | -5.725353672119127e-05 | 2.9704959777565755e-05 | 0.00013112894506264183 | 8.066714794093983e-05 | 0.0004893415796788846 |
| programs | gqc-direct | 1200 | -0.00043452093862015315 | -0.00010483732987154326 | 3.125451513065583e-05 | 0.00016386923173570265 | 8.419242246730753e-05 | 0.0005168744454412875 |
| programs | gpu4pyscf-direct | 1200 | -0.0004345209677865114 | -0.00010483731896897553 | 3.125450844552004e-05 | 0.00016386935627394906 | 8.417949731745779e-05 | 0.0005109511231579576 |
| between_programs | gqc-df_minus_gpu4pyscf-df | 1200 | -5.435390448838006e-09 | 8.677289997649495e-10 | 2.092268030186448e-09 | 2.0681056867033476e-08 | 8.992770173247842e-07 | 1.3823050973971185e-05 |
| between_programs | gqc-direct_minus_gpu4pyscf-direct | 1200 | -9.443681392440339e-11 | 5.4362203627533746e-11 | 8.552574979655926e-11 | 5.404103831097018e-10 | 8.970638107837888e-07 | 1.3818030299206363e-05 |
| direct_minus_df | gqc | 1200 | 3.127547974486333e-05 | 0.0001425066343756498 | 6.724820611436193e-06 | 3.273927476641348e-05 | 1.1733198500322695e-05 | 6.145622130659945e-05 |
| direct_minus_df | gpu4pyscf | 1200 | 3.127077690976421e-05 | 0.00014250653274530122 | 6.72487000233389e-06 | 3.274041121130722e-05 | 1.1731775348046614e-05 | 6.145213360397861e-05 |

The raw compacted records and source-file hash indices are available for [L3](records-wb97x-l3-589b5c1/streams.json) and [L5](records-wb97x-l5-589b5c1/streams.json).
