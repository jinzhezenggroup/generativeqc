import assert from "node:assert/strict";
import {readdir, readFile} from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {parseCube} from "./cube.mjs";

const url = new URL(process.env.GQC_WEB_URL ?? "http://127.0.0.1:8765/");
const packaged = process.env.GQC_WEB_PACKAGE === "1";
const fullNativeCatalog = process.env.GQC_WEB_FULL_NATIVE_CATALOG === "1";
const pw = await import(process.env.PLAYWRIGHT_MODULE
  ? pathToFileURL(process.env.PLAYWRIGHT_MODULE) : "playwright");
const chromium = pw.chromium ?? pw.default?.chromium;
const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH,
  args: ["--disable-gpu"]});

async function fillXyz(page, text) {
  await page.locator('[data-input-tab="xyz"]').click();
  await page.locator("#xyz").fill(text);
}

async function clickPreset(page, preset) {
  await page.locator('[data-input-tab="presets"]').click();
  await page.locator(`[data-preset="${preset}"]`).click();
}

async function openResultTab(page, tab) {
  await page.locator(`[data-result-tab="${tab}"]`).click();
}

async function checkStartupRecovery() {
  const page = await browser.newPage({serviceWorkers: "block"});
  try {
    await page.route("**/orbitals.mjs", route => route.abort());
    await page.goto(url.href);
    await page.waitForSelector('#engine[data-state="error"]');
    assert.match(await page.locator("#job-status").textContent(), /页面脚本加载失败/);
    assert.equal(await page.locator("#run").isDisabled(), true);
    await page.unroute("**/orbitals.mjs");
    await page.route("**/generativeqc_web*.wasm", route => route.fulfill({status: 503}));
    // Page bootstrap failures reload the page; Worker failures retry in place.
    await page.locator("#retry-wasm").click();
    await page.waitForFunction(() => document.querySelector("#job-status").textContent.includes("HTTP 503"));
    assert.match(await page.locator("#job-status").textContent(), /WASM 下载失败/);
    await fillXyz(page, "H 0 0 0\nH 0 0 .74");
    await page.unroute("**/generativeqc_web*.wasm");
    await page.clock.install();
    let release;
    const stalled = new Promise(resolve => { release = resolve; });
    await page.route("**/generativeqc_web*.wasm", async route => {
      await stalled;
      await route.abort().catch(() => {}); // The Worker may already have terminated.
    });
    try {
      await page.locator("#retry-wasm").click();
      await page.waitForFunction(() => document.querySelector("#engine").textContent === "WASM 下载");
      assert.equal(await page.locator("#wasm-progress").isVisible(), true);
      assert.equal(await page.locator("#wasm-progress").getAttribute("value"), null);
      await page.clock.fastForward(31000);
      assert.match(await page.locator("#job-status").textContent(), /WASM 下载超时/);
      assert.equal(await page.locator("#wasm-progress").isHidden(), true);
    } finally {
      release();
      await page.unroute("**/generativeqc_web*.wasm");
    }
    await page.locator("#retry-wasm").click();
    await page.waitForSelector('#engine[data-state="ready"]');
    assert.equal(await page.locator("#xyz").inputValue(), "H 0 0 0\nH 0 0 .74");
    assert.equal(await page.locator("#retry-wasm").isHidden(), true);
    assert.equal(await page.locator("#wasm-progress").isHidden(), true);
    assert.equal(await page.locator("#run").isEnabled(), true);
  } finally {
    await page.close();
  }
}

async function checkShardRecovery() {
  const page = await browser.newPage({serviceWorkers: "block"});
  try {
    await page.route("**/part-00", async route => {
      const response = await route.fetch();
      const body = await response.body();
      body[100] ^= 1;
      await route.fulfill({response, body});
    });
    await page.goto(url.href);
    await page.waitForSelector('#engine[data-state="error"]');
    assert.match(await page.locator("#job-status").textContent(), /分片 1 校验失败/);
    assert.ok(await page.locator("#run").isDisabled());
    await fillXyz(page, "H 0 0 0\nH 0 0 .74");
    await page.unroute("**/part-00");
    await page.locator("#retry-wasm").click();
    await page.waitForSelector('#engine[data-state="ready"]');
    assert.equal(await page.locator("#xyz").inputValue(), "H 0 0 0\nH 0 0 .74");
  } finally {
    await page.close();
  }
}

async function checkThreadedFallback() {
  const page = await browser.newPage({serviceWorkers: "block"});
  try {
    // Simulate a browser (such as restricted Safari/iOS WebViews) where the
    // threaded glue or nested pthread workers cannot initialize.
    await page.route("**/generativeqc_web_mt.mjs", route => route.abort());
    await page.goto(url.href);
    await page.waitForSelector('#engine[data-state="ready"]');
    assert.equal(await page.locator("#engine-tag").textContent(), "WASM · FP64");
    await page.locator("#run").click();
    await page.waitForFunction(() => {
      const status = document.querySelector("#job-status");
      return status.textContent.includes("已收敛") || status.dataset.error === "true";
    });
    assert.match(await page.locator("#job-status").textContent(), /已收敛/);
  } finally {
    await page.close();
  }
}

async function checkPolarizedBasisAndPackedSolve() {
  const page = await browser.newPage({serviceWorkers: "block"});
  try {
    await page.goto(url.href);
    await page.waitForSelector('#engine[data-state="ready"]');
    await page.locator('[data-ui-mode="pro"]').click();
    await page.locator("#method").selectOption("b3lyp");
    await page.locator("#basis").selectOption({label: "6-31G(d,p)"});
    // Non-minimal polarized bases auto-enable RI/DF with a matched JK-fitting set.
    assert.equal(await page.locator("#use-scf-df").isChecked(), true);
    assert.equal(await page.locator("#auxiliary-basis").inputValue(), "def2-universal-jkfit");
    // Uncheck RI/DF manually to verify exact Direct 4-center ERI parity against PySCF
    // and ensure the manual override is respected when switching to 6-31G(d) below.
    await page.locator("#use-scf-df").uncheck();
    await page.locator("#with-forces").check();
    await page.locator("#run").click();
    await page.waitForFunction(() => document.querySelector("#job-status").textContent.includes("已收敛"));
    // Independent PySCF Cartesian B3LYP/6-31G** reference at grid level 3.
    const energy = Number(await page.locator("#metrics strong").first().textContent());
    assert.ok(Math.abs(energy + 76.41962632711656) < 1e-5, `water energy: ${energy}`);
    assert.match(await page.locator("#job-log").textContent(), /Basis: 6-31G\(d,p\)[\s\S]*Analytic forces/);

    // Benzene has 102 Cartesian AOs with 6-31G(d); require a real converged
    // solution where dense ERIs alone would exceed the 512 MiB WASM heap.
    const benzene = [["C", 1.397], ["H", 2.479]].flatMap(([element, radius]) =>
      Array.from({length: 6}, (_, index) => {
        const angle = index * Math.PI / 3;
        return `${element} ${radius * Math.cos(angle)} ${radius * Math.sin(angle)} 0`;
      }));
    await fillXyz(page, benzene.join("\n"));
    await page.locator("#basis").selectOption("6-31g-d");
    assert.equal(await page.locator("#use-scf-df").isChecked(), false);
    await page.locator("#with-forces").uncheck();
    await page.locator("#run").click();
    await page.waitForSelector('#calculation-activity:not([hidden])');
    await page.waitForFunction(() => {
      const status = document.querySelector("#job-status");
      return status.textContent.includes("SCF 第") || status.dataset.error === "true";
    }, undefined, {timeout: 90_000});
    assert.match(await page.locator("#job-status").textContent(), /已完成 SCF 第 \d+ 轮/);
    assert.match(await page.locator("#calculation-elapsed").textContent(), /已用 (?!0 秒)/);
    assert.ok(await page.locator("#cancel").isVisible());
    await page.waitForFunction(() => {
      const status = document.querySelector("#job-status");
      return status.dataset.error === "true" || status.textContent.includes("已收敛");
    }, undefined, {timeout: 180_000});
    assert.match(await page.locator("#job-status").textContent(), /已收敛/);
    const benzeneEnergy = Number(await page.locator("#metrics strong").first().textContent());
    assert.ok(Math.abs(benzeneEnergy + 232.24855885021637) < 1e-4, `benzene energy: ${benzeneEnergy}`);
    assert.match(await page.locator("#job-log").textContent(), /Basis: 6-31G\(d\)[\s\S]*Canonical molecular orbitals/);
    assert.equal(await page.locator("#run").isEnabled(), true);
    assert.ok(await page.locator("#calculation-activity").isHidden());
  } finally {
    await page.close();
  }
}

async function checkBasisRetry() {
  const page = await browser.newPage({serviceWorkers: "block"});
  try {
    await page.goto(url.href);
    await page.waitForSelector('#engine[data-state="ready"]');
    let failBasisOnce = true;
    await page.route("**/basis-data/6-31g-dp.json", route => {
      if (failBasisOnce) { failBasisOnce = false; return route.fulfill({status: 503}); }
      return route.continue();
    });
    await page.locator("#basis").selectOption("6-31g-dp");
    await page.waitForSelector("#retry-basis:not([hidden])");
    await page.locator("#retry-basis").click();
    await page.waitForFunction(() => document.querySelector("#retry-basis").hidden && !document.querySelector("#run").disabled);
    await page.unroute("**/basis-data/6-31g-dp.json");
  } finally {
    await page.close();
  }
}

try {
  if (packaged) {
    await checkShardRecovery();
    await checkThreadedFallback();
  } else {
    await checkStartupRecovery();
  }
  await checkBasisRetry();
  await checkPolarizedBasisAndPackedSolve();
  const page = await browser.newPage({viewport: {width: 1280, height: 960}});
  const issues = [];
  page.on("pageerror", error => issues.push(error.message));
  page.on("worker", worker => console.log("Worker:", worker.url()));
  await page.route("**/*", route => {
    const request = route.request();
    if (request.method() !== "GET" || new URL(request.url()).origin !== url.origin) {
      issues.push(`${request.method()} ${request.url()}`); return route.abort();
    }
    return route.continue();
  });
  await page.goto(url.href);
  await page.waitForSelector('#engine[data-state="ready"]');
  const assertToolbarIconsAndSizes = async label => {
    const metrics = await page.evaluate(() => {
      const readButtons = sel => [...document.querySelectorAll(sel)].map(el => {
        const rect = el.getBoundingClientRect();
        return {
          id: el.id || el.dataset.editMode || el.dataset.viewAxis || el.textContent.trim(),
          w: rect.width,
          h: rect.height,
          iconOnly: el.classList.contains("icon-btn"),
        };
      });
      const icons = [...document.querySelectorAll(".view-actions svg.ico, .tool-group svg.ico, .editor-actions svg.ico")].map(svg => {
        const rect = svg.getBoundingClientRect();
        const style = getComputedStyle(svg);
        return {
          w: rect.width,
          h: rect.height,
          stroke: style.stroke,
          fill: style.fill,
          attrW: svg.getAttribute("width"),
          attrStroke: svg.getAttribute("stroke"),
        };
      });
      return {
        viewActions: readButtons(".view-actions button"),
        toolBtns: readButtons(".tool-btn"),
        editorActions: readButtons(".editor-actions button"),
        sampleCubeInTopToolbar: Boolean(document.querySelector(".view-actions #sample-cube")),
        icons,
      };
    });
    assert.equal(metrics.sampleCubeInTopToolbar, false, `${label}: #sample-cube must not be in top .view-actions toolbar`);
    assert.ok(metrics.icons.length >= 19, `${label}: expected >=19 toolbar icons, got ${metrics.icons.length}`);
    for (const icon of metrics.icons) {
      assert.ok(icon.w >= 13 && icon.w <= 16 && icon.h >= 13 && icon.h <= 16, `${label}: bad icon box ${JSON.stringify(icon)}`);
      assert.notEqual(icon.stroke, "none", `${label}: icon stroke must be visible`);
      assert.equal(icon.fill, "none", `${label}: icon fill must stay none`);
      assert.equal(icon.attrW, "15", `${label}: SVG must keep intrinsic width attribute for stale-CSS resilience`);
      assert.equal(icon.attrStroke, "currentColor", `${label}: SVG must keep intrinsic stroke attribute`);
    }
    for (const [groupName, buttons] of [["viewActions", metrics.viewActions], ["toolBtns", metrics.toolBtns], ["editorActions", metrics.editorActions]]) {
      const heights = buttons.map(b => b.h);
      const spread = Math.max(...heights) - Math.min(...heights);
      assert.ok(spread <= 0.5, `${label} ${groupName}: button heights must match (${JSON.stringify(buttons)})`);
      for (const btn of buttons) {
        if (btn.iconOnly) {
          assert.ok(Math.abs(btn.w - btn.h) <= 0.5, `${label} ${groupName}: icon-only button must be square (${JSON.stringify(btn)})`);
        }
      }
    }
  };
  await assertToolbarIconsAndSizes("desktop");
  const energy = () => page.locator("#metrics strong").first().textContent();
  const converged = async () => {
    await page.waitForFunction(() => {
      const status = document.querySelector("#job-status");
      return status.textContent.includes("已收敛") || status.dataset.error === "true";
    });
    assert.match(await page.locator("#job-status").textContent(), /已收敛/);
  };
  assert.equal(await page.locator("#with-forces").isChecked(), false);
  assert.equal(await page.locator("#basis").inputValue(), "def2-svp", "default basis should be def2-svp (not minimal STO-3G)");
  assert.equal(await page.locator("#minimal-basis-warning").isHidden(), true, "minimal basis warning must be hidden for def2-svp");
  assert.equal(await page.evaluate(() => document.querySelector("#workspace")?.classList.contains("workspace-simple-mode")), true, "default first-load workspace should start in Simple mode");
  await page.locator("#run").click();
  await converged();
  assert.ok(await page.locator("#force-results").isHidden());
  assert.match(await page.locator("#job-status").textContent(), /WASM [\d.]+ 秒 · 总计 [\d.]+ 秒/);
  assert.match(await page.locator("#result-meta").textContent(), /PBE-RKS/);
  assert.ok(await page.locator("#convergence-chart svg").count() === 1, "SCF convergence SVG should render for KS-DFT");
  await openResultTab(page, "details");
  assert.ok(await page.locator("#history-results").isVisible(), "run comparison table should appear after first run");
  await openResultTab(page, "overview");
  const energyEh = Number(await energy());
  await page.locator("#energy-unit").selectOption("ev");
  const energyEv = Number(await energy());
  assert.ok(Math.abs(energyEv - energyEh * 27.211386245988) < 1e-3, "eV unit toggle must convert displayed energy");
  await page.locator("#energy-unit").selectOption("eh");
  await page.locator("#toggle-labels").click();
  assert.equal(await page.locator("#toggle-labels").getAttribute("aria-pressed"), "true");
  await page.locator("#toggle-labels").click();
  assert.equal(await page.locator("#toggle-labels").getAttribute("aria-pressed"), "false");
  await page.locator('[data-view-axis="xy"]').click();
  await page.locator("#with-forces").check();
  assert.doesNotMatch(await page.locator("#job-status").textContent(), /已收敛/, "changing inputs must immediately invalidate stale 已收敛 status");
  assert.equal(await page.locator("#stale-result-banner").isVisible(), true, "stale result banner should appear when inputs change");
  await page.evaluate(() => {
    const status = document.querySelector("#job-status");
    const phases = [];
    const observer = new MutationObserver(() => phases.push(status.textContent));
    observer.observe(status, {childList: true});
    window.takeCalculationPhases = () => { observer.disconnect(); return phases; };
  });
  await page.locator("#run").click();
  await converged();
  const calculationPhases = await page.evaluate(() => window.takeCalculationPhases());
  assert.ok(calculationPhases.some(phase => phase.includes("准备基组")));
  assert.ok(calculationPhases.some(phase => phase.includes("SCF 第")));
  assert.ok(calculationPhases.some(phase => phase.includes("计算解析力")));
  const pbeDef2SvpEnergy = Number(await energy());
  assert.ok(pbeDef2SvpEnergy < -76.2 && pbeDef2SvpEnergy > -76.4, `expected PBE/def2-SVP H2O energy near -76.27 Eh, got ${pbeDef2SvpEnergy}`);
  assert.match(await page.locator("#forces").textContent(), /1 O/);
  assert.match(await page.locator("#view-tag").textContent(), /FORCE VECTORS/);
  await openResultTab(page, "details");
  await page.locator("#log-results summary").click();
  assert.match(await page.locator("#job-log").textContent(), /Method: PBE-RKS[\s\S]*Grid points: \d+[\s\S]*Physical KS iterations[\s\S]*Analytic forces/);
  const [logFile] = await Promise.all([page.waitForEvent("download"), page.locator("#download-log").click()]);
  assert.equal(logFile.suggestedFilename(), "generativeqc.log");
  const [download] = await Promise.all([page.waitForEvent("download"), page.locator("#download").click()]);
  assert.equal(download.suggestedFilename(), "generativeqc-result.json");
  assert.match(await page.locator("#job-log").textContent(), /Canonical molecular orbitals[\s\S]*HOMO[\s\S]*LUMO/);
  await openResultTab(page, "orbitals");
  const homo = page.getByRole("button", {name: /HOMO/});
  await homo.click();
  await page.waitForSelector('#download-cube:not([hidden])');
  assert.match(await page.locator("#view-tag").textContent(), /HOMO/);
  assert.equal(await homo.getAttribute("aria-pressed"), "true");
  assert.match(await page.locator("#iso-label").textContent(), /^±/);
  const [cubeFile] = await Promise.all([page.waitForEvent("download"), page.locator("#download-cube").click()]);
  assert.equal(cubeFile.suggestedFilename(), "generativeqc-mo-5.cube");
  const calculated = parseCube(await readFile(await cubeFile.path(), "utf8"));
  assert.deepEqual(calculated.numbers, [8, 1, 1]);
  assert.ok(calculated.minimum < 0 && calculated.maximum > 0);
  await page.getByRole("button", {name: /LUMO/}).click();
  await page.waitForFunction(() => document.querySelector("#view-tag").textContent.includes("LUMO"));
  assert.equal(await homo.getAttribute("aria-pressed"), "false");
  if (process.env.GQC_WEB_SCREENSHOT) await page.screenshot({path: process.env.GQC_WEB_SCREENSHOT});

  await clickPreset(page, "oh");
  assert.match(await page.locator('#method-detail').textContent(), /PBE-UKS/);
  assert.ok(await page.locator("#download-cube").isHidden());
  await page.locator("#with-forces").uncheck();
  await page.locator("#run").click();
  await converged();
  assert.equal(await page.locator("#orbital-tables table").count(), 2);
  await page.getByRole("button", {name: /^β MO .*LUMO/}).click();
  await page.waitForFunction(() => /β.*LUMO/.test(document.querySelector("#view-tag").textContent));
  await openResultTab(page, "overview");
  await clickPreset(page, "water");
  assert.match(await page.locator('#method-detail').textContent(), /PBE-RKS/);
  await page.locator("#method").selectOption("wb97m-v");
  assert.equal(await page.locator("#run").isEnabled(), true);
  assert.equal(await page.locator("#with-forces").isChecked(), false);
  // These CPU/force owners are reviewed separately from the web integration.
  if (fullNativeCatalog) {
    assert.equal(await page.locator('#method option[value="m06-2x"]').count(), 1);
    await page.locator("#method").selectOption("cam-b3lyp-d4(bj-eeq-atm)");
    assert.equal(await page.locator("#with-forces").isEnabled(), true);
    await page.locator("#with-forces").check();
    await page.locator("#run").click();
    await converged();
    assert.match(await page.locator("#job-log").textContent(), /CAM-B3LYP-D4.*-RKS[\s\S]*Analytic forces/i);
    await clickPreset(page, "oh");
    assert.match(await page.locator('#method-detail').textContent(), /CAM-B3LYP-D4.*-UKS/i);
    assert.equal(await page.locator("#with-forces").isEnabled(), true);
    await clickPreset(page, "water");
    await page.locator("#with-forces").uncheck();
    await page.locator("#method").selectOption("df-ccsd(t)");
    assert.equal(await page.locator("#auxiliary-basis").isVisible(), true);
    await fillXyz(page, "Li 0 0 0\nH 0 0 1.6");
    await page.locator("#with-forces").check();
    await page.locator("#run").click();
    await converged();
    assert.match(await page.locator("#job-log").textContent(), /Correlation fitting basis: def2-svp-rifit[\s\S]*\(T\) correction[\s\S]*Analytic forces/);
    await clickPreset(page, "water");
    await page.locator("#with-forces").uncheck();
  }
  await page.locator("#method").selectOption("r2scan-3c");
  assert.match(await page.locator("#basis").inputValue(), /def2-mtzvpp/i);
  await page.locator("#method").selectOption("pbe");
  await page.locator("#basis").selectOption("sto-3g");
  assert.equal(await page.locator("#minimal-basis-warning").isVisible(), true, "minimal basis warning must appear when STO-3G is selected");
  await page.locator("#run").click();
  await converged();
  const uncorrected = Number(await energy());
  assert.ok(Math.abs(uncorrected + 75.22556669754533) < 1e-4);
  await page.locator("#method").selectOption("pbe-d4(bj-eeq-atm)");
  await page.locator("#run").click();
  await converged();
  const dispersion = uncorrected - Number(await energy());
  assert.ok(dispersion > 1e-6 && dispersion < 1e-2);
  await page.locator("#method").selectOption("pbe");
  assert.ok(await page.locator('#basis option').allTextContents().then(names => names.some(name => /def2-tzvp/i.test(name))));

  await page.locator("#method").selectOption("mp2");
  assert.equal(await page.locator("#with-forces").isChecked(), false);
  await page.locator("#run").click();
  await converged();
  assert.ok(Math.abs(Number(await energy()) + 74.99856879010983) < 1e-7);
  assert.match(await page.locator("#job-log").textContent(), /Post-HF diagnostics[\s\S]*Opposite-spin/);

  // The UI must use the prepared spin-specific force route, not just display a catalog badge.
  await fillXyz(page, "Li 0 0 0\nH 0 0 1.6");
  await page.locator("#charge").fill("1");
  await page.locator("#charge").dispatchEvent("change");
  assert.equal(await page.locator("#multiplicity").inputValue(), "2");
  for (const method of ["lda", "pbe-d4", "ccsd(t)"]) {
    await page.locator("#method").selectOption(method);
    assert.equal(await page.locator("#with-forces").isEnabled(), true);
    assert.equal(await page.locator("#optimize").isEnabled(), true);
    await page.locator("#with-forces").check();
    await page.locator("#run").click();
    await converged();
    assert.match(await page.locator("#forces").textContent(), /1 Li/);
  }

  await page.locator("#charge").fill("0");
  await page.locator("#charge").dispatchEvent("change");
  await fillXyz(page, "H 0 0 0\nH 0 0 1.1");
  await page.locator("#method").selectOption("hf");
  await page.locator("#optimize").click();
  await converged();
  assert.match(await page.locator("#xyz").inputValue(), /Optimized/);
  assert.equal(await page.locator("#view-tag").textContent(), "BALL & STICK");
  // Optimization trajectory player: visible automatically for multi-step optimizations.
  assert.equal(await page.locator("#trajectory-bar").isVisible(), true, "optimization must reveal trajectory player");
  const trajMax = Number(await page.locator("#traj-slider").getAttribute("max"));
  assert.ok(trajMax >= 1, `expected >=2 optimization trajectory frames, got max=${trajMax}`);
  assert.match(await page.locator("#traj-readout").textContent(), /ΔE/);
  await page.locator("#traj-prev").click();
  assert.equal(Number(await page.locator("#traj-slider").inputValue()), trajMax - 1);
  await page.locator("#traj-play").click();
  assert.equal(await page.locator("#traj-play").getAttribute("aria-pressed"), "true");
  await page.locator("#traj-play").click();
  assert.equal(await page.locator("#traj-play").getAttribute("aria-pressed"), "false");
  const [trajFile] = await Promise.all([page.waitForEvent("download"), page.locator("#traj-export").click()]);
  assert.equal(trajFile.suggestedFilename(), "generativeqc-trajectory.xyz");
  await openResultTab(page, "details");
  assert.ok(await page.locator("#force-results").isVisible());
  await openResultTab(page, "overview");
  assert.ok(await page.locator("#download-json").isVisible());
  const [optJsonFile] = await Promise.all([page.waitForEvent("download"), page.locator("#download-json").click()]);
  assert.equal(optJsonFile.suggestedFilename(), "generativeqc-result.json");
  assert.match(await page.locator("#job-log").textContent(), /Optimization evaluations[\s\S]*Optimized orientation[\s\S]*Analytic forces/);

  // Method filter, match counter, Enter-to-commit vs clear-to-restore, invalid-spin menu stability, and language toggle.
  await page.locator("#method-filter").fill("b3lyp");
  assert.ok(await page.locator('#method option[value="b3lyp"]').count() === 1);
  assert.match(await page.locator("#method-filter-count").textContent(), /匹配 \d+ \/ \d+/);
  // Clearing the filter without committing restores the previously selected method (HF).
  await page.locator("#method-filter").fill("");
  assert.equal(await page.locator("#method").inputValue(), "hf");
  assert.equal(await page.locator("#method-filter-count").isHidden(), true);
  // Zero matches disables the method dropdown and shows an error hint; Escape clears cleanly.
  await page.locator("#method-filter").fill("zz_no_such_method");
  assert.equal(await page.locator("#method").isDisabled(), true);
  assert.equal(await page.locator("#run").isDisabled(), true);
  await page.locator("#method-filter").press("Escape");
  assert.equal(await page.locator("#method").inputValue(), "hf");
  assert.equal(await page.locator("#method").isDisabled(), false);
  // Pressing Enter commits the first filtered match and clears the filter without snapping back.
  await page.locator("#method-filter").fill("b3lyp");
  await page.locator("#method-filter").press("Enter");
  assert.equal(await page.locator("#method-filter").inputValue(), "");
  assert.equal(await page.locator("#method").inputValue(), "b3lyp");
  // Restore HF before the HF/cc-pVDZ check below.
  await page.locator("#method").selectOption("hf");
  // GFN1-xTB must lock the basis selector to built-in just like GFN2-xTB.
  if (await page.locator('#method option[value="gfn1-xtb"]').count() === 1) {
    await page.locator("#method").selectOption("gfn1-xtb");
    assert.equal(await page.locator("#basis").isDisabled(), true);
    assert.equal(await page.locator("#basis-controls").isHidden(), true);
    await page.locator("#method").selectOption("hf");
  }
  await page.locator("#multiplicity").fill("0");
  assert.ok(await page.locator("#method option").count() > 0, "invalid multiplicity must not empty method list");
  assert.equal(await page.locator("#run").isDisabled(), true);
  await page.locator("#multiplicity").fill("1");
  assert.equal(await page.locator("#run").isEnabled(), true);
  await page.locator("#lang-toggle").click();
  assert.equal(await page.locator("#lang-toggle").textContent(), "中文");
  // Verify no untranslated Chinese UI strings remain visible in English mode.
  const leakedZh = await page.evaluate(() => {
    const clone = document.body.cloneNode(true);
    clone.querySelector("#lang-toggle")?.remove();
    clone.querySelectorAll("script,style").forEach(el => el.remove());
    const visible = [];
    const walker = document.createTreeWalker(clone, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
      const text = node.textContent.trim();
      if (/[\u4e00-\u9fff]/.test(text)) visible.push(text);
    }
    for (const el of clone.querySelectorAll("[placeholder],[title],[aria-label],optgroup[label]")) {
      for (const attr of ["placeholder", "title", "aria-label", "label"]) {
        const val = el.getAttribute(attr) || "";
        if (/[\u4e00-\u9fff]/.test(val)) visible.push(`${attr}=${val}`);
      }
    }
    return visible;
  });
  assert.deepEqual(leakedZh, [], `English UI leaked Chinese text: ${leakedZh.join(" | ")}`);
  await page.locator("#lang-toggle").click();
  assert.equal(await page.locator("#lang-toggle").textContent(), "EN");
  // Verify citation section is visible, contains arXiv:2611.24744 & BibTeX, and opens cleanly.
  assert.ok(await page.locator("#citation-footer").isVisible());
  assert.match(await page.locator("#citation-ref").textContent(), /2611\.24744/);
  await page.locator("#open-citation").click();
  assert.equal(await page.locator("#citation-bibtex-details").evaluate(el => el.open), true);
  assert.match(await page.locator("#citation-bibtex").textContent(), /@misc\{xu2026generativeqc,/);

  // Switch from Simple mode to Pro mode to test expert controls (RI/DF, custom basis, Scan, NEB/IRC).
  await page.locator('[data-ui-mode="pro"]').click();
  assert.equal(await page.evaluate(() => document.querySelector("#workspace")?.classList.contains("workspace-simple-mode")), false, "Pro mode must reveal expert controls");

  await fillXyz(page, "H 0 0 0\nH 0 0 .74");
  await page.locator("#with-forces").uncheck();
  await page.locator("#basis").selectOption("cc-pvdz");
  assert.equal(await page.locator("#use-scf-df").isChecked(), true);
  await page.locator("#use-scf-df").uncheck();
  await page.locator("#run").click();
  await converged();
  assert.ok(Math.abs(Number(await energy()) + 1.1287000935564433) < 1e-8);
  const uploadedBasis = await readFile(new URL("./basis-data/cc-pvdz.json", import.meta.url));
  await page.locator("#basis-file").setInputFiles({name: "custom.json", mimeType: "application/json", buffer: uploadedBasis});
  await page.waitForFunction(() => document.querySelector("#basis").value === "local-bse");
  await page.locator("#run").click();
  await converged();
  assert.match(await page.locator("#job-log").textContent(), /Basis: cc-pVDZ[\s\S]*AO representation: spherical/);

  await page.locator('[data-input-tab="smiles"]').click();
  await page.locator("#smiles").fill("[NH4+]");
  await page.locator("#import-smiles").click();
  await page.waitForFunction(() => document.querySelector("#xyz").value.includes("OpenChemLib"));
  assert.match(await page.locator("#xyz").inputValue(), /^5\n/);
  assert.equal(await page.locator("#charge").inputValue(), "1");
  // Spacious viewport expand toggle, 2D OpenChemLib CanvasEditor sketcher modal,
  // 3D fragment attachment, and MMFF94 Clean button.
  await page.locator("#expand-view").click();
  assert.equal(await page.locator("#workspace").getAttribute("data-expanded"), "true");
  await page.locator("#expand-view").click();
  assert.equal(await page.locator("#workspace").getAttribute("data-expanded"), "false");
  await page.locator("#open-sketcher").click();
  await page.waitForSelector("#sketcher-dialog[open]");
  await page.waitForFunction(() => {
    const host = document.querySelector('#sketcher-host [data-openchemlib-canvas-editor="true"]');
    return Boolean(host?.shadowRoot?.querySelectorAll("canvas").length >= 2);
  });
  await page.locator('[data-sketch-smiles="CC(=O)Oc1ccccc1C(=O)O"]').click();
  await page.waitForFunction(() => document.querySelector("#sketcher-smiles").textContent.includes("SMILES:"));
  await page.locator("#sketcher-apply").click();
  await page.waitForFunction(() => document.querySelector("#xyz").value.startsWith("21\n"));
  // Distort water and relax it cleanly with MMFF94 Clean button.
  await fillXyz(page, "3\nDistorted\nO 0 0 0\nH 1.35 0 0\nH -0.2 1.35 0\n");
  await page.locator("#clean-geometry").click();
  await page.waitForFunction(() => document.querySelector("#xyz").value.includes("MMFF94 Cleaned"));
  // Verify decimal geometry targets in #geom-editor and language-toggle state retention.
  await fillXyz(page, "2\nH2\nH -1.0 0 0\nH 1.0 0 0\n");
  await page.locator("#reset-view").click();
  await page.locator('[data-view-axis="xy"]').click();
  assert.equal(await page.locator("#sub-palette").isHidden(), true);
  await page.locator('[data-edit-mode="measure"]').click();
  const mBox = await page.locator("#molecule").boundingBox();
  // Match molecule.mjs auto-fit framing: extent = 1.0 + 0.22 = 1.22, unit = min(w,h) * 0.36 / 1.22.
  const hOffset = Math.min(mBox.width, mBox.height) * (0.36 / 1.22);
  await page.locator("#molecule").click({position: {x: mBox.width / 2 - hOffset, y: mBox.height / 2}});
  await page.locator("#molecule").click({position: {x: mBox.width / 2 + hOffset, y: mBox.height / 2}});
  assert.equal(await page.locator("#geom-editor").isVisible(), true);
  await page.locator("#lang-toggle").click();
  assert.equal(await page.locator("#geom-editor").isVisible(), true);
  await page.locator("#lang-toggle").click();
  assert.equal(await page.locator("#geom-editor").isVisible(), true);
  await page.locator("#geom-value").fill("1.23");
  await page.locator("#geom-editor button[type='submit']").click();
  assert.match(await page.locator("#measurement").textContent(), /1\.2300/);
  // Re-selecting the active Measure mode (click or shortcut) must preserve measurements.
  await page.locator('[data-edit-mode="measure"]').click();
  await page.keyboard.press("7");
  assert.equal(await page.locator("#geom-editor").isVisible(), true);
  assert.match(await page.locator("#measurement").textContent(), /1\.2300/);
  // Pin 3D distance annotation, switch representation styles (Stick / CPK) and publication backgrounds (White / Transparent 2x PNG).
  assert.equal(await page.locator("#pin-annotation").isVisible(), true);
  await page.locator("#pin-annotation").click();
  assert.equal(await page.locator("#clear-annotations").isVisible(), true);
  assert.match(await page.locator("#clear-annotations").textContent(), /\(1\)/);
  await page.locator("#view-style").selectOption("stick");
  assert.equal(await page.locator("#view-tag").textContent(), "STICK");
  await page.locator("#view-style").selectOption("cpk");
  assert.equal(await page.locator("#view-tag").textContent(), "SPACE-FILLING CPK");
  await page.locator("#view-style").selectOption("ball-stick");
  assert.equal(await page.locator("#view-tag").textContent(), "BALL & STICK");

  const inspectPngCorner = async () => page.evaluate(async () => {
    let capturedHref = "";
    const origClick = HTMLAnchorElement.prototype.click;
    HTMLAnchorElement.prototype.click = function () { capturedHref = this.href; };
    try {
      document.querySelector("#save-png").click();
    } finally {
      HTMLAnchorElement.prototype.click = origClick;
    }
    const img = new Image();
    img.src = capturedHref;
    await img.decode();
    const c = document.createElement("canvas");
    c.width = img.width;
    c.height = img.height;
    const ctx = c.getContext("2d");
    ctx.drawImage(img, 0, 0);
    const px = Array.from(ctx.getImageData(2, 2, 1, 1).data);
    const rect = document.querySelector("#molecule").getBoundingClientRect();
    return {width: img.width, height: img.height, cssWidth: rect.width, px};
  });
  await page.locator("#view-bg").selectOption("white");
  assert.equal(await page.locator("#viewport").getAttribute("data-bg"), "white");
  const whitePng = await inspectPngCorner();
  assert.ok(whitePng.width >= Math.floor(whitePng.cssWidth * 1.9), `PNG export should be 2x HiDPI: ${JSON.stringify(whitePng)}`);
  assert.deepEqual(whitePng.px, [255, 255, 255, 255], `white PNG background pixel must be opaque white: ${JSON.stringify(whitePng)}`);
  await page.locator("#view-bg").selectOption("transparent");
  assert.equal(await page.locator("#viewport").getAttribute("data-bg"), "transparent");
  const transPng = await inspectPngCorner();
  assert.equal(transPng.px[3], 0, `transparent PNG background pixel must have alpha=0: ${JSON.stringify(transPng)}`);
  await page.locator("#view-bg").selectOption("theme");
  await page.locator("#clear-annotations").click();
  assert.equal(await page.locator("#clear-annotations").isHidden(), true);

  // Multi-frame XYZ upload loads automatically into the Trajectory Player and applies selected frame.
  const multiXyz = [
    "2", "Step 0 | E = -1.1000 E_h", "H 0 0 0", "H 0 0 1.000000",
    "2", "Step 1 | E = -1.1120 E_h", "H 0 0 0", "H 0 0 0.850000",
    "2", "Step 2 | E = -1.1170 E_h", "H 0 0 0", "H 0 0 0.740000",
  ].join("\n");
  await page.locator("#file").setInputFiles({name: "scan.xyz", mimeType: "text/plain", buffer: Buffer.from(multiXyz)});
  assert.equal(await page.locator("#trajectory-bar").isVisible(), true);
  assert.equal(await page.locator("#traj-slider").getAttribute("max"), "2");
  assert.match(await page.locator("#traj-readout").textContent(), /1\/3/);
  await page.locator("#traj-next").click();
  await page.locator("#traj-next").click();
  assert.match(await page.locator("#traj-readout").textContent(), /3\/3/);
  await page.locator("#traj-use-frame").click();
  assert.match(await page.locator("#xyz").inputValue(), /0\.74000000/);
  // Verify W3C radio-group ArrowRight navigation and roving tabindex.
  await page.locator('[data-edit-mode="move"]').click();
  await page.locator('[data-edit-mode="move"]').focus();
  await page.keyboard.press("ArrowRight");
  assert.equal(await page.locator('[data-edit-mode="rotate"]').getAttribute("aria-checked"), "true");
  assert.equal(await page.locator('[data-edit-mode="rotate"]').getAttribute("tabindex"), "0");
  assert.equal(await page.locator('[data-edit-mode="move"]').getAttribute("tabindex"), "-1");
  // Attach a methyl fragment in empty space via 3D fragment quick palette.
  await clickPreset(page, "water");
  await page.locator('[data-edit-mode="fragment"]').click();
  assert.equal(await page.locator("#fragment-control").isVisible(), true);
  await page.locator('[data-fragment="methyl"]').click();
  await page.locator("#molecule").click({position: {x: 35, y: 60}});
  assert.match(await page.locator("#xyz").inputValue(), /^8\n/);
  await page.locator("#undo").click();
  assert.match(await page.locator("#xyz").inputValue(), /^3\n/);
  await clickPreset(page, "water");
  await page.locator('[data-edit-mode="add"]').click();
  assert.equal(await page.locator("#element-control").isVisible(), true);
  await page.locator('[data-element="1"]').click();
  await page.locator("#molecule").click({position: {x: 35, y: 60}});
  assert.match(await page.locator("#xyz").inputValue(), /^4\n/);
  assert.equal(await page.locator("#multiplicity").inputValue(), "2");
  await page.locator("#undo").click();
  assert.match(await page.locator("#xyz").inputValue(), /^3\n/);
  await fillXyz(page, "O 0 0 0");
  const box = await page.locator("#molecule").boundingBox();
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 + 85, box.y + box.height / 2);
  await page.mouse.up();
  const [, , atom1, atom2] = (await page.locator("#xyz").inputValue()).split("\n");
  assert.match(atom1, /^O /); assert.match(atom2, /^H /);
  assert.ok(Math.abs(Math.hypot(...atom2.trim().split(/\s+/).slice(1).map(Number)) - .97) < 1e-7);
  await fillXyz(page, "O 0 0 0");
  await page.locator('[data-edit-mode="move"]').click();
  assert.equal(await page.locator("#sub-palette").isHidden(), true);
  const frame = await page.locator("#molecule").boundingBox();
  await page.mouse.move(frame.x + frame.width / 2, frame.y + frame.height / 2);
  await page.mouse.down();
  await page.mouse.move(frame.x + frame.width / 2 + 80, frame.y + frame.height / 2, {steps: 5});
  assert.equal(await page.locator("#xyz").inputValue(), "O 0 0 0");
  await page.mouse.up();
  const moved = (await page.locator("#xyz").inputValue()).trim().split("\n").at(-1).trim().split(/\s+/).slice(1).map(Number);
  assert.ok(Math.hypot(...moved) > .2);
  await page.locator("#undo").click();
  assert.equal(await page.locator("#xyz").inputValue(), "O 0 0 0");
  const cube = "field\ncomment\n1 0 0 0\n2 1 0 0\n2 0 1 0\n2 0 0 1\n1 0 0 0 0\n0 0 0 0 1 1 1 1";
  await page.locator("#file").setInputFiles({name: "test.cube", mimeType: "text/plain", buffer: Buffer.from(cube)});
  await page.waitForSelector("#surface-controls:not([hidden])");
  assert.doesNotMatch(await page.locator("#iso-label").textContent(), /^±/);
  await openResultTab(page, "orbitals");
  const xyzBeforeSample = await page.locator("#xyz").inputValue();
  // Dismissing the confirmation must preserve the currently loaded molecule intact.
  page.once("dialog", dialog => dialog.dismiss());
  await page.locator("#sample-cube").click();
  assert.equal(await page.locator("#xyz").inputValue(), xyzBeforeSample, "dismissing #sample-cube confirm must keep molecule intact");
  // Accepting the confirmation loads the H 2p_z analytic orbital demo.
  page.once("dialog", dialog => dialog.accept());
  await page.locator("#sample-cube").click();
  assert.match(await page.locator("#iso-label").textContent(), /^±/);
  assert.match(await page.locator("#view-tag").textContent(), /2p_z/);
  await openResultTab(page, "overview");
  const phases = await page.locator("#molecule").evaluate(canvas => {
    const {data} = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height);
    let positive = false, negative = false;
    for (let index = 0; index < data.length && !(positive && negative); index += 4) {
      if (data[index + 3] < 32) continue;
      const [red, green, blue] = data.subarray(index, index + 3);
      positive ||= blue - red > 75 && green - red > 50;
      negative ||= red - green > 75 && red - blue > 75;
    }
    return {positive, negative};
  });
  assert.deepEqual(phases, {positive: true, negative: true});
  const originalIsovalue = await page.locator("#iso-label").textContent();
  await page.locator("#isovalue").fill("40");
  await page.waitForFunction(previous => document.querySelector("#iso-label").textContent !== previous, originalIsovalue);
  // Verify renderer toggle (WebGL2 <-> 2D) if WebGL2 is enabled in this browser.
  if (await page.locator("#render-mode").isEnabled()) {
    assert.equal(await page.locator("#render-mode").textContent(), "WebGL2");
    await page.locator("#render-mode").click();
    assert.equal(await page.locator("#render-mode").textContent(), "2D");
    await page.locator("#render-mode").click();
    assert.equal(await page.locator("#render-mode").textContent(), "WebGL2");
  }
  // When served with COOP/COEP headers and a packaged threaded variant, verify pthreads activation.
  const isolated = await page.evaluate(() => self.crossOriginIsolated);
  if (isolated && packaged) {
    assert.match(await page.locator("#engine-tag").textContent(), /WASM-MT.*\d+T/);
  }
  // Optional SCF density fitting, manual XYZ undo/redo, and basis load retry.
  await clickPreset(page, "water");
  await page.locator("#method").selectOption("pbe");
  await page.locator("#basis").selectOption("sto-3g");
  await page.locator("#use-scf-df").check();
  await page.locator("#run").click();
  await converged();
  assert.match(await page.locator("#job-log").textContent(), /SCF density fitting auxiliary basis: def2-universal-jfit/);
  assert.match(await page.locator("#result-meta").textContent(), /RI\/DF \(def2-universal-jfit\)/);
  // Verify P0 electronic properties tab, dipole/charge overlays, and ESP surface controls.
  await openResultTab(page, "properties");
  assert.equal(await page.locator("#property-results").isVisible(), true);
  assert.match(await page.locator("#property-dipole").textContent(), /D/);
  assert.match(await page.locator("#property-tables").textContent(), /Mulliken/);
  assert.equal(await page.locator("#property-overlay-bar").isVisible(), true);
  await page.locator("#toggle-dipole-arrow").click();
  assert.equal(await page.locator("#toggle-dipole-arrow").getAttribute("aria-pressed"), "true");
  await page.locator("#toggle-charge-color").click();
  assert.equal(await page.locator("#toggle-charge-color").getAttribute("aria-pressed"), "true");
  await page.locator("#show-esp-surface").click();
  await page.waitForFunction(() => document.querySelector("#show-esp-surface").getAttribute("aria-pressed") === "true" && !document.querySelector("#esp-legend").hidden);
  await page.locator("#clear-cube").click();
  await page.locator("#toggle-dipole-arrow").click();
  await page.locator("#toggle-charge-color").click();
  await openResultTab(page, "overview");
  await page.locator("#use-scf-df").uncheck();
  const waterXyz = await page.locator("#xyz").inputValue();
  await fillXyz(page, "H 0 0 0\nH 0 0 0.74");
  assert.equal(await page.locator("#undo").isEnabled(), true);
  await page.locator("#undo").click();
  assert.equal(await page.locator("#xyz").inputValue(), waterXyz);
  assert.equal(await page.locator("#redo").isEnabled(), true);
  await page.locator("#redo").click();
  assert.equal(await page.locator("#xyz").inputValue(), "H 0 0 0\nH 0 0 0.74");
  // Transparent accuracy presets collapse method details progressively, expand on click, and revert to Custom on manual edit.
  await clickPreset(page, "water");
  await page.locator('[data-accuracy-preset="mlip"]').click();
  assert.equal(await page.locator('[data-accuracy-preset="mlip"]').getAttribute("aria-checked"), "true");
  assert.equal(await page.locator("#method-advanced-drawer").isHidden(), true, "AI Fast preset should collapse basis/DF drawer");
  assert.equal(await page.locator("#mlip-controls").isVisible(), true, "AI Fast preset must reveal MLIP mirror/download strip");
  assert.equal(await page.locator("#method").inputValue(), "dpa4-neo-omol25");
  assert.equal(await page.locator("#use-xtb-preopt").isChecked(), false);
  assert.match(await page.locator("#accuracy-preset-summary").textContent(), /DPA4-Neo/);
  assert.match(await page.locator("#accuracy-preset-note").textContent(), /CC-BY-NC-4\.0/);
  await page.locator("#lang-toggle").click();
  assert.doesNotMatch(await page.locator("#accuracy-preset-summary").textContent(), /[\u4e00-\u9fff]/);
  assert.doesNotMatch(await page.locator("#accuracy-preset-note").textContent(), /[\u4e00-\u9fff]/);
  await page.locator("#lang-toggle").click();
  await page.locator('[data-accuracy-preset="low"]').click();
  assert.equal(await page.locator('[data-accuracy-preset="low"]').getAttribute("aria-checked"), "true");
  assert.equal(await page.locator("#mlip-controls").isHidden(), true, "leaving AI Fast preset must hide MLIP controls");
  assert.equal(await page.locator("#method-advanced-drawer").isHidden(), true, "named preset should collapse verbose method controls");
  assert.equal(await page.locator("#preset-config-toggle").isVisible(), true);
  assert.equal(await page.locator("#method").inputValue(), "gfn2-xtb");
  assert.equal(await page.locator("#use-xtb-preopt").isChecked(), false);
  await page.locator('[data-accuracy-preset="medium"]').click();
  assert.equal(await page.locator("#method").inputValue(), "r2scan-3c");
  assert.equal(await page.locator("#mlip-controls").isHidden(), true);
  assert.equal(await page.locator("#use-xtb-preopt").isChecked(), true);
  assert.equal(await page.locator("#use-scf-df").isChecked(), true);
  assert.equal(await page.locator("#accuracy-preset-summary").isVisible(), true);
  await page.locator("#preset-config-toggle").click();
  assert.equal(await page.locator("#method-advanced-drawer").isVisible(), true);
  await page.locator("#dft-options summary").click();
  await page.locator("#grid").fill("4");
  await page.locator("#grid").dispatchEvent("change");
  assert.equal(await page.locator('[data-accuracy-preset="custom"]').getAttribute("aria-checked"), "true");
  await page.locator("#dft-options summary").click();
  // Verify Light <-> Dark theme toggle persists cleanly.
  const initialTheme = await page.evaluate(() => document.documentElement.dataset.theme);
  await page.locator("#theme-toggle").click();
  const toggledTheme = await page.evaluate(() => document.documentElement.dataset.theme);
  assert.notEqual(toggledTheme, initialTheme, "#theme-toggle must flip light/dark theme");
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), true, "desktop must not overflow horizontally");
  await page.locator("#theme-toggle").click();
  assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), initialTheme);
  // Verify PWA manifest (HTTP 200) and Service Worker registration on 127.0.0.1.
  const manifestResp = await page.evaluate(async () => {
    const res = await fetch("./manifest.webmanifest");
    const json = await res.json();
    return {status: res.status, name: json.name, display: json.display};
  });
  assert.equal(manifestResp.status, 200);
  assert.equal(manifestResp.name, "GenerativeQC Workbench");
  assert.equal(manifestResp.display, "standalone");
  const swRegistered = await page.evaluate(async () => {
    if (!("serviceWorker" in navigator)) return false;
    const reg = await navigator.serviceWorker.ready.catch(() => null) ||
      await navigator.serviceWorker.getRegistration();
    return Boolean(reg);
  });
  assert.equal(swRegistered, true, "Service Worker sw.js should register cleanly on 127.0.0.1");

  // Verify Top-Bar Engine Switcher Modal (#engine -> #engine-dialog).
  await page.locator("#engine").click();
  await page.waitForFunction(() => document.querySelector("#engine-dialog")?.open === true);
  assert.equal(await page.locator("#engine-card-wasm").isVisible(), true);
  assert.equal(await page.locator("#engine-card-remote").isVisible(), true);
  assert.match(await page.locator("#server-launch-cmd").textContent(), /generativeqc-serve --open/);
  assert.equal(await page.locator("#copy-server-cmd").isVisible(), true);
  assert.equal(await page.locator("#detect-local-engine").isVisible(), true);
  assert.equal(await page.locator("#check-updates").isVisible(), true);
  await page.waitForFunction(() => document.querySelector("#offline-cache-status").textContent.trim().length > 0);
  await page.locator("#engine-dialog-close").click();
  await page.waitForFunction(() => document.querySelector("#engine-dialog")?.open === false);

  // Verify persistent IndexedDB history survives a full page reload and restores molecule + energy.
  await page.waitForFunction(() => Number(document.querySelector("#history-count-badge").textContent) >= 1);
  await page.reload();
  await page.waitForSelector('#engine[data-state="ready"]');
  await page.waitForFunction(() => Number(document.querySelector("#history-count-badge").textContent) >= 1);
  await page.locator("#toggle-history").click();
  await page.waitForSelector("#history-sidebar:not([hidden])");
  assert.ok(await page.locator(".history-card").count() >= 1, "reloaded page must show saved IndexedDB history cards");
  await page.locator(".history-card-main").first().click();
  const restoredEnergy = Number(await page.locator("#metrics strong").first().textContent());
  assert.ok(Number.isFinite(restoredEnergy) && restoredEnergy < -1, `restored history energy should be valid: ${restoredEnergy}`);
  assert.match(await page.locator("#job-status").textContent(), /已从历史记录恢复|Restored from history/);
  await page.locator("#history-close").click();
  await page.waitForSelector("#history-sidebar", {state: "hidden"});

  // Lazy MLIP controls: hidden for DFT, visible for DPA4-OMol25, zero external fetches on selection, bilingual parity.
  assert.equal(await page.locator("#mlip-controls").isHidden(), true);
  await page.locator("#method").selectOption("dpa4-nano-omol25");
  assert.equal(await page.locator("#mlip-controls").isVisible(), true);
  assert.equal(await page.locator("#basis").isDisabled(), true);
  assert.match(await page.locator("#mlip-status").textContent(), /OMol25/);
  await page.locator("#lang-toggle").click();
  assert.doesNotMatch(await page.locator("#mlip-status").textContent(), /[\u4e00-\u9fff]/);
  await page.locator("#lang-toggle").click();
  if (process.env.GQC_MLIP_BUNDLE_DIR) {
    const bundleDir = process.env.GQC_MLIP_BUNDLE_DIR;
    const bundleFiles = (await readdir(bundleDir))
      .filter(name => /\.(json|wasm|mjs|bin)$/.test(name))
      .map(name => path.join(bundleDir, name));
    await page.locator("#mlip-files").setInputFiles(bundleFiles);
    await page.waitForFunction(() => document.querySelector("#mlip-status").textContent.includes("已就绪"));
    await page.locator("#with-forces").check();
    await page.locator("#run").click();
    await converged();
    assert.match(await page.locator("#result-meta").textContent(), /DPA4-Nano/);
    assert.match(await page.locator("#forces").textContent(), /1 O/);
    assert.match(await page.locator("#job-log").textContent(), /MLIP WASM bundle:/);
    assert.match(await page.locator("#job-log").textContent(), /OMol25/);
  }
  await page.locator("#method").selectOption("pbe");
  assert.equal(await page.locator("#mlip-controls").isHidden(), true);

  // Verify point-group symmetry badge, symmetrization, quick Add/Remove H, and 1D PES Scan + Conformer Search dialog.
  await clickPreset(page, "benzene");
  assert.equal(await page.locator("#point-group-badge").textContent(), "D6h");
  await page.locator("#remove-hydrogens").click();
  assert.match(await page.locator("#xyz").inputValue(), /^6\n/);
  await page.locator("#add-hydrogens").click();
  assert.match(await page.locator("#xyz").inputValue(), /^12\n/);
  assert.equal(await page.locator("#point-group-badge").textContent(), "D6h");
  await page.locator("#undo").click();
  assert.match(await page.locator("#xyz").inputValue(), /^6\n/);
  // Distort water slightly and symmetrize back to C2v.
  await fillXyz(page, "3\nNoisy water\nO 0 0.12 0.02\nH -0.76 -0.45 -0.02\nH 0.74 -0.48 0.01\n");
  await page.locator("#symmetrize-geometry").click();
  assert.equal(await page.locator("#point-group-badge").textContent(), "C2v");
  assert.match(await page.locator("#xyz").inputValue(), /Symmetrized \(C2v\)/);
  // Open Scan & Conformer dialog on ethanol and run a live fast GFN2-xTB 1D PES scan + conformer search.
  await clickPreset(page, "ethanol");
  await page.locator("#method").selectOption("gfn2-xtb");
  await page.locator("#open-scan-dialog").click();
  await page.waitForFunction(() => document.querySelector("#scan-conformer-dialog")?.open === true);
  await page.locator("#scan-steps").fill("4");
  await page.locator("#scan-run").click();
  await page.waitForSelector("#scan-chart-box svg [data-scan-index='3']", {timeout: 30_000});
  assert.equal(await page.locator("#scan-send-peak-ts").isEnabled(), true);
  assert.equal(await page.locator("#scan-export-xyz").isEnabled(), true);
  assert.equal(await page.locator("#scan-export-csv").isEnabled(), true);
  await page.locator("#scan-chart-box [data-scan-index='0']").click();
  await page.locator('[data-scan-tab="conformers"]').click();
  await page.locator("#conf-count").fill("3");
  await page.locator("#conf-run").click();
  await page.waitForSelector("#conf-table-box .conf-table tbody tr", {timeout: 30_000});
  await page.waitForFunction(() => !document.querySelector("#conf-run").disabled, undefined, {timeout: 30_000});
  assert.equal(await page.locator("#conf-export-xyz").isEnabled(), true);
  await page.locator("#conf-table-box .conf-table tbody tr").first().click();
  await page.locator("#scan-dialog-close").click();
  await page.waitForFunction(() => document.querySelector("#scan-conformer-dialog")?.open === false);
  // Verify Reaction Path dialog: HCN <-> HNC CI-NEB -> One-click Refine Peak as TS -> Verified Saddle Banner -> IRC!
  await page.locator("#open-reaction-dialog").click();
  await page.waitForFunction(() => document.querySelector("#reaction-path-dialog")?.open === true);
  await page.locator('[data-rxn-preset="hcn-hnc"]').click();
  await page.locator("#neb-images").fill("5");
  await page.locator("#neb-max-iter").fill("10");
  // Regression check: background language toggle while an MLIP was selected must
  // not pin #neb-method after switching the main #method to gfn2-xtb.
  assert.equal(await page.locator("#neb-method").inputValue(), "gfn2-xtb");
  await page.locator("#neb-run").click();
  await page.waitForSelector("#neb-chart-box svg [data-rxn-index='4']", {timeout: 30_000});
  await page.waitForFunction(() => !document.querySelector("#neb-run").disabled, undefined, {timeout: 30_000});
  assert.equal(await page.locator("#neb-refine-ts").isEnabled(), true);
  await page.locator("#neb-refine-ts").click();
  await page.waitForFunction(() => document.querySelector("#reaction-path-dialog")?.open === false);
  await converged();
  await page.waitForSelector("#ts-result-banner:not([hidden])");
  assert.equal(await page.locator("#ts-result-banner").getAttribute("data-verified"), "true");
  assert.match(await page.locator("#ts-imag-freq").textContent(), /i cm⁻¹/);
  await page.locator("#ts-run-irc").click();
  await page.waitForFunction(() => document.querySelector("#reaction-path-dialog")?.open === true);
  await page.locator("#irc-steps").fill("8");
  await page.locator("#irc-run").click();
  await page.waitForSelector("#irc-chart-box svg [data-rxn-index='0']", {timeout: 30_000});
  await page.waitForFunction(() => !document.querySelector("#irc-run").disabled, undefined, {timeout: 30_000});
  assert.equal(await page.locator("#irc-export-xyz").isEnabled(), true);
  await page.locator("#rxn-dialog-close").click();
  await page.waitForFunction(() => document.querySelector("#reaction-path-dialog")?.open === false);

  // Offline 2D Sketcher + 3D Builder Studio modal: Benzene stamp -> 3D (12 atoms), bond slider, 2-molecule complex.
  await page.locator("#open-builder-studio").click();
  await page.waitForFunction(() => document.querySelector("#builder-studio-dialog")?.open === true);
  await page.locator('[data-s2d-ring="benzene"]').click();
  assert.match(await page.locator("#sketch2d-info").textContent(), /C6H6/);
  await page.locator("#sketch2d-send-3d").click();
  await page.waitForFunction(() => document.querySelector("#builder-studio-dialog")?.open === false);
  const benzeneXyz = await page.locator("#xyz").inputValue();
  assert.match(benzeneXyz, /^12\n/, "2D Benzene must send 12 atoms (6 C + 6 H) to 3D canvas");
  assert.equal((benzeneXyz.match(/^C\s+/gm) ?? []).length, 6);
  assert.equal((benzeneXyz.match(/^H\s+/gm) ?? []).length, 6);
  // Re-open Studio: test 3D bond slider and 2-molecule complex assembler (water + F-).
  await clickPreset(page, "water");
  await page.locator("#open-builder-studio").click();
  await page.waitForFunction(() => document.querySelector("#builder-studio-dialog")?.open === true);
  await page.locator('[data-builder-tab="geom3d"]').click();
  await page.locator("#studio-geom-atoms").fill("1 2");
  await page.locator("#studio-geom-value").fill("1.35");
  await page.locator("#studio-geom-value").dispatchEvent("change");
  assert.match(await page.locator("#studio-geom-readout").textContent(), /1\.350/);
  await page.locator('[data-builder-tab="complex"]').click();
  await page.locator("#complex-guest-preset").selectOption("fluoride");
  assert.equal(await page.locator("#complex-guest-charge").inputValue(), "-1");
  await page.locator("#complex-merge").click();
  await page.waitForFunction(() => document.querySelector("#builder-studio-dialog")?.open === false);
  assert.match(await page.locator("#xyz").inputValue(), /^4\n/, "Water + F- complex must have 4 atoms");
  assert.equal(await page.locator("#charge").inputValue(), "-1", "Water + F- net charge must be -1");
  await clickPreset(page, "water");
  await page.locator("#method").selectOption("pbe");
  await page.setViewportSize({width: 390, height: 844});
  await assertToolbarIconsAndSizes("mobile");
  const mobileLayout = await page.evaluate(() => {
    const uniqueRows = sel => new Set([...document.querySelectorAll(sel)].map(el => Math.round(el.getBoundingClientRect().y))).size;
    const viewportRect = document.querySelector("#viewport").getBoundingClientRect();
    const inspectionRect = document.querySelector(".inspection").getBoundingClientRect();
    const setupRect = document.querySelector(".setup").getBoundingClientRect();
    const numericSectionBadges = [...document.querySelectorAll(".section > span")]
      .map(el => el.textContent.trim())
      .filter(txt => /^\d+$/.test(txt));
    const minInputFont = Math.min(
      ...[...document.querySelectorAll('input:not([type="checkbox"]):not([type="range"]), select, textarea')]
        .filter(el => el.getBoundingClientRect().height > 0)
        .map(el => parseFloat(getComputedStyle(el).fontSize))
    );
    return {
      overflow: document.documentElement.scrollWidth > innerWidth,
      viewRows: uniqueRows(".view-actions button"),
      toolRows: uniqueRows(".tool-btn"),
      editorRows: uniqueRows(".editor-actions button"),
      viewportTop: viewportRect.top,
      inspectionAboveSetup: inspectionRect.top < setupRect.top,
      numericSectionBadges,
      minInputFont,
    };
  });
  assert.equal(mobileLayout.overflow, false, `mobile overflow: ${JSON.stringify(mobileLayout)}`);
  assert.equal(mobileLayout.viewRows, 1, `mobile view-actions should stay single-row: ${JSON.stringify(mobileLayout)}`);
  assert.equal(mobileLayout.toolRows, 1, `mobile tool-group should stay single-row: ${JSON.stringify(mobileLayout)}`);
  assert.equal(mobileLayout.editorRows, 1, `mobile editor-actions should stay single-row: ${JSON.stringify(mobileLayout)}`);
  assert.equal(mobileLayout.inspectionAboveSetup, true, `mobile 3D viewport must be above setup panel: ${JSON.stringify(mobileLayout)}`);
  assert.deepEqual(mobileLayout.numericSectionBadges, [], `mobile/desktop must have zero hardcoded 01/02/03 badges: ${JSON.stringify(mobileLayout)}`);
  assert.ok(mobileLayout.viewportTop < 460, `mobile 3D viewport should stay above the fold: ${JSON.stringify(mobileLayout)}`);
  assert.ok(mobileLayout.minInputFont >= 16, `mobile inputs must be >=16px to prevent iOS auto-zoom: ${JSON.stringify(mobileLayout)}`);
  // Open & Escape-close history drawer on mobile cleanly with zero overflow.
  await page.locator("#toggle-history").click();
  await page.waitForSelector("#history-sidebar:not([hidden])");
  await page.keyboard.press("Escape");
  await page.waitForSelector("#history-sidebar", {state: "hidden"});
  // Verify BYOK AI Copilot drawer, settings modal, and window.gqcAgent tool bridge.
  const agentBridgeCheck = await page.evaluate(async () => {
    const tools = window.gqcAgent?.listTools?.() ?? [];
    const dist = await window.gqcAgent?.callTool?.("measure_geometry", {atom_indices: [1, 2]});
    const methods = await window.gqcAgent?.callTool?.("list_available_methods", {});
    const skills = await window.gqcAgent?.callTool?.("list_qc_skills", {});
    return {toolCount: tools.length, dist, methods, skillCount: skills?.count ?? 0};
  });
  assert.equal(agentBridgeCheck.toolCount, 19, `expected 19 workbench agent tools: ${JSON.stringify(agentBridgeCheck)}`);
  assert.equal(agentBridgeCheck.skillCount, 6, `expected 6 built-in QC skills: ${JSON.stringify(agentBridgeCheck)}`);
  assert.equal(agentBridgeCheck.dist?.kind, "distance");
  assert.ok(agentBridgeCheck.dist?.value > 0.5 && agentBridgeCheck.dist?.value < 3.0);
  assert.ok(agentBridgeCheck.methods?.totalRunnable > 25, `expected full method catalog (>25 runnable): ${JSON.stringify(agentBridgeCheck.methods?.categoryCounts)}`);
  assert.equal(agentBridgeCheck.methods?.truncated, false);
  assert.ok(
    agentBridgeCheck.methods?.availableBasisSets?.some(b => b.id === "6-31g-d" && b.externalBse),
    "list_available_methods must expose bundled external BSE basis sets",
  );
  await page.locator("#toggle-agent").click();
  await page.waitForSelector("#agent-drawer:not([hidden])");
  await page.waitForSelector("#agent-byok-banner:not([hidden])");
  await page.locator("#agent-byok-setup").click();
  await page.waitForFunction(() => document.querySelector("#agent-settings-dialog")?.open === true);
  assert.equal(await page.locator("#agent-provider").inputValue(), "deepseek");
  await page.locator("#agent-settings-close").click();
  await page.waitForFunction(() => document.querySelector("#agent-settings-dialog")?.open === false);
  await page.keyboard.press("Escape");
  await page.waitForSelector("#agent-drawer", {state: "hidden"});
  assert.deepEqual(issues, []);
  console.log("Chromium browser test passed (CPU only)");
} finally {
  await browser.close();
}
