import {cleanGeometryMmff94, molfileToGeometry, smilesToGeometry} from "./smiles.mjs";

let runtime;

/** Load verified, same-origin OpenChemLib assets only when the user invokes 2D/3D chemistry tools. */
async function loadRuntime() {
  const base = new URL("./openchemlib-9.21.0/", import.meta.url);
  const [chem, response] = await Promise.all([
    import(new URL("openchemlib.js", base)), fetch(new URL("resources.json", base)),
  ]);
  if (!response.ok) throw new Error("无法加载 SMILES 构象资源。");
  chem.Resources.register(await response.json());
  return chem;
}

self.onmessage = async ({data}) => {
  try {
    if (!runtime) {
      runtime = loadRuntime().catch(error => {
        runtime = undefined;
        throw error;
      });
    }
    const chem = await runtime;
    let result;
    if (typeof data === "string") {
      result = smilesToGeometry(chem, data);
    } else if (data?.action === "molfile") {
      result = molfileToGeometry(chem, data.text, {forceConformer: Boolean(data.forceConformer)});
    } else if (data?.action === "clean") {
      result = cleanGeometryMmff94(chem, data);
    } else {
      result = smilesToGeometry(chem, String(data?.text ?? ""));
    }
    self.postMessage({action: typeof data === "string" ? "smiles" : data?.action ?? "smiles", result});
  } catch (error) {
    self.postMessage({action: typeof data === "string" ? "smiles" : data?.action ?? "smiles", error: error.message});
  }
};
