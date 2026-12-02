import {smilesToGeometry} from "./smiles.mjs";

let runtime;

/** Load verified, same-origin OpenChemLib assets only when the user imports SMILES. */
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
  try { self.postMessage({result: smilesToGeometry(await (runtime ??= loadRuntime()), data)}); }
  catch (error) { self.postMessage({error: error.message}); }
};
