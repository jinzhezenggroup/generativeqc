/** Describe the integer occupations supplied by the canonical HF/KS solver. */
export function orbitalRows(spectrum, spin) {
  const {occupied, energies} = spectrum.channels[spin];
  const electronsPerOrbital = spectrum.channels.length === 1 ? 2 : 1;
  return energies.map((energy, index) => ({index, energy,
    electrons: index < occupied ? electronsPerOrbital : 0,
    frontier: index === occupied - 1 ? "HOMO" : index === occupied ? "LUMO" : ""}));
}
