"""Apply the declared D10 switches to the existing cold-pair protocol."""

import importlib
from pathlib import Path
import sys


sys.path.insert(0, str(Path(__file__).resolve().parent))
vxc = importlib.import_module("compact-vxc-campaign")
d9, stack = vxc.d9, vxc.stack
d9.ITEMS.update({
    "resident_ao": {vxc.r1.SWITCH: "1"},
    "compact_vxc": {vxc.SWITCH: "1"},
})


def run(project, config, output, revision, evidence, declaration, stage):
    campaign = d9.Campaign(project, config, output, revision, evidence)
    locked = stack.read(declaration)
    if locked["accepted"] != ["scf8192", "force_match", "resident_ao", "compact_vxc"]:
        raise ValueError("unexpected D10 switches")
    with campaign.commands:
        if stage == "decision":
            campaign.pairs("decision", declaration)
            return

        # Attribution uses the very same cold orders, gate checks and spread
        # rule. Restrict it to the eight registered fitted controls per level.
        campaign.cases = [case for case in campaign.cases if case["role"] == "fitted"]
        compare_stage = "tile-increment"
        d9.BASE.update(vxc.r1.FLAGS)
        d9.BASE.pop("S2R2_COLLECT_AO_DIAGNOSTIC")
        d9.TILES.clear()
        d9.TILES["resident_ao"] = d9.ITEMS["resident_ao"]
        d9.TILES["compact_vxc"] = d9.ITEMS["compact_vxc"]
        campaign.pairs(compare_stage, declaration)


if __name__ == "__main__":
    root, config, output = map(Path, sys.argv[1:4])
    revision, archive, declaration, stage = sys.argv[4:]
    run(root, config, output, revision, Path(archive), Path(declaration), stage)
