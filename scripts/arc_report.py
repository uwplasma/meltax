"""Print a Markdown table of the scalars of every results/arc/*.json (run from the repository root)."""
import json
from pathlib import Path

COLS = (("cells", "cells", lambda v: "x".join(map(str, v))), ("fine_spacing_um", "fine (um)", str), ("t_max", "T_max (K)", "{:.0f}".format),
        ("u_max", "u_max (m/s)", "{:.0f}".format), ("volts", "V", "{:.2f}".format), ("p_max", "p_max (Pa)", "{:.0f}".format),
        ("p_anode_max", "p_anode (Pa)", "{:.0f}".format), ("jz_anode_max", "j_anode (A/mm2)", lambda v: f"{v * 1e-6:.2f}"),
        ("q_anode_max", "q_anode (W/mm2)", lambda v: f"{v * 1e-6:.1f}"), ("anode_power_electron", "P_el (W)", "{:.0f}".format),
        ("anode_power_conduction", "P_cond (W)", "{:.0f}".format), ("anode_power_radiation", "P_rad,a (W)", "{:.0f}".format),
        ("power_radiation", "P_rad (W)", "{:.0f}".format), ("power_residual", "residual (W)", "{:.0f}".format),
        ("last_change_K", "dT/step (K)", "{:.2f}".format), ("flow_steps", "steps", str), ("wall_seconds", "wall (s)", "{:.0f}".format))
print("| run | " + " | ".join(c[1] for c in COLS) + " |\n|" + "---|" * (len(COLS) + 1))
for f in sorted(Path("results/arc").glob("*.json")):
    s = json.loads(f.read_text())["scalars"]
    print(f"| {f.stem} | " + " | ".join(fmt(s[k]) for k, _, fmt in COLS) + " |")
