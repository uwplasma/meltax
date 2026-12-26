"""The validation chart of the documentation: ``python docs/make_media.py`` writes docs/_static/validation.webp
(``cwebp`` must be on the path). The figures and movies of a run are drawn by meltax itself (meltax.plots).
"""
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STATIC = Path(__file__).parent / "_static"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.dpi": 150})


def save(fig, name, quality=82):
    """Write the figure as docs/_static/<name>.webp."""
    STATIC.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "f.png"
        fig.savefig(png, bbox_inches="tight", pad_inches=0.08)
        subprocess.run(["cwebp", "-quiet", "-q", str(quality), str(png), "-o", str(STATIC / f"{name}.webp")], check=True)
    plt.close(fig)
    print(STATIC / f"{name}.webp", (STATIC / f"{name}.webp").stat().st_size // 1024, "kB")


# computed / reference for the 200 A, 10 mm argon arc (Hsu, Etemadi and Pfender 1983, computed values), default
# prescribed cathode current density; and the jet speed of the conducting thermionic cathode against Lowke et al. (1997)
# Hsu et al. (1983) case with the conducting cathode on the 100 um grid (docs/validation.md), then the 5 mm case
VALIDATION = [("peak temperature", 18.64 / 21.2), ("axis voltage", 11.7 / 13.3), ("peak jet speed", 285.0 / 294.0),
              ("pressure under cathode tip", 771.6 / 842.0), ("jet speed, 5 mm gap\n(Lowke et al. 1997)", 357.5 / 440)]


def validation():
    names, r = zip(*VALIDATION)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    y = np.arange(len(r))[::-1]
    ax.barh(y, np.array(r) - 1, left=1, color=["#3b75af" if abs(v - 1) <= 0.1 else "#c44e52" for v in r], height=0.55)
    ax.axvspan(0.9, 1.1, color="0.9", zorder=0)
    ax.axvline(1, color="k", lw=0.8)
    for yi, v in zip(y, r):
        ax.text(v + (0.015 if v > 1 else -0.015), yi, f"{100 * (v - 1):+.0f} %", va="center", ha="left" if v > 1 else "right", fontsize=9)
    ax.set(yticks=y, yticklabels=names, xlim=(0.35, 1.25), xlabel="computed / published reference")
    ax.set_title("200 A argon arc against published computations (shaded: within 10 %)", loc="left")
    save(fig, "validation")


if __name__ == "__main__":
    validation()
