"""Generate the LTE argon property table used by alloybot.properties.

Thermodynamic and transport properties: Mutation++ (Scoggins et al., SoftwareX 12, 100575, 2020),
species e-, Ar, Ar+ with the RRHO thermodynamic database, run through its `mppequil` tool.
Net emission coefficient: optically thin sum over the NIST Atomic Spectra Database lines of Ar I and
Ar II whose lower level is not the ground state (resonance lines are taken as fully self-absorbed),
plus the Kramers-Unsold free-bound and free-free continuum below the 4s recombination edge.

Usage: python make_argon_table.py MPPEQUIL NIST_ArI.tsv NIST_ArII.tsv SPECIES_XML OUT.npz [pressure_Pa]
Second ionisation is not included, so values above about 20 kK at 1 atm are approximate.
"""
import csv, re, subprocess, sys
import numpy as np

H, C, KB, QE, ME, EPS0 = 6.62607015e-34, 2.99792458e8, 1.380649e-23, 1.602176634e-19, 9.1093837015e-31, 8.8541878128e-12
CM = H * C * 100.0  # J per cm^-1
mppequil, f_ar1, f_ar2, f_xml, out = sys.argv[1:6]
p = float(sys.argv[6]) if len(sys.argv) > 6 else 101325.0
T = np.arange(300.0, 30000.1, 100.0)

def mpp(flags):
    cmd = [mppequil, "--species-list", "e- Ar Ar+", "--elem-x", "Ar:1.0,e-:0.0", "--thermo-db", "RRHO",
           "-T", "300:100:30000", "-P", str(p), "--no-header", "--scientific", "10", *flags]
    return np.array([[float(v) for v in ln.split()] for ln in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines() if ln.strip()])

m = mpp(["-m", "0,3,9,11,32,33,40,4"])
assert np.allclose(m[:, 0], T)
rho, cp, h, mu, k, sigma, nd = m[:, 1:].T
x_e, x_ar, x_ion = mpp(["-s", "0"]).T[-3:]

def levels(name):  # (g, E[J]) of a species from the Mutation++ species.xml
    block = re.search(r'<species name="%s">.*?</species>' % re.escape(name), open(f_xml).read(), re.S).group(0)
    return np.array([(float(g), float(e) * CM) for g, e in re.findall(r'degeneracy="\s*([\d.]+)"\s+energy="\s*([\d.]+)"', block)]).T

def lines(fn):  # upper-level energy [J], g_k, A_ki [1/s], photon energy [J], for non-resonant lines with a transition probability
    rows = []
    for r in csv.DictReader(open(fn), delimiter="\t"):
        try:
            a, ei, ek, gk = (float(r[c].strip('"[]()')) for c in ("Aki(s^-1)", "Ei(cm-1)", "Ek(cm-1)", "g_k"))
        except (ValueError, TypeError):
            continue
        if ei > 0.0:
            rows.append((ek * CM, gk, a, (ek - ei) * CM))
    return np.array(rows).T

beta = 1.0 / (KB * T)
eps = np.zeros_like(T)
for n_s, sp, fn in ((x_ar * nd, "Ar", f_ar1), (x_ion * nd, "Ar+", f_ar2)):
    g, e = levels(sp)
    q = (g[:, None] * np.exp(-e[:, None] * beta)).sum(0)
    ek, gk, a, de = lines(fn)
    eps += n_s / q * (gk[:, None] * a[:, None] * de[:, None] * np.exp(-ek[:, None] * beta)).sum(0) / (4 * np.pi)
# Kramers-Unsold continuum [W m^-3 sr^-1 Hz^-1] = C1 n_e n_i / sqrt(T), flat below the edge nu_g, exponential above it
c1 = 16 * np.pi * QE**6 / (3 * C**3 * (4 * np.pi * EPS0) ** 3 * np.sqrt(6 * np.pi * ME**3 * KB))
nu_g = (15.7596 * QE - 93144.1 * CM) / H  # ionisation energy of Ar minus the lowest 4s level
eps += c1 * (x_e * nd) * (x_ion * nd) / np.sqrt(T) * (nu_g + KB * T / H)
np.savez_compressed(out, T=T, rho=rho, cp=cp, h=h, mu=mu, k=k, sigma=sigma, nec=eps, pressure=p)
for t in (5e3, 1e4, 1.5e4, 2e4, 2.5e4):
    i = int(round((t - 300) / 100))
    print(f"T={t:7.0f} rho={rho[i]:.4e} cp={cp[i]:.4e} h={h[i]:.4e} mu={mu[i]:.3e} k={k[i]:.3f} sigma={sigma[i]:.4e} nec={eps[i]:.3e} xe={x_e[i]:.3f}")
