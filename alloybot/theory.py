"""Closed-form estimates for a multi-electrode arc furnace, in SI units.

Each function is one line of algebra derived in the manuscript (section and equation named in its docstring)
and is compared there with the numerical arc and pool models. None of them contains a fitted constant.
"""
import numpy as np

MU0, KB, QE, ME, EPS0, SIGMA_SB = 4e-7 * np.pi, 1.380649e-23, 1.602176634e-19, 9.1093837015e-31, 8.8541878128e-12, 5.670374419e-8


def hall_parameter(B, n_e, T, ln_lambda=4.0, n_n=0.0, q_en=1e-20):
    """Electron Hall parameter omega_ce / (nu_ei + nu_en); T in kelvin, densities in m^-3 (Sec. II A).

    nu_ei is the Spitzer momentum-transfer rate, nu_en = n_n q_en v_th with a constant cross section q_en."""
    v_th = np.sqrt(8 * KB * T / (np.pi * ME))
    nu_ei = 4 * np.sqrt(2 * np.pi) / 3 * n_e * QE**4 * ln_lambda / ((4 * np.pi * EPS0) ** 2 * np.sqrt(ME) * (KB * T) ** 1.5)
    return QE * B / ME / (nu_ei + n_n * q_en * v_th)


def column_field(sigma, emission):
    """Electric field of a radiation-limited column, E = sqrt(4 pi eps_N / sigma) (Sec. III A)."""
    return np.sqrt(4 * np.pi * emission / sigma)


def column_radius(current, sigma, emission):
    """Radius of the uniform channel that carries `current` at the field of column_field (Sec. III A)."""
    return np.sqrt(current / (np.pi * sigma * column_field(sigma, emission)))


def pinch_pressure(current, radius):
    """Pressure on the axis of a uniform current channel of radius a above ambient, mu0 I^2 / (4 pi^2 a^2) (Sec. III B).

    Assumes uniform current density inside a. With a = sqrt(I/(pi j_max)) it becomes mu0 I j_max/(4 pi), 2.6 times the
    value for the exponential profile of the arc models (pinch_pressure_exponential)."""
    return MU0 * current**2 / (4 * np.pi**2 * radius**2)


def pinch_pressure_exponential(current, j_max):
    """Axis pressure above ambient for the exponential current density j = j_max exp(-b r) that carries `current`.

    Assumes the Hsu-Etemadi-Pfender cathode profile, I = 2 pi j_max / b^2; integrating dp/dr = -j B gives
    p(0) = (ln 2 - 1/2) mu0 I j_max / (2 pi) (as in results/arc/scaling.md)."""
    return (np.log(2.0) - 0.5) * MU0 * current * j_max / (2 * np.pi)


def jet_speed(current, radius_cathode, rho, j_max=None):
    """Maecker jet speed sqrt(2 p_c / rho) (Sec. III B). With j_max, p_c is pinch_pressure_exponential (the arc model's
    cathode profile); without, the uniform channel of radius a_c, v = I / (pi a_c) sqrt(mu0 / (2 rho))."""
    p_c = pinch_pressure_exponential(current, j_max) if j_max is not None else pinch_pressure(current, radius_cathode)
    return np.sqrt(2 * p_c / rho)


def split_thrust_ratio(currents, tilt):
    """Vertical thrust of separate arcs over the axial thrust of one arc carrying their total current (Sec. III, Eq. split_sep).

    Each channel obeys jet_thrust with the same Lambda_F (a / a_c does not depend on current when j_max and the column
    field do not), so arc k gives mu0 I_k^2 Lambda_F / (4 pi) along its rod; projected on the vertical with the rod tilt
    (radians) the ratio is cos(tilt) sum I_k^2 / (sum I_k)^2: cos(tilt) / N for N equal arcs (0.20 for 4 arcs at 35 deg).
    Holds where the channels are separate at the cathode, where the jet is generated; merging downstream redistributes
    axial momentum but cannot add to it, so this is an upper bound for the momentum reaching the melt."""
    I = np.asarray(currents, dtype=float)
    return np.cos(tilt) * np.sum(I**2) / np.sum(I) ** 2


def merged_ring_thrust(current, n, ring_radius, radius_cathode, radius_merged):
    """Axial self-field force of n channels of current/n each, from cathode radius a_c on a ring of radius R_r, merging
    into one column of radius a_m (manuscript appendix, Eq. split_merged): from the magnetic energy per unit length, with
    prod_{j != i} d_ij = n R_r^(n-1) for n currents on a ring,
    mu0 I^2 / (4 pi) [(ln(R_r / a_c) + 1/4) / n + ln(a_m / R_r) - 1/4 - ln(n) / n].
    n = 1 gives jet_thrust, mu0 I^2 / (4 pi) ln(a_m / a_c).

    Applies only when the channels start inside the column they merge into, R_r < a_m; elsewhere it returns nan (the
    bracket turns negative, which is not a thrust). In the furnace the cathode spots lie on the 6 mm tip circle, outside
    a 3.7 mm merged column, so it does not apply there: use split_thrust_ratio."""
    f = MU0 * current**2 / (4 * np.pi) * ((np.log(ring_radius / radius_cathode) + 0.25) / n + np.log(radius_merged / ring_radius)
                                          - 0.25 - np.log(n) / n)
    return np.where((n == 1) | (np.asarray(ring_radius) < radius_merged), f, np.nan)


def jet_thrust(current, radius_cathode, radius_column):
    """Axial force of the self-field on an expanding channel, mu0 I^2 / (4 pi) ln(a / a_c) (Sec. III B)."""
    return MU0 * current**2 / (4 * np.pi) * np.log(radius_column / radius_cathode)


def bending_radius(spacing, radius_cathode, radius_column):
    """Radius of curvature of a jet attracted by a parallel equal current, d ln(a / a_c) / 2 (Sec. III C).

    The current cancels: attraction mu0 I^2 / (2 pi d) per length over thrust mu0 I^2 ln(a / a_c) / (4 pi)."""
    return 0.5 * spacing * np.log(radius_column / radius_cathode)


def multipole_field(current, n, ring_radius, r):
    """|B| near the axis of n equal parallel currents on a ring, mu0 n I r^(n-1) / (2 pi R^n) (Sec. III D)."""
    return MU0 * n * current * r ** (n - 1) / (2 * np.pi * ring_radius**n)


def lorentz_speed(current, spot_radius, rho):
    """Speed driven in the melt by current entering through a spot, I / (2 pi a) sqrt(mu0 / rho) (Sec. IV B)."""
    return current / (2 * np.pi * spot_radius) * np.sqrt(MU0 / rho)


def marangoni_speed(dgamma_dT, heat_flux, mu, k, nu, alpha):
    """Surface speed of thermocapillary flow under a heat flux at low Prandtl number (Sec. IV C).

    u = sqrt(|gamma_T| q sqrt(alpha nu) / (mu k)), independent of the spot size."""
    return np.sqrt(abs(dgamma_dT) * heat_flux * np.sqrt(alpha * nu) / (mu * k))


def marangoni_superheat(heat_flux, spot_radius, speed, k, alpha):
    """Surface temperature excess under the spot for that flow, q sqrt(alpha a / u) / k (Sec. IV C)."""
    return heat_flux * np.sqrt(alpha * spot_radius / speed) / k


def skull_thickness(heat_flux_base, T_melt, T_water, k_solid, h_contact):
    """Solid layer between melt and hearth carrying `heat_flux_base`: k_s ((T_m - T_w) / q - 1 / h), >= 0 (Sec. IV A)."""
    return np.maximum(k_solid * ((T_melt - T_water) / heat_flux_base - 1.0 / h_contact), 0.0)


def mixing_time(length, speed, diffusivity):
    """Time to homogenise by chaotic stirring at stretching rate u / L, (L / 2u) ln(u L / D) (Sec. IV D)."""
    return 0.5 * length / speed * np.log(speed * length / diffusivity)


def knudsen_flux(p_vapour, molar_mass, T):
    """Hertz-Knudsen evaporation flux into vacuum, kg m^-2 s^-1 (Sec. IV E)."""
    return p_vapour * np.sqrt(molar_mass / (2 * np.pi * 8.314462618 * T))


def diffusion_limited_flux(p_vapour, molar_mass, T_film, diffusivity, film):
    """Evaporation flux limited by diffusion through a gas film of thickness `film`, kg m^-2 s^-1 (Sec. IV E)."""
    return diffusivity * p_vapour * molar_mass / (8.314462618 * T_film * film)


def lorentz_speed_ring(current, n, spot_radius, ring_radius, rho):
    """Lorentz-driven speed in the melt for `current` split evenly over `n` spots of Gaussian radius a on a ring of radius r_f.

    When r_f is not large compared with a and the pool depth the spots' currents merge into one column below the surface;
    a Gaussian with the same radial second moment, 2 a_eff^2 = 2 a^2 + r_f^2, gives u = I/(2 pi a_eff) sqrt(mu0/rho),
    so u_n/u_1 = a/sqrt(a^2 + r_f^2/2) at equal total current. For r_f >> a and depth the spots act separately and the
    speed tends to lorentz_speed(current/n, a). Returns the merged-column value (results/pool/lorentz_ring_note.md)."""
    a_eff = np.sqrt(spot_radius**2 + 0.5 * ring_radius**2 * (n > 1))
    return lorentz_speed(current, a_eff, rho)
