# Detection Cross Sections
# All cross sections in cm^2
# All energies in MeV
from .constants import *
from .fmath import *
from .photon_xs import PECrossSection
from .matrix_element import *

from matplotlib.pyplot import hist2d


# Define ALP DETECTION cross-sections

#### Photon Coupling ####

def iprimakoff_dsigma_dtheta(theta, ea, g, ma, z, r0):
    # inverse-Primakoff scattering differential xs by theta
    # r0: screening parameter
    if ea < ma:
        return 0.0
    prefactor = (g * z)**2 / (2*137)
    q2 = -2*ea**2 + ma**2 + 2*ea*sqrt(ea**2 - ma**2)*cos(theta)
    beta = sqrt(ea**2 - ma**2)/ea
    return prefactor * (1 - exp(q2 * r0**2 / 4))**2 * (beta * sin(theta)**3)/(1+beta**2 - 2*beta*cos(theta))**2




def iprimakoff_nsigma(ea, g, ma, z, r0):
    # inverse-Primakoff scattering total xs (numerically integrated)
    # r0: screening parameter
    return quad(iprimakoff_dsigma_dtheta, 0, pi, args=(ea,g,ma,z,r0))[0]




def iprimakoff_sigma(ea, g, ma, z, r0 = 2.2e-10 / METER_BY_MEV):
    # inverse-Primakoff scattering total xs (Creswick et al)
    # r0: screening parameter
    prefactor = (g * z)**2 / (2*137)
    eta2 = r0**2 * (ea**2 - ma**2)
    return heaviside(ea-ma, 0.0)*prefactor * (((2*eta2 + 1)/(4*eta2))*log(1+4*eta2) - 1)




def dark_iprim_dsigma_dt(t, s, gZN, gaGZ, ma, mZp, M):
    # inverse Priamkoff with massive vector mediator (a + N -> \gamma + N via Z')
    prefactor = (gZN*gaGZ)**2 / (16*pi) / ((M + ma)**2 - s) / ((M - ma)**2 - s)
    return prefactor * (ma**2 * t * (M**2 + s) - (M*ma**2)**2 - t*((s-M**2)**2 + s*t) - t*(t-ma**2)/2) / (t-mZp**2)**2




def dark_iprim_dsigma_dcostheta(cosTheta, Ea, gZN, gaGZ, ma, mZp, z=6):
    # inverse Priamkoff with massive vector mediator (a + N -> \gamma + N via Z')
    prefactor = sqrt(M_P*(Ea - ma)*(2*Ea*M_P + ma**2))/(4*sqrt(2)*pi**2 * (2*Ea*M_P + M_P**2 + ma**2))
    t = ma**2 - ((ma**2 + 2*Ea*M_P)/(M_P + Ea - sqrt(Ea**2 - ma**2)*cosTheta)) * (Ea - sqrt(Ea**2 - ma**2)*cosTheta)
    s = M_P**2 + ma**2 + 2*Ea*M_P
    return prefactor * heaviside(Ea - ma, 0.0) * dark_iprim_dsigma_dt(t, s, gZN, gaGZ, ma, mZp, 2*z*M_P)




#### Electron Coupling ####

def axioelectric_sigma(energy, g, ma, mat):
    # Axio-electric total cross section for ionization
    pe_xs = PECrossSection(mat)
    beta = sqrt(np.heaviside(energy-ma,0.0) * (energy**2 - ma**2))/energy
    return  np.clip(np.heaviside(1.0 - energy, 0.0) *3 * power(energy * g / M_E, 2) * pe_xs.sigma_mev(energy) * \
        (1 - power(beta, 2/3)/3) / (16*pi*ALPHA*beta), a_min=0.0, a_max=None)




def icompton_sigma_old(ea, g, z=1):
    # TODO: deprecate
    # Total cross section (a + e- -> \gamma + e-)
    a = 1 / 137
    aa = g ** 2 / 4 / pi
    prefact = a * aa * pi / 2 / M_E / ea**2
    sigma = prefact * 2 * ea * (-(2*ea * (3*ea + M_E)/(2 * ea + M_E)**2) + np.log(2 * ea / M_E + 1))
    return z*sigma




def icompton_sigma(ea, ma, g, z=1):
    # Inverse Compton total cross section (a + e- -> \gamma + e-)
    # Borexino 2008, eq. 14
    ea_arr = np.asarray(ea, dtype=np.float64)
    above = ea_arr > ma
    out = np.zeros_like(ea_arr, dtype=np.float64)
    if np.any(above):
        e = ea_arr[above]
        y = 2 * M_E * e + ma**2
        pa = sqrt((e - ma) * (e + ma))
        prefactor = z * ALPHA * power(g / M_E, 2) / (8 * pa)
        out[above] = prefactor * (
            (2 * M_E**2 * (M_E + e) * y) / power(M_E**2 + y, 2)
            + (4 * M_E * (ma**4 + 2 * power(ma * M_E, 2) - power(2 * M_E * e, 2))) / (y * (M_E**2 + y))
            + log((M_E + e + pa) / (M_E + e - pa)) * (power(2 * M_E * pa, 2) + ma**4) / (pa * y)
        )
    return float(out) if np.ndim(ea) == 0 else out





def icompton_dsigma_det(ea, et, g, ma, z=1):
    # Inverse Compton differential cross section by electron recoil (a + e- -> \gamma + e-)
    # dSigma / dEt   electron kinetic energy
    # ea: axion energy
    # et: transferred electron energy = E_e - m_e.
    y = 2 * M_E * ea + ma ** 2
    prefact = z*(1/137) * g ** 2 / (4 * M_E ** 2)
    pa = np.sqrt(ea ** 2 - ma ** 2)
    eg = ea - et
    return -(prefact / pa) * (1 - (8 * M_E * eg / y) + (12 * (M_E * eg / y) ** 2)
                                - (32 * M_E * (pa * ma) ** 2) * eg / (3 * y ** 3))




def icompton_dsigma_domega(theta, Ea, ma, ge, z=1):
    # Compton differential cross section by solid angle (a + e- -> \gamma + e-)
    # dSigma / dOmega
    y = 2*M_E*Ea + ma**2
    pa = sqrt(Ea**2 - ma**2)
    e_gamma = 0.5*y/(M_E + Ea - pa*cos(theta))

    prefactor = z*ge**2 * ALPHA * e_gamma / (4*pi*2*pa*M_E**2)
    return prefactor * (1 + 4*(M_E*e_gamma/y)**2 - 4*M_E*e_gamma/y - 4*M_E*e_gamma*(ma*pa*sin(theta))**2 / y**3)




def pair_production_sigma(Ea, ma, ge, mat: Material, n_samples=10000, case="alp"):
    # External pair conversion cross section (a + N -> e+ e- N, or gamma + N -> e+ e- N for case="sm")
    # Returns cross section in MeV^-2 via importance-sampled 4D Monte Carlo integration.
    if np.ndim(Ea) > 0:
        Ea_arr = np.asarray(Ea, dtype=np.float64)
        return np.array([pair_production_sigma(float(e), ma, ge, mat, n_samples=n_samples, case=case) for e in Ea_arr.ravel()],
                        dtype=np.float64).reshape(Ea_arr.shape)

    ma_eff = 0.0 if case == "sm" else ma
    if Ea <= 2*M_E or Ea <= ma_eff:
        return 0.0

    ep = np.random.uniform(M_E, Ea - M_E, n_samples)
    em = Ea - ep
    p1 = sqrt(ep**2 - M_E**2)
    p2 = sqrt(em**2 - M_E**2)
    va = sqrt((Ea - ma_eff) * (Ea + ma_eff)) / Ea

    # Importance sample polar angles tp, tm in [0, pi] with y = 1 / (1 + (theta / theta_s)^2)
    # matching the Bethe-Heitler / ALP forward peak 1 / (theta^2 + theta_s^2)^2 over the full [0, pi] domain.
    m_scale = sqrt(max(M_E**2 - 0.25*ma_eff**2, (0.05*M_E)**2)) if ma_eff < 2*M_E else max(M_E, ma_eff)
    th_s1 = np.minimum(m_scale / ep, pi)
    th_s2 = np.minimum(m_scale / em, pi)
    y1_min = 1.0 / (1.0 + (pi / th_s1)**2)
    y2_min = 1.0 / (1.0 + (pi / th_s2)**2)
    y1 = np.random.uniform(y1_min, 1.0)
    y2 = np.random.uniform(y2_min, 1.0)
    tp = th_s1 * sqrt((1.0 - y1) / y1)
    tm = th_s2 * sqrt((1.0 - y2) / y2)
    # sin(theta) dtheta = sinc(theta/pi) * (theta_s^2 / (2 * y^2)) dy
    jac_tp = (1.0 - y1_min) * (th_s1**2 / (2.0 * y1**2)) * np.sinc(tp / pi)
    jac_tm = (1.0 - y2_min) * (th_s2**2 / (2.0 * y2**2)) * np.sinc(tm / pi)

    # Importance sample azimuth phi in [0, 2*pi] around the back-to-back minimum-q^2 peak at phi = pi
    s_phi = min(1.0, max(0.02, 2.0 * m_scale / Ea))
    u_lim = np.arctan(pi / s_phi)
    u_phi = np.random.uniform(-u_lim, u_lim, n_samples)
    phi = pi + s_phi * np.tan(u_phi)
    jac_phi = (2.0 * u_lim) * s_phi / (cos(u_phi)**2)

    phase_space = (Ea - 2*M_E) * jac_phi * jac_tp * jac_tm * (p1 * p2 / (512 * pi**4 * Ea * va))

    total = 0.0
    for m_i, n_i, z_i, f_i in zip(mat.m, mat.n, mat.z, mat.frac):
        m2 = M2PairProduction(ma, m_i, n_i, z_i)
        m2_wgts = m2.m2(Ea, ep, tp, tm, phi, coupling=ge, case=case)
        total += f_i * float(np.mean(phase_space * m2_wgts / m_i**2))

    return float(total)