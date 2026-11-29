# Production Cross Sections
# All cross sections in cm^2
# All energies in MeV

from .constants import *
from .fmath import *
from .decay import *
from .form_factors import *

def nuclear_ff(t, m, z, a):
    # Parameterization of the coherent nuclear form factor (Tsai, 1986)
    # t: MeV
    # m: nucleus mass
    # z: atomic number
    # a: number of nucleons
    return (2*m*z**2) / (1 + t / (164000 * np.power(a, -2/3)))**2




def atomic_elastic_ff(t, z):
    # Coherent atomic form factor parameterization (Tsai, 1986)
    # Fit based on Thomas-Fermi model
    # t: MeV
    # m: nucleus mass
    # z: atomic number
    b = 184*np.power(2.718, -1/2)*np.power(z, -1/3) / M_E
    return (z*t*b**2)**2 / (1 + t*b**2)**2



#### Photon coupling ####

def free_primakoff_dsigma_dt(t, s, ma, M, g):
    # Free spin-1/2 target Primakoff production dsigma/dt (gamma + N -> a + N), MeV^-4
    num = ALPHA * g**2 * (t*(M**2 + s)*ma**2 - (M * ma**2)**2 - t*((s-M**2)**2 + s*t) - t*(t-ma**2)**2 / 2)
    denom = 8 * t**2 * (s - M**2)**2
    safe_denom = np.where(denom != 0.0, denom, 1.0)
    val = np.where((t < 0.0) & (s > (M + ma)**2), np.maximum(num / safe_denom, 0.0), 0.0)
    return float(val) if np.ndim(val) == 0 else val




class PrimakoffSigmaFF:
    # Primakoff scattering with combined coherent Nuclear (Helm) and Atomic (Tsai) form factors
    def __init__(self, mat: Material):
        self.mat = mat
        self.z = mat.z[0]
        self.M = mat.m[0]
        self.helm_ff = NuclearHelmFF(mat.n[0], mat.z[0])
        self.atomic_ff = ElectronElasticFF(mat)
        self.ff2_list = [AtomicPlusNuclearFF(int(n), int(z)) for n, z in zip(mat.n, mat.z)]

    def dsigma_dt(self, t, s, ma, M, g):
        t_arr = np.asarray(t, dtype=np.float64)
        dsigma_dt = free_primakoff_dsigma_dt(t_arr, s, ma, M, g)
        valid = t_arr < 0.0
        q = np.where(valid, np.sqrt(np.where(valid, -t_arr, 1.0)), 1.0)
        ff2 = np.zeros_like(q, dtype=np.float64)
        for frac, ff in zip(self.mat.frac, self.ff2_list):
            ff2 = ff2 + frac * np.where(valid & (q > 1e-9), ff(q), 0.0)
        val = np.where(valid, dsigma_dt * ff2, 0.0)
        return float(val) if np.ndim(t) == 0 else val

    def _species_xs(self, egamma, ma, g, M, ff):
        s = M**2 + 2.0 * M * egamma
        if s <= (M + ma)**2:
            return 0.0
        pg_cm = (s - M**2) / (2.0 * sqrt(s))
        pa_cm = sqrt((s - (M + ma)**2) * (s - (M - ma)**2)) / (2.0 * sqrt(s))
        ea_cm = sqrt(pa_cm**2 + ma**2)
        tmin = ma**2 - 2.0 * pg_cm * (ea_cm + pa_cm)
        tmax = (M**2 * ma**4) / (s * tmin) if ma > 0.0 else 0.0
        q_min2 = max(-tmax, 1e-16)
        q_max2 = -tmin
        if q_max2 <= q_min2:
            return 0.0

        def integrand_u(u):
            q2 = exp(u)
            return q2 * free_primakoff_dsigma_dt(-q2, s, ma, M, g) * ff(sqrt(q2))

        return float(quad(integrand_u, log(q_min2), log(q_max2), epsrel=1e-10, limit=200)[0])

    def __call__(self, egamma, ma, g):
        eg_arr = np.asarray(egamma, dtype=np.float64)
        out = np.zeros_like(eg_arr, dtype=np.float64)
        for idx, eg in np.ndenumerate(eg_arr):
            total = 0.0
            for frac, M, ff in zip(self.mat.frac, self.mat.m, self.ff2_list):
                total += frac * self._species_xs(float(eg), ma, g, float(M), ff)
            out[idx] = total
        return float(out) if np.ndim(egamma) == 0 else out




def primakoff_dsigma_dtheta(theta, energy, z, ma, g=1):
    # Primakoff scattering production diffxs by theta (γ + A -> a + A)
    if energy < ma:
        return 0
    pa = sqrt(energy**2 - ma**2)
    t = 2*energy*(pa*cos(theta) - energy) + ma**2
    ff = 1 #_nuclear_ff(t, ma, z, 2*z)
    return ALPHA * (g * z * ff * pa**2 / t)**2 * sin(theta)**3 / 4




def primakoff_nsigma(energy, z, ma, g=1):
    # Primakoff production total xs, numerical eval. (γ + A -> a + A)
    return quad(primakoff_dsigma_dtheta, 0, pi, args=(energy,z,ma,g), limit=3)[0]




def primakoff_sigma_tsai(energy, z, a, ma, g):
    # Primakoff production total xs (γ + A -> a + A)
    # Tsai, '86 (ma << E)
    if energy < ma:
        return 0
    M_E = 0.511
    prefactor = (1 / 137 / 4) * (g ** 2)
    return prefactor * ((z ** 2) * (log(184 * power(z, -1 / 3)) \
        + log(403 * power(a, -1 / 3) / M_E)) \
        + z * log(1194 * power(z, -2 / 3)))




def primakoff_sigma(eg, g, ma, z, r0 = 2.2e-10 / METER_BY_MEV):
    # Primakoff production total xs (gamma + Z -> a + Z), screened static-nucleus limit (Creswick et al.)
    # r0: atomic screening length in MeV^-1
    eg_arr = np.asarray(eg, dtype=np.float64)
    above = eg_arr > ma
    prefactor = ALPHA * (g * z)**2 / 4.0
    out = np.zeros_like(eg_arr, dtype=np.float64)
    if np.any(above):
        e = eg_arr[above]
        beta = np.sqrt((e - ma) * (e + ma)) / e
        inv_eta2 = 1.0 / (r0 * e)**2
        a = 1.0 + beta**2 + inv_eta2
        q_plus2 = (1.0 + beta)**2 + inv_eta2
        q_minus2 = (1.0 - beta)**2 + inv_eta2
        eps = 2.0 * beta / a
        small = eps < 1e-3
        angular = np.where(
            small,
            0.5 * a * (eps**3 / 3.0 + eps**5 / 5.0 + eps**7 / 7.0),
            0.25 * a * np.log(q_plus2 / q_minus2) - beta,
        )
        out[above] = prefactor * angular
    return float(out) if np.ndim(eg) == 0 else out




def epem_to_alp_photon_dsigma_de(ea, ep, g=1.0, ma=1.0, z=1):
    # e+ e- annihilation into gamma ALP via a virtual photon (dSigma / dEa, MeV^-3)
    ep_min = max((ma**2 - 2*M_E**2)/(2*M_E), M_E)
    valid_ep = ep > ep_min
    ep_s = np.where(valid_ep, ep, ep_min + 1.0)

    s = 2 * M_E * (M_E + ep_s)
    sqrt_s = sqrt(s)
    ps_cm = (s - ma**2) / (2 * sqrt_s)
    pp_cm = sqrt(s - 4*M_E**2) / 2
    es_cm = (s + ma**2) / (2 * sqrt_s)
    ep_cm = sqrt_s / 2

    gamma = (M_E + ep_s) / sqrt_s
    gamma_beta = sqrt((ep_s - M_E) * (ep_s + M_E)) / sqrt_s

    costheta = (ea - gamma * es_cm) / (gamma_beta * ps_cm)
    valid = valid_ep & (np.abs(costheta) <= 1.0)

    t = ma**2 + M_E**2 - 2 * (ep_cm * es_cm - pp_cm * ps_cm * costheta)

    # Spin-averaged |M|^2 (1/4 initial e+e- spin avg => pi*ALPHA instead of 4*pi*ALPHA)
    m_st = z * pi * ALPHA * g**2 * (2*s*M_E**4 + 2*M_E**2 * (ma**4 - s*ma**2 - 2*s*t)
        + s*(ma**4 - 2*ma**2 * (s + t) + s**2 + 2*s*t + 2*t**2)) / s**2

    # Exact lab Jacobian |dt / dEa| = 2 * pp_cm / (gamma * beta) = 2 * M_E
    val = np.where(valid, (2 * M_E) * m_st / (16 * pi * (s - 4*M_E**2) * s), 0.0)
    return float(val) if np.ndim(val) == 0 else val






#### Electron coupling ####

def compton_sigma(eg, g, ma, z=1):
    # Compton scattering total cross section (γ + e- > a + e-)
    # Taken from 0807.2926 (Gondolo & Raffelt).
    eg_arr = np.asarray(eg, dtype=np.float64)
    eg_min = ma + ma**2 / (2 * M_E)
    above = eg_arr > eg_min
    out = np.zeros_like(eg_arr, dtype=np.float64)
    if np.any(above):
        e = eg_arr[above]
        s = 2*e*M_E + M_E**2
        p0 = 0.5*(2*e*M_E + ma**2)/sqrt(s)
        k0 = (e*M_E + M_E**2)/sqrt(s)
        p = sqrt(p0**2 - ma**2)
        k = sqrt(s) - k0
        prefactor = (z*ALPHA*g**2 / (8*s)) * (p/k)
        out[above] = prefactor * (-3 + (M_E**2 - ma**2)/s + 8*s*power(ma / (2*e*M_E), 2)
                                  + (1 - (ma**2 / (e*M_E)) + (ma**2 * (ma**2 - 2*M_E**2)/(2*power(e*M_E, 2))))
                                    * (sqrt(s)/p)*log((2*p0*k0 + 2*p*k - ma**2)/(2*p0*k0 - 2*p*k - ma**2)))
    return float(out) if np.ndim(eg) == 0 else out




def compton_dsigma_dea(ea, eg, g, ma, z=1):
    # Differential cross-section dS/dE_a. (γ + e- > a + e-)
    a = 1 / 137
    aa = g ** 2 / 4 / pi
    s = 2 * M_E * eg + M_E ** 2
    x = ((ma**2 / (2*eg*M_E)) - ea / eg + 1)

    xmin = ((s - M_E**2)*(s - M_E**2 + ma**2) 
            - (s - M_E**2)*sqrt((s - M_E**2 + ma**2)**2 - 4*s*ma**2))/(2*s*(s-M_E**2))
    xmax = ((s - M_E**2)*(s - M_E**2 + ma**2) 
            + (s - M_E**2)*sqrt((s - M_E**2 + ma**2)**2 - 4*s*ma**2))/(2*s*(s-M_E**2))

    thresh = heaviside(eg - ma, 0.0)*heaviside(x-xmin,0.0)*heaviside(xmax-x,0.0)
    return z * thresh * (1 / eg) * pi * a * aa / (s - M_E ** 2) * (x / (1 - x) * (-2 * ma ** 2 / (s - M_E ** 2) ** 2
                                                                * (s - M_E ** 2 / (1 - x) - ma ** 2 / x) + x))




def compton_dsigma_domega(theta, Ea, ma, ge):
    # Differential cross-section dS/dOmega_a. (γ + e- > a + e-)
    y = 2*M_E*Ea + ma**2
    pa = sqrt(Ea**2 - ma**2)
    e_gamma = 0.5*y/(M_E + Ea - pa*cos(theta))

    prefactor = ge**2 * ALPHA * e_gamma / (4*pi*2*pa*M_E**2)
    return prefactor * (1 + 4*(M_E*e_gamma/y)**2 - 4*M_E*e_gamma/y - 4*M_E*e_gamma*(ma*pa*sin(theta))**2 / y**3)




def brem_dsigma_dea_domega(Ea, thetaa, Ee, g, ma, z):
    # Differential cross section d^2 Sigma/(dE_a dOmega) for ALP bremsstrahlung (e- Z -> e- Z a)
    # Tsai, 1986 (PRD 34, 1326, Eq. 2.10)
    valid = (Ea > ma) & (Ea < Ee - M_E) & (thetaa >= 0.0) & (thetaa <= pi)
    x = np.where(valid, Ea / Ee, 0.5)
    l = (Ee * thetaa / M_E)**2
    U = l*x*M_E**2 + x*M_E**2 + ((1-x)*ma**2) / x
    tmin = (U / (2*Ee*(1-x)))**2
    a = 111*power(z, -1/3)/M_E
    aPrime = 773*power(z, -2/3)/M_E

    # Atomic elastic + inelastic form factor chi (Tsai 1986 Eq. 2.10)
    chi = z**2 * (log((a*M_E)**2 * (1+l) / (a**2 * tmin + 1)) - 1) \
        + z * (log((aPrime*M_E)**2 * (1+l) / (aPrime**2 * tmin + 1)) - 1)

    prefactor = ((ALPHA * g)**2 / (4*pi**2)) * Ee / U**2
    bracket = (x**3 - 2*(ma*x)**2 * (1-x)/U
               + 2*(ma/U)**2 * (x*(ma*(1-x))**2 + M_E**2 * x**3 * (1-x)))

    val = np.where(valid & (chi > 0.0), chi * prefactor * bracket, 0.0)
    return float(val) if np.ndim(val) == 0 else val




def brem_dsigma_dea(Ea, Ee, g, ma, z):
    # Differential cross section dSigma/dE_a for ALP bremsstrahlung (e- Z -> e- Z a)
    # Tsai, 1986
    r0 = ALPHA / M_E
    x = Ea / Ee
    f = power(ma / (x * M_E), 2) * (1 - x)
    ln_el = log(184*power(z, -1/3))
    ln_inel = log(1194*power(z, -2/3))

    prefactor = 2 * r0**2 * g**2 / 4 / pi / Ee  # divide by Ee to change dsigma/dx into dsigma/dEa
    phase_space = ((x * (1 + f/1.5)/power(1+f, 2)) * (z**2 * ln_el + z * ln_inel) \
                        + x * (z**2 + z) * ((1+f)*log(1+f)/(3*f**2) - (1 + 4*f + 2*f**2)/(3 * f * power(1+f, 2))))
    return prefactor * phase_space * heaviside(phase_space, 0.0)




def brem_sigma(Ee, g, ma, z=1):
    # Total axion bremsstrahlung production cross section (e- Z -> e- Z a)
    # Tsai 1986
    #ea_max = Ee * (1 - max(power(M_E/ma, 2), power(ma/Ee, 2)))
    ea_max = Ee * (1 - power(ma/Ee, 2))
    return heaviside(Ee-ma,0.0)*quad(brem_dsigma_dea, ma, ea_max, args=(Ee, g, ma, z,))[0]




def brem_sigma_v2(Ee, g, ma, z=1):
    # Total axion bremsstrahlung production cross section (e- Z -> e- Z a)
    # Tsai 1986
    return heaviside(Ee-ma,0.0)*quad(brem_dsigma_dea, ma, Ee*0.9999, args=(Ee, g, ma, z,))[0]




def brem_sigma_mc(Ee, g, ma, z=1, nsamples=100):
    ea_max = Ee * (1 - power(ma/Ee, 2))
    ea_rnd = np.random.uniform(ma, ea_max, nsamples)
    mc_vol = (Ee - ma)/nsamples
    return mc_vol * np.sum(brem_dsigma_dea(ea_rnd, Ee, g, ma, z))




def resonance_sigma(ee, ma, g):
    # Resonant production cross section (e- e+ -> a) for pseudoscalar ALP
    # ee: incident positron lab energy (MeV)
    ee_arr = np.asarray(ee, dtype=np.float64)
    gamma_ee = W_ee(g, ma)
    out = np.zeros_like(ee_arr, dtype=np.float64)
    if gamma_ee > 0.0:
        above = ee_arr > M_E
        if np.any(above):
            s = 2 * M_E * (ee_arr[above] + M_E)
            out[above] = (4 * pi / (s - 4 * M_E**2)) * (
                ma**2 * gamma_ee**2 / ((s - ma**2)**2 + (ma * gamma_ee)**2)
            )
    return float(out) if np.ndim(ee) == 0 else out




def resonance_peak(g, ma):
    # Energy-integrated narrow-width resonant cross section \int sigma(E+) dE+ (MeV^-1)
    if ma <= 2 * M_E:
        return 0.0
    return pi * g**2 / (4 * M_E * sqrt(1 - power(2 * M_E / ma, 2)))




def associated_dsigma_dcos_CM(costheta_cm, ep_lab, ma, g, z=1):
    # Associated production from pair annihilation (e+ e- -> \gamma a)
    # Calculated with Mathematica
    s = 2*M_E*(ep_lab + M_E)
    ea_cm = sqrt(power(s - ma**2, 2) / (4*s) + ma**2)
    ep_cm = sqrt(M_E * (ep_lab + M_E) / 2)
    pa_cm = sqrt(ea_cm**2 - ma**2)
    pp_cm = sqrt(ep_cm**2 - M_E**2)
    t = ma**2 + M_E**2 - 2 * (ep_cm * ea_cm - pp_cm * pa_cm * costheta_cm)

    u_prop = (M_E**2 + ma**2 - s - t)
    t_prop = (M_E**2 - t)
    tmast = t * (-ma**2 + s + t)

    Mt2 = -4*((-M_E**2 * (s + ma**2)) + 3*M_E**4 + tmast)/t_prop**2
    Mu2 = -4*((M_E**2 * (ma**2 - 3*s - 4*t)) + 7*M_E**4 + tmast)/u_prop**2
    MtMu = 4*((M_E**2 * (s - 2*t)) - 3*M_E**4 + tmast)/(u_prop*t_prop)

    M2 = Mt2 + Mu2 + 2*MtMu
    jacobian = 2 * ep_cm * ea_cm  # dt/dcostheta

    prefactor = z * (4*pi*ALPHA) * g**2
    
    return heaviside(ep_lab - max((ma**2 - M_E**2)/(2*M_E), M_E), 1.0) * prefactor * jacobian * M2 / (16*pi*(s - 4*M_E**2)*s)




def brem_dsigma_dea_vector(Ea, Ee, coupling, ma, z):
    # Vector bremsstrahlung from an electron/positron beam with energy Ee
    # gives dsigma/dEa in the IWW approximation where Ea is the outgoing vector energy [1712.05706]
    # takes vector coupling and mass ma, and target material proton number z
    x = Ea / Ee
    ln_el = log(184*power(z, -1/3))
    ln_inel = log(1194*power(z, -2/3))

    chi = z**2 * ln_el + z * ln_inel
    
    prefactor = chi * (4*ALPHA**2 * coupling**2) / (4*pi)  # using coupling = e * epsilon if you want a dark photon
    return (1/Ee) * prefactor * (1 - x + x**2 / 3) / ((ma**2 * (1-x) / x) + x * M_E**2)




def brem_dsigma_dx_vector(x, coupling, ma, z):
    # Vector bremsstrahlung from an electron/positron beam with energy Ee
    # gives dsigma/dx in the IWW approximation where Ea is the outgoing vector energy [1712.05706]
    # takes vector coupling and mass ma, and target material proton number z
    ln_el = log(184*power(z, -1/3))
    ln_inel = log(1194*power(z, -2/3))

    chi = z**2 * ln_el + z * ln_inel
    
    prefactor = chi * (4*ALPHA**2 * coupling**2) / (4*pi)  # using coupling = e * epsilon if you want a dark photon
    return prefactor * (1 - x + x**2 / 3) / ((ma**2 * (1-x) / x) + x * M_E**2)




def dsig_dEv_dcostheta_vector_brem_etl(Ev, costheta, ttilde, Ebeam, mV, MTarget, ZTarget, ATarget):
    #Exact Tree-Level Dark Photon Bremsstrahlung  
    #e (ep) + Z -> e (epp) + V (w) + Z
    #result it dsigma/dx/dcostheta where x=E_darkphoton/E_beam and theta is angle between beam and dark photon

    x = Ev
    Jacobian = 1.0/Ebeam

    # kinematic boundaries
    if x*Ebeam < mV:
        return 0.
    
    k = np.sqrt((x * Ebeam)**2 - mV**2)
    p = np.sqrt(Ebeam**2 - M_E**2)
    V = np.sqrt(p**2 + k**2 - 2*p*k*costheta)
    
    
    utilde = -2 * (x*Ebeam**2 - k*p*costheta) + mV**2
    
    discr = utilde**2 + 4*MTarget*utilde*((1-x)*Ebeam + MTarget) + 4*MTarget**2 * V**2
    # kinematic boundaries
    if discr < 0:
        return 0.
        
    Qplus = V * (utilde + 2*MTarget*((1-x)*Ebeam + MTarget)) + ((1-x)*Ebeam + MTarget) * np.sqrt(discr)
    Qplus = Qplus/(2*((1-x)*Ebeam + MTarget)**2-2*V**2)
    
    Qminus = V * (utilde + 2*MTarget*((1-x)*Ebeam + MTarget)) - ((1-x)*Ebeam + MTarget) * np.sqrt(discr)
    Qminus = Qminus/(2*((1-x)*Ebeam + MTarget)**2-2*V**2)
    
    Qplus = np.fabs(Qplus)
    Qminus = np.fabs(Qminus)
    
    tplus = 2*MTarget*(np.sqrt(MTarget**2 + Qplus**2) - MTarget)
    tminus = 2*MTarget*(np.sqrt(MTarget**2 + Qminus**2) - MTarget)

    # Physical region checks
    if tplus < tminus:
        return 0.
    
    tconv = (2*MTarget*(MTarget + Ebeam)*np.sqrt(Ebeam**2 + M_E**2)/(MTarget*(MTarget+2*Ebeam) + M_E**2))**2
    t = ttilde*tconv
    if t > tplus or t < tminus:
        return 0.
            
    q0 = -t/(2*MTarget)
    q = np.sqrt(t**2/(4*MTarget**2)+t)
    costhetaq = -(V**2 + q**2 + M_E**2 -(Ebeam + q0 -x*Ebeam)**2)/(2*V*q)

    # kinematic boundaries
    if np.fabs(costhetaq) > 1.:
        return 0.
    mVsq2mesq = (mV**2 + 2*M_E**2)
    Am2 = -8 * MTarget * (4*Ebeam**2 * MTarget - t*(2*Ebeam + MTarget)) * mVsq2mesq
    A1 = 8*MTarget**2/utilde
    Am1 = (8/utilde) * (MTarget**2 * (2*t*utilde + utilde**2 + 4*Ebeam**2 * (2*(x-1)*mVsq2mesq - t*((x-2)*x+2)) + 2*t*(-mV**2 + 2*M_E**2 + t)) - 2*Ebeam*MTarget*t*((1-x)*utilde + (x-2)*(mVsq2mesq + t)) + t**2*(utilde-mV**2))
    A0 = (8/utilde**2) * (MTarget**2 * (2*t*utilde + (t-4*Ebeam**2*(x-1)**2)*mVsq2mesq) + 2*Ebeam*MTarget*t*(utilde - (x-1)*mVsq2mesq))
    Y = -t + 2*q0*Ebeam - 2*q*p*(p - k*costheta)*costhetaq/V 
    W= Y**2 - 4*q**2 * p**2 * k**2 * (1 - costheta**2)*(1 - costhetaq**2)/V**2
    
    if W == 0.:
        print("x, costheta, t = ", [x, costheta, t])
        print("Y, q, p, k, costheta, costhetaq, V" ,[Y, q, p, k, costheta, costhetaq, V])
        
    # kinematic boundaries
    if W < 0:
        return 0.
    
    phi_integral = (A0 + Y*A1 + Am1/np.sqrt(W) + Y * Am2/W**1.5)/(8*MTarget**2)

    formfactor_separate_over_tsquared = Gelastic_inelastic_over_tsquared(t, ZTarget, ATarget)
    
    ans = formfactor_separate_over_tsquared*np.power(ALPHA, 3) * k * Ebeam * phi_integral/(p*np.sqrt(k**2 + p**2 - 2*p*k*costheta))
    
    return(ans*tconv*Jacobian)