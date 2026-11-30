# Welcome to ALPlib.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8419292.svg)](https://doi.org/10.5281/zenodo.8419292)

### This is a python library for performing physics calculations for axion-like-particles (ALPs).

Author: Adrian Thompson
Contact: a.thompson@northwestern.edu


### Examples and usage instructions incoming.


# Required tools
* python 3.7 or higher
* matplotlib==3.10.6
* numpy==2.3.3
* scipy==1.16.2
* setuptools==75.8.2
* vegas==6.2.1
* mpmath==1.3.0

See also requirements.txt; you can use it via ```pip install -r requirements.txt```.


# ❗ $\color{red}{\text{Critical Bug Fixes}}$

- **`C-01` (`decay.py`):** Fixed `fp2`/`b1` for $m_a > 2m_f$ to use the complex square $f(\tau)^2$ instead of $|f(\tau)|^2$, taking the modulus in `W_gg_loop`.
- **`C-02` (`couplings.py`):** Fixed `gamma_loop` by removing an extra factor of 2, restoring the $1/2$ on the log term, and using complex $f(\tau)^2$ to match `W_gg_loop`.
- **`C-03` (`couplings.py`):** Fixed inverted signs on DFSZ quark couplings `cu0`/`cd0` across nucleon and pion functions to match Di Luzio et al. (2003.01100).
- **`C-04` (`form_factors.py`):** Fixed the proton dipole scale in `Gelastic_inelastic_over_tsquared` from `0.71` GeV$^2$ to `0.71e6` MeV$^2$, restoring the inelastic contribution to ETL dark-photon bremsstrahlung.
- **`C-05` (`form_factors.py`, `prod_xs.py`):** Added missing parentheses in `nuclear_ff` so the Tsai nuclear dipole scale $0.164\,\text{GeV}^2 A^{-2/3}$ stays in the denominator.
- **`C-06` (`materials.py`):** Fixed `Material.__init__` so `ndensity` and `ntargets` use `self.density` from `mat_params.json` rather than the hardcoded default `1.0` g/cm$^3$.
- **`C-07` (`materials.py`):** Removed the erroneous `self.iso` factor from `Material.ndensity` and `Material.ntargets`, fixing a $3\times$ underestimate on Si and compound-material errors.
- **`C-61` (`fluxes.py`):** Used `-np.expm1(-x)` and `float64` in `AxionFlux.propagate()` and `propagate_iso_vol_int()` to prevent precision loss and underflow for very long-lived ALPs.
- **`C-38` (`prod_xs.py`):** Added the missing $1/2$ photon polarization average and massive-ALP kinematics to `primakoff_sigma`, fixing a $2\times$ overestimate on `FluxPrimakoffIsotropic` and $>10\times$ errors near threshold.
- **`C-55` (`fluxes.py`):** Fixed `FluxBremIsotropic` crashes on default `positron_flux` and multi-row `is_monoenergetic=True`, and attenuated both binned `electron_flux` and `positron_flux` rows consistently.
- **`C-40` (`prod_xs.py`):** Restored a missing factor of 8 in `compton_sigma` (which drove massive-ALP cross sections negative) and fixed the threshold to $E_\gamma > m_a + m_a^2/(2m_e)$.
- **`C-46` (`det_xs.py`):** Removed a spurious cutoff in `icompton_sigma` that zeroed out `ElectronEventGenerator.compton` for $m_a > \sqrt{2}\,m_e$ below $E_a \approx m_a^2/(2m_e)$.
- **`C-42` (`prod_xs.py`, `fluxes.py`):** Fixed `resonance_sigma` (spin-0 factor $4\pi$ instead of spin-1 $12\pi$, $s = 2m_e(E_++m_e)$, threshold factor) and `resonance_peak` / `FluxResonanceIsotropic.resonance_peak()` (previously off by $8m_e^2/m_a^2$ for pseudoscalars and missing threshold/coupling factors for vectors).
- **`C-12` (`matrix_element.py`):** Restored the missing $-2 m_N^2 (m_a^2 - t)^2$ numerator term, added $e^2 = 4\pi\alpha$, and fixed the $4\times$ spin/polarization averaging prefactors in `M2Primakoff` and `M2InversePrimakoff`.
- **`C-30` (`cross_section_mc.py`):** Aligned `Scatter2to2MC.scatter_sim()` CM scattering angles with the boosted incoming particle axis $\hat{p}_1^{\,\text{cm}}$ instead of hardcoding $+\hat{z}$, fixing lab 4-vectors for off-axis beams.
- **`C-36` (`prod_xs.py`):** Fixed `free_primakoff_dsigma_dt` to use the forward-Primakoff flux/polarization denominator $8 t^2 (s - M^2)^2$ instead of inverse-Primakoff $4 t^2 \lambda(s, m_a^2, M^2)$ and restored the missing square on $(t - m_a^2)^2$.
- **`C-37` (`prod_xs.py`):** Fixed `PrimakoffSigmaFF` to use coherent `AtomicPlusNuclearFF` screening (replacing unscreened `helm_ff + atomic_ff`), exact CM $t_{\min,\max}$ limits with log-$|t|$ integration, threshold checks, and full compound-material species weighting.
- **`C-44` (`prod_xs.py`):** Removed the unphysical `theta_max` cutoff and fixed the squared `(1 + l)` factor in `brem_dsigma_dea_domega`, resolving a $>2500\times$ underestimate and matching `brem_dsigma_dea` in the complete-screening limit.
- **`C-15` (`matrix_element.py`):** Fixed 3-momentum dot products, missing `l1l2` in `m2_separated`, hardcoded `M_E` vs `self.ml`, and replaced broken `sub_elements` traces in `M2PairProduction` with exact spin-averaged 4D Dirac traces for ALP and SM Bethe-Heitler pair conversion.
- **`C-48` (`det_xs.py`):** Fixed the `coupling_product` `TypeError` crash, replaced the truncated $[10^{-15}, 10^{-5}]$ rad angular sampling and wrong MC volume in `pair_production_sigma` with full-$[0,\pi]$ importance sampling and compound-material weighting.
- **`C-39` (`prod_xs.py`, `fluxes.py`):** Added the missing $1/4$ initial $e^+e^-$ spin average, fixed the kinematic threshold to $(m_a^2 - 2m_e^2)/(2m_e)$, and enforced $|\cos\theta| \le 1$ bounds in `epem_to_alp_photon_dsigma_de` (resolving a $4\times$ overestimate in `FluxPairAnnihilationGamma`).
- **`C-35` (`cross_section_mc.py`, `generators.py`, `fluxes.py`):** Passed explicit parent mass `mp` to `Decay2Body` and parameterized `lorentz_boost` with cancellation-free $(\gamma, \gamma\vec{\beta})$, eliminating $+31\%$ energy errors at $\gamma = 10^8$ and `NaN` 4-vectors at $\gamma \ge 10^9$.
- **`C-49` (`photon_xs.py`):** Fixed `left=0.0, right=0.0` to `left=-np.inf, right=-np.inf` in `AbsCrossSection` and `PECrossSection` so out-of-range energies return `0.0` instead of $10^0 = 1.0\text{ cm}^2$.
- **`C-60` (`fluxes.py`):** Volume-integrated the solid-angle acceptance for `scatter_axion_weight` in `AxionFlux.propagate_iso_vol_int()` (fixing a $\sim 5000\times$ overestimate at default geometry) and replaced hardcoded `W_ee()` with `self.decay_width()` across the four electron-coupled `Flux*Isotropic` subclasses so `loop_decay=True` is honored.


# Classes and Methods

## Constants and Conventions

Global constants (SM parameters, unit conversions, etc.) are stored in `constants.py` and have the naming convention `GLOBAL_CONSTANT_NAME`

Unit conventions: All units in alplib are by default in
* MeV (mega-electronvolts)
* cm (centimeters)
* kg (kilograms)
* s (seconds)

unless specifically stated. Exceptions are for common unit convenions, for example densities given in g/cm^2 as we will see in the Materials class.

## The Material class
The `Material` class is a container for the physical constants and parameters pertaining to the materials used in experimental beam targets and detectors.
There are a number of material parameters stored in a JSON dictionary in `data/mat_params.json`, named according to the chemical name of the material, e.g. 'Ar' or 
'CsI'. One would initialize a detector or beam target, for instance, in the following way;
```
target_DUNE = Material('C')
det_DUNE = Material('Ar')
```
Further specifications for the volumes of the target/detector can also be specified for each instance that you may be interested in. The optional parameters
`fiducial_mass` (in kg)
```
det_DUNE = Material('Ar', fiducial_mass=50000)
```

All the material properties are set in `data/mat_params.json` with a JSON format for each entry; for example, in the case of cesium iodide we have
```
"CsI":
    {
      "iso": 2,
      "z": [55, 53],
      "n": [78, 74],
      "frac": [0.5, 0.5],
      "lattice_const": 4.503,
      "cell_volume": 22.82,
      "atomic_radius": [2.0, 2.0],
      "m": [123.8e3, 118.21e3],
      "density": 4.51,
      "er_min": 4.25e-3,
      "er_max":26e-3,
      "bg": 5e-3,
      "bg_un": 0.05
    },
```
You can extend `mat_params.json` with any material using this format.

## The AxionFlux super class
The class `fluxes.AxionFlux` is a super-class that can be inherited by any class that models a specific instance of a source of axion flux. It's most basic members are the `axion_energy` and `axion_flux` arrays, which together make a list of pairs of energies (in MeV) and event weights (in counts/second). Any class that inherits `AxionFlux` should populate `axion_energy` and `axion_flux` during its simulation routine - this flux class can then be passed to event generators (e.g. `fluxes.PhotonEventGenerator()`) to generate scattering or decay event weights at a detector module.

`AxionFlux` also has a default propagate method (which can be modified depending on the specific instance of the class inheriting `AxionFlux`) that looks at `AxionFlux.lifetime()` to propagate the flux weights to the detector. 



### Generators and Fluxes that inherit AxionFlux
There are several fluxes that inherit AxionFlux as a super class; for example, for isotropic fluxes we have `FluxPrimakoffIsotropic` (Primakoff ALP production from a photon flux in material), `FluxComptonIsotropic` (Compton ALP production from a photon flux in material), `FluxBremIsotropic` (ALP-bremsstrahlung from electron or positron fluxes in material), `FluxResonanceIsotropic` and `FluxPairAnnihilationIsotropic` (resonant and associated e+ e- annihilation into ALP production from a positron flux in material), `FluxNuclearIsotropic` (ALP production from nuclear decays), `FluxChargedMeson3BodyIsotropic` (ALP production from charged meson 3-body decay), and `FluxPi0Isotropic` (ALP production from pi0 decay at rest).

Each class will have its own initialization arguments in addition to those inherited from `AxionFlux`. For example, to simulate an ALP flux from Primakoff production of 100 MeV gammas in a tungsten target, we can use the following

```
wtarget = Material("W")

gammas = np.array([100.0, 1.0e12])  # 100 MeV, 1e12 photons / s

flux_p = FluxPrimakoffIsotropic(photon_flux=gammas, target=wtarget, det_dist=4.0, det_length=0.2,
                                det_area=0.04, axion_mass=0.1, axion_coupling=1e-5, n_samples=1000)

flux_p.simulate()  # simulate the production flux; flux_p.axion_flux is now populated with weights
flux_p.propagate()  # propagate gammas to detector, taking into account decays
```

One can then pass this simulated flux to an event generator class from `generators.py` to simulate the spectrum at the detector.

### Detection Classes and Event Rates
One can use ```PhotonEventGenerator``` and ```ElectronEventGenerator``` to simulate the detection channels of the ALPs in material.

For example, suppose we want to detect the ALPs we simulated in ```flux_p``` above. We may use

```
gen = PhotonEventGenerator(flux_p, Material("Ar"))
gen.decays(days_exposure=100, threshold=5.0)
```
This will calculate the weights for decays a -> gamma gamma coming from the flux per second into the detector in ```flux_p```, normalized to 100 days of exposure of a liquid argon detector with a threshold of 5 MeV. To access the individual weights per ALP in the flux, use
```
weights = gen.decay_weights
```
Alternatively, one can perform a 2-body decay monte carlo to obtain the Lorentz vectors of each decay photon, and the event-by-event weights, like so:
```
p41, p42, wgt = gen.simulate_decay_4vectors(days_exposure=100, n_samples=10000)

```
One can then use the methods in the ```LorentzVector()``` class to access the energies, angles, etc. of the outgoing 4-vectors. For example, we can create numpy arrays of the individual energies and polar angles like so,
```
energies1 = np.array([p4.energy() for p4 in p41])
energies2 = np.array([p4.energy() for p4 in p42])

angles1 = np.array([p4.theta() for p4 in p41])
angles2 = np.array([p4.theta() for p4 in p42])
```
where the +z axis points along the beam axis of the flux class.



## Production and Detection Cross Sections




## MatrixElement and Monte Carlo Methods
The super class `MatrixElement2` and its inheritors offers a way to embed any 2->2 scattering process 1 2 -> 3 4. One simply needs to input the masses `m1`, `m2`, `m3`, `m4`, and the `__call__` method will return the squared matrix element as a function of the Mandelstam variables `s` and `t`. Below we outline the monte carlo simulation algorithm for 2-to-2 scattering as an example;

![](/documentation/alplib_mc_notes1.png)

![](/documentation/alplib_mc_notes2.png)

As an example, in `generators.py` we call the class `Scatter2to2MC` from `cross_section_mc.py`. Generating samples should look like this;
```
test_ma = 0.1  # ALP mass in MeV
matAr = Material("Ar")  # Material class for Argon
test_Ea = 100.0  # test ALP energy in MeV

m2_invPrim = M2InversePrimakoff(ma=test_ma, mN=matAr.m[0], z=matAr.z[0])
mc = Scatter2to2MC(mtrx2=m2_invPrim,
                   p1=LorentzVector(test_Ea, 0.0, 0.0, np.sqrt(test_Ea**2 - test_ma**2)),
                   p2=LorentzVector(matAr.m[0], 0.0, 0.0, 0.0))

mc.scatter_sim()

cosines, dsdcos = mc.get_cosine_lab_weights()
e3, dsde = mc.get_e3_lab_weights()
```
where we have made use of the `LorentzVector` class.

## Decay Modes

## Crystal Scattering

# Examples

### (1) NA64 Flux from axion-bremsstrahlung

First we need the `FluxBremIsotropic` class from `alplib.fluxes`, and if we are interested in looking for visible energy events in a detector, we also need classes from `generators.py` like `ElectronEventGenerator`.

```
from alplib.fluxes import FluxBremIsotropic
from alplib.generators import ElectronEventGenerator
```

It is usually a good idea to define a set of constants for our setup, so I aggregate all the experimental parameters I want to assume for NA64 (and you may choose your own naming convention):

```
beam_energy = 1e5  # 100 GeV
eot = 2.84e11
days = 365
na64_dump = Material("W")
na64_ecal = Material("Pb")
ecal_length = 1.0  # meters
hcal_length = 6.5  # meters
hcal_area = 0.6*0.6  # 60cm across
ecal_dist = 43.3  # meters: beam d
ecal_area = 0.23  # ecal area in m^2; 43cm across
dump_length = 2.0  # meters
ecal_thresh = 1.0e3  # check
na64_e_flux = np.array([[beam_energy, eot/S_PER_DAY/days]])
det_am = na64_ecal.m[0] # mass of target atom in MeV
ecal_n = 100.0 * MEV_PER_KG / det_am
```

Now we can write a function to get the flux energies and weights with these inputs:

```
def get_flux(ma, g, use_loop=False):
    flux_brem = FluxBremIsotropic(na64_e_flux, target=na64_dump, det_dist=ecal_dist, det_length=ecal_length,
                                    det_area=ecal_area, target_length=dump_length, axion_mass=ma,
                                    axion_coupling=g, loop_decay=use_loop, is_isotropic=False, n_samples=10000)
    
    flux_brem.simulate()
    flux_brem.propagate()

    return np.array(flux_brem.axion_energy), np.array(flux_brem.axion_flux)
```
Here the `use_loop` option can account for the case where we want our ALP to include an effective coupling to photons through an electron loop. If we set `use_loop=True` this would permit decays to 2 photons for masses below twice the electron mass (albeit at 1-loop, this is relatively suppressed).

we can also write a `get_events()` function that takes care of propagating the flux to a detector:

```
def get_events(ma, g, use_loop=False):
    flux_brem = FluxBremIsotropic(na64_e_flux, target=na64_dump, det_dist=ecal_dist, det_length=ecal_length,
                                    det_area=ecal_area, target_length=dump_length, axion_mass=ma,
                                    axion_coupling=g, loop_decay=use_loop, is_isotropic=False, n_samples=10000)
    
    flux_brem.simulate()
    flux_brem.propagate()
    
    events_gen = ElectronEventGenerator(flux_brem, na64_ecal)
    events_gen.compton(ge=g, ma=ma, ntargets=ecal_n, days_exposure=days, threshold=ecal_thresh)
    events_gen.decays(days_exposure=days, threshold=ecal_thresh)
    return events_gen.axion_energy, events_gen.decay_weights + events_gen.scatter_weights
```

In both `get_events()` and `get_flux()` functions we are returning numpy arrays of the monte carlo energies and weights, which we can then pass into a histogram object like pyplot's `hist()`. For example,


```
ma = 0.5
g = 1e-5
energies, flux_wgts = get_flux(ma, g, use_loop=True)
plt.hist(1e-3*energies, weights=flux_wgts, histtype='step', bins=100, label="lives")
plt.xlabel(r"$E$ [GeV]")
plt.yscale('log')
plt.show()
```


# Acknowledgments

We thank **Darcy Newmark**, **Wei-Chih Huang**, **Pratyush Kumar Patel**, **Luke Chaplinsky**, **Scott Hertel**, **Ankur Verma**, and **Anirudh Chandra Shekar** for helpful discussions, usage feedback, and bug reports that helped improve `alplib`.
