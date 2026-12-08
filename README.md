# Mott–Hubbard Model Numerical Simulations

Self-contained Python numerical verifications and visualizations for the single-band Hubbard model at half-filling:

- Weak-coupling RPA spin susceptibility (3D simple cubic $\ln$ nesting divergence vs. 2D square $\ln^2$ van Hove enhancement) and Slater gap
- Two-site Hubbard model exact diagonalization vs. 2nd-order kinetic exchange ($-4t^2/U$)
- Gutzwiller variational approximation and Brinkman–Rice transition ($U_c/W = 32/(3\pi) \approx 3.40$)
- Real-frequency Dynamical Mean-Field Theory (DMFT) with Iterated Perturbation Theory (IPT) on the Bethe lattice (semicircular DOS):
  - Three-peak spectral function (coherence peak + lower/upper Hubbard bands) and coexistence at $U/W = 3$
  - Hysteresis loops ($U_{c1}(T), U_{c2}(T)$), finite-temperature $(U/W, k_B T/W)$ phase diagram with critical endpoint ($k_B T_c/W \approx 0.043$), and thermal melting of the coherence peak
  - Optical conductivity $\sigma(\omega)$ (Drude peak collapse, mid-infrared peak, and Mott optical gap)
  - Comparison of static Hartree–Fock vs. spin-polarized IPT in the antiferromagnetic channel
- 1D Hubbard ring exact diagonalization ($L=6$) vs. exact Lieb–Wu (1968) charge gap ($\Delta_c$ vs. $\Delta_s$, spin–charge separation)

## Scripts

| Script | Description | Generated Figures |
| :--- | :--- | :--- |
| `mott_hubbard_verify.py` | Weak-coupling RPA/Slater, 2-site ED, Gutzwiller/Brinkman–Rice, and DMFT-IPT spectral functions | `figures/sec14_2_weak_coupling.png`, `figures/sec14_3_two_site.png`, `figures/sec14_4_gutzwiller.png`, `figures/sec14_5_dmft_fig14_3.png` |
| `dmft_hysteresis.py` | Adiabatic upward/downward sweeps for DMFT-IPT spinodals $U_{c1}(T), U_{c2}(T)$ and $(U/W, k_B T/W)$ phase diagram | `figures/sec14_5_dmft_hysteresis_phase.png` |
| `extra_experiments.py` | AF-DMFT vs. static HF, Kubo optical conductivity $\sigma(\omega)$, and 1D Hubbard ED vs. Lieb–Wu Bethe ansatz | `figures/extra1_af_dmft_dome.png`, `figures/extra2_optical_conductivity.png`, `figures/extra3_1d_hubbard_lieb_wu.png` |
| `make_rbz_figure.py` | 2D real-space Néel sublattices ($A/B$) and folded Reduced Brillouin Zone (RBZ) schematic | `figures/sec14_2_rbz_slater.png` |
| `make_eq14_4_figure.py` | Contact 2-body scattering vertex and Normal vs. Umklapp processes on the 2D Fermi surface | `figures/sec14_1_eq14_4_scattering.png` |

## Usage

```bash
pip install -r requirements.txt
python3 mott_hubbard_verify.py
python3 dmft_hysteresis.py
python3 extra_experiments.py
python3 make_rbz_figure.py
python3 make_eq14_4_figure.py
```
