#!/usr/bin/env python3
"""
DMFT + IPT Hysteresis Curves (U_c1, U_c2) and Temperature Dependence (Phase Diagram)
for the Half-Filled Hubbard Model on the Bethe Lattice (Semicircular DOS, half-bandwidth W = 1).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def hilbert_semicircle(zeta, W=1.0):
    root = np.sqrt(zeta**2 - W**2)
    g1 = (2.0 / W**2) * (zeta - root)
    g2 = (2.0 / W**2) * (zeta + root)
    return np.where(np.imag(g1) < 0, g1, g2)


def solve_dmft_ipt(U, T, W=1.0, init="metal", Sigma2_init=None,
                   N=8192, w_max=12.0, eta=0.004, mix=0.3, max_iter=300, tol=5e-5):
    dw = 2.0 * w_max / N
    w = (np.arange(N) - N // 2) * dw
    x = np.clip(w / T, -500.0, 500.0)
    f_w = 1.0 / (np.exp(x) + 1.0)

    if Sigma2_init is not None:
        Sigma2 = Sigma2_init.copy()
    elif init == "metal":
        Sigma2 = np.zeros_like(w, dtype=np.complex128)
    elif init == "insulator":
        Sigma2 = (U**2 / 4.0) / (w + 1j * eta)
    else:
        raise ValueError("init must be 'metal' or 'insulator'")

    theta_t = np.zeros(N, dtype=np.float64)
    theta_t[0] = 0.5
    theta_t[1 : N // 2] = 1.0

    for it in range(max_iter):
        G_loc = hilbert_semicircle(w - Sigma2 + 1j * eta, W=W)
        G01 = 1.0 / (w + 1j * eta - 0.25 * (W**2) * G_loc)
        D_loc0 = np.maximum(-np.imag(G01) / np.pi, 0.0)
        norm0 = np.sum(D_loc0) * dw
        if norm0 > 0:
            D_loc0 /= norm0

        A_minus = D_loc0 * f_w
        A_plus = D_loc0 * (1.0 - f_w)
        Am_t = np.fft.fft(np.fft.ifftshift(A_minus)) * dw
        Ap_t = np.fft.fft(np.fft.ifftshift(A_plus)) * dw
        S_t = (U**2) * (np.conj(Am_t) * (Ap_t**2) + np.conj(Ap_t) * (Am_t**2))
        Sigma2_new = np.fft.fftshift(np.fft.ifft(-2.0 * np.pi * 1j * theta_t * S_t)) / dw
        # Project onto particle-hole symmetric subspace
        Sigma2_new[1:] = 0.5 * (Sigma2_new[1:] - np.conj(Sigma2_new[1:][::-1]))
        Sigma2_new[0] = 1j * np.imag(Sigma2_new[0])

        G_loc_new = hilbert_semicircle(w - Sigma2_new + 1j * eta, W=W)
        diff = np.max(np.abs(G_loc_new - G_loc))
        Sigma2 = (1.0 - mix) * Sigma2 + mix * Sigma2_new
        if diff < tol:
            break

    G_loc = hilbert_semicircle(w - Sigma2 + 1j * eta, W=W)
    D_w = -np.imag(G_loc) / np.pi
    mid = N // 2
    dos_mu = np.pi * W * D_w[mid]
    dReS = (np.real(Sigma2[mid + 1]) - np.real(Sigma2[mid - 1])) / (2.0 * dw)
    Z = 1.0 / (1.0 - dReS) if dReS < 0 else np.nan
    return w, D_w, Sigma2, dos_mu, Z


def sweep_hysteresis(T, U_grid):
    """Run adiabatic upward (metal->insulator) and downward (insulator->metal) sweeps."""
    dos_up = np.zeros_like(U_grid)
    Z_up = np.zeros_like(U_grid)
    S2 = None
    for i, U in enumerate(U_grid):
        _, _, S2, dos_mu, Z = solve_dmft_ipt(
            U, T, init="metal", Sigma2_init=S2, mix=0.28, max_iter=350, tol=5e-5
        )
        dos_up[i] = dos_mu
        Z_up[i] = Z

    dos_dn = np.zeros_like(U_grid)
    Z_dn = np.zeros_like(U_grid)
    S2 = None
    for i in range(len(U_grid) - 1, -1, -1):
        U = U_grid[i]
        _, _, S2, dos_mu, Z = solve_dmft_ipt(
            U, T, init="insulator", Sigma2_init=S2, mix=0.28, max_iter=350, tol=5e-5
        )
        dos_dn[i] = dos_mu
        Z_dn[i] = Z

    return dos_up, dos_dn, Z_up, Z_dn


def find_spinodals(U_grid, dos_up, dos_dn, threshold=0.5):
    """Identify U_c1 (downward insulator->metal jump) and U_c2 (upward metal->insulator jump)."""
    # Check if hysteresis exists (max |dos_up - dos_dn| > 0.25)
    if np.max(np.abs(dos_up - dos_dn)) < 0.25:
        return None, None
    # U_c2: last U on upward sweep with dos_up > threshold
    idx_m = np.where(dos_up > threshold)[0]
    Uc2 = 0.5 * (U_grid[idx_m[-1]] + U_grid[min(idx_m[-1] + 1, len(U_grid) - 1)]) if len(idx_m) > 0 else None
    # U_c1: first U on downward sweep (i.e. smallest U) with dos_dn < threshold
    idx_i = np.where(dos_dn < threshold)[0]
    Uc1 = 0.5 * (U_grid[idx_i[0]] + U_grid[max(idx_i[0] - 1, 0)]) if len(idx_i) > 0 else None
    return Uc1, Uc2


def main():
    print("=" * 72)
    print("DMFT + IPT Hysteresis Sweeps & (U/W, k_B T/W) Phase Diagram")
    print("=" * 72)

    U_grid = np.linspace(2.2, 3.6, 57)  # step = 0.025
    T_list = [0.008, 0.010, 0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050, 0.060, 0.070]

    hyst_data = {}
    phase_T, phase_Uc1, phase_Uc2 = [], [], []

    for T in T_list:
        dos_up, dos_dn, Z_up, Z_dn = sweep_hysteresis(T, U_grid)
        Uc1, Uc2 = find_spinodals(U_grid, dos_up, dos_dn)
        hyst_data[T] = (dos_up, dos_dn, Z_up, Z_dn)
        if Uc1 is not None and Uc2 is not None and Uc2 > Uc1:
            phase_T.append(T)
            phase_Uc1.append(Uc1)
            phase_Uc2.append(Uc2)
            print(f"  k_B T/W = {T:.3f}: U_c1/W = {Uc1:.3f}, U_c2/W = {Uc2:.3f}, width = {Uc2 - Uc1:.3f}")
        else:
            print(f"  k_B T/W = {T:.3f}: No hysteresis (supercritical crossover)")

    # Thermal evolution of DOS at fixed U/W = 2.90 (inside coexistence / near first-order line)
    U_fix = 2.90
    T_dos_list = [0.010, 0.025, 0.040, 0.060, 0.090]
    thermal_dos = {}
    S2_prev = None
    print(f"\nThermal evolution of metallic branch at fixed U/W = {U_fix:.2f}:")
    for T in T_dos_list:
        w, D_w, S2_prev, dos_mu, Z = solve_dmft_ipt(
            U_fix, T, init="metal", Sigma2_init=S2_prev, mix=0.25, max_iter=400, tol=5e-5
        )
        thermal_dos[T] = (w, D_w)
        print(f"  k_B T/W = {T:.3f}: pi*W*D(mu) = {dos_mu:.4f}")

    # Create 3-panel publication figure
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4))

    # Panel 1: Hysteresis loops at T = 0.01, 0.03, 0.06
    ax = axes[0]
    for T_sel, col, lbl in [(0.010, "C0", r"$k_B T/W = 0.01$"),
                            (0.030, "C1", r"$k_B T/W = 0.03$"),
                            (0.060, "C2", r"$k_B T/W = 0.06$ ($> T_c$)")]:
        du, dd, _, _ = hyst_data[T_sel]
        ax.plot(U_grid, du, "-", color=col, lw=2.0, label=lbl + r" ($\uparrow$)")
        ax.plot(U_grid, dd, "--", color=col, lw=1.6, alpha=0.85)
    # Mark U_c1, U_c2 for T=0.01
    idx_01 = phase_T.index(0.010)
    ax.axvline(phase_Uc1[idx_01], color="C0", ls=":", lw=1.0, alpha=0.7)
    ax.axvline(phase_Uc2[idx_01], color="C0", ls=":", lw=1.0, alpha=0.7)
    ax.text(phase_Uc1[idx_01] - 0.02, 1.05, r"$U_{c1}$", color="C0", ha="right", fontsize=9.5)
    ax.text(phase_Uc2[idx_01] + 0.02, 1.05, r"$U_{c2}$", color="C0", ha="left", fontsize=9.5)
    ax.set_xlim(2.2, 3.6)
    ax.set_ylim(-0.05, 2.2)
    ax.set_xlabel(r"$U / W$", fontsize=11)
    ax.set_ylabel(r"$\pi W D(\mu)$", fontsize=11)
    ax.set_title("Hysteresis Loops (Solid: up, Dashed: down)", fontsize=10.5)
    ax.legend(fontsize=8.2, loc="lower left")
    ax.grid(True, alpha=0.3)

    # Panel 2: (U/W, k_B T/W) Phase diagram with coexistence dome
    ax = axes[1]
    pT = np.array(phase_T)
    pU1 = np.array(phase_Uc1)
    pU2 = np.array(phase_Uc2)
    ax.plot(pU1, pT, "b-o", ms=4.5, lw=2.0, label=r"$U_{c1}(T)$ (insulator $\to$ metal)")
    ax.plot(pU2, pT, "r-s", ms=4.5, lw=2.0, label=r"$U_{c2}(T)$ (metal $\to$ insulator)")
    ax.fill_betweenx(pT, pU1, pU2, color="gold", alpha=0.30, label="Coexistence (Hysteresis)")
    # Estimate critical endpoint slightly above last coexistence T
    U_cep = 0.5 * (pU1[-1] + pU2[-1])
    T_cep = pT[-1] + 0.0025
    ax.plot(U_cep, T_cep, "k*", ms=10, zorder=5, label=rf"Critical endpoint ($T_c/W \approx {T_cep:.3f}$)")
    ax.plot(3.37, 0.0, "rv", ms=7, clip_on=False, label=r"$T\to 0$ limit $U_c/W \approx 3.37$")
    ax.text(2.35, 0.032, "Paramagnetic\nMetal", fontsize=9.5, ha="center", color="navy")
    ax.text(3.38, 0.032, "Paramagnetic\nMott Insulator", fontsize=9.5, ha="center", color="darkred")
    ax.set_xlim(2.2, 3.6)
    ax.set_ylim(0.0, 0.068)
    ax.set_xlabel(r"$U / W$", fontsize=11)
    ax.set_ylabel(r"$k_B T / W$", fontsize=11)
    ax.set_title("DMFT (IPT) Phase Diagram & Spinodals", fontsize=10.5)
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Panel 3: Thermal destruction of coherence peak at fixed U/W = 2.90
    ax = axes[2]
    colors = ["C0", "C1", "C2", "C3", "C4"]
    for T_val, col in zip(T_dos_list, colors):
        w, D_w = thermal_dos[T_val]
        mask = (w >= -3.5) & (w <= 3.5)
        ax.plot(w[mask], np.pi * D_w[mask], color=col, lw=1.6, label=rf"$k_B T/W = {T_val:.3f}$")
    ax.set_xlim(-3.5, 3.5)
    ax.set_ylim(0.0, 2.2)
    ax.set_xlabel(r"$(\epsilon - \mu) / W$", fontsize=11)
    ax.set_ylabel(r"$\pi W D(\epsilon)$", fontsize=11)
    ax.set_title(rf"Thermal Melting of Coherence Peak ($U/W = {U_fix:.2f}$)", fontsize=10.5)
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "sec14_5_dmft_hysteresis_phase.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
