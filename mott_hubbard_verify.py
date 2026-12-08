#!/usr/bin/env python3
"""
Numerical Verification & Visualization for Mott-Hubbard Insulators (Chapter 14, pp. 301-325)
  1. Section 14.2: Lindhard spin susceptibility (3D SC & 2D square), nesting log-divergence,
                   Slater folded bands, and weak- vs. strong-coupling T_N dome
  2. Section 14.3: 2-site Hubbard model exact diagonalization vs. 2nd-order kinetic exchange (-4t^2/U)
  3. Section 14.4: Gutzwiller variational method & Brinkman-Rice transition (semicircular DOS)
  4. Section 14.5: DMFT with Iterated Perturbation Theory (IPT) reproducing Fig. 14.3
                   (k_B T / W = 1e-2, U/W = 0, 1, 2, 2.5, 3 [metal & insulator], 4)
"""

import os
import numpy as np
from scipy.integrate import quad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# 0. Section 14.2: Lindhard Function, Nesting Log-Divergence & Slater Gap
# =============================================================================
def verify_weak_coupling():
    print("=" * 72)
    print("[14.2] Weak-Coupling RPA: Lindhard Function, Nesting & Slater Gap")
    print("=" * 72)
    # 3D simple cubic lattice: eps_k = -2t (cos kx + cos ky + cos kz), half-bandwidth W = 6t
    # Use semicircular DOS & exact 3D SC DOS (via 3D k-grid) to check Pi(Q, T) = chi_s^(0)(Q,T)/(2 mu_B^2)
    # At half-filling with perfect nesting eps_{k+Q} = -eps_k:
    #   Pi(Q, T) = (1/N_s) sum_k tanh(eps_k / (2 k_B T)) / (2 eps_k)
    t = 1.0
    W_3d = 6.0 * t
    # 3D k-grid (exploit symmetry: kx, ky, kz in [0, pi], 80^3 grid)
    Nk3 = 64
    k1d = (np.arange(Nk3) + 0.5) * np.pi / Nk3
    kx, ky, kz = np.meshgrid(k1d, k1d, k1d, indexing="ij")
    eps_3d = -2.0 * t * (np.cos(kx) + np.cos(ky) + np.cos(kz))
    eps_3d_flat = eps_3d.ravel()

    # 2D square lattice: eps_k = -2t (cos kx + cos ky), half-bandwidth W = 4t
    Nk2 = 256
    k2d = (np.arange(Nk2) + 0.5) * np.pi / Nk2
    kx2, ky2 = np.meshgrid(k2d, k2d, indexing="ij")
    eps_2d_flat = (-2.0 * t * (np.cos(kx2) + np.cos(ky2))).ravel()

    # Exact 3D SC DOS at eps=0: D_3D(0) ~ 0.14266 / t (Watson integral: ~0.8559 / (6t))
    # Let's compute Pi(Q, T) over temperatures T/t from 0.01 to 2.0
    T_vals = np.logspace(-2.0, 0.3, 35)
    Pi_3d = []
    Pi_2d = []
    for T in T_vals:
        # Handle eps ~ 0 safely via np.where
        x3 = eps_3d_flat / (2.0 * T)
        term3 = np.where(np.abs(eps_3d_flat) < 1e-12, 1.0 / (4.0 * T), np.tanh(x3) / (2.0 * eps_3d_flat))
        Pi_3d.append(np.mean(term3))

        x2 = eps_2d_flat / (2.0 * T)
        term2 = np.where(np.abs(eps_2d_flat) < 1e-12, 1.0 / (4.0 * T), np.tanh(x2) / (2.0 * eps_2d_flat))
        Pi_2d.append(np.mean(term2))

    Pi_3d = np.array(Pi_3d)
    Pi_2d = np.array(Pi_2d)

    # Fit 3D slope vs ln(W_3d / T) in low-T region (0.03 <= T <= 0.3)
    log_invT = np.log(W_3d / T_vals)
    fit_mask = (T_vals >= 0.04) & (T_vals <= 0.35)
    slope_3d, intercept_3d = np.polyfit(log_invT[fit_mask], Pi_3d[fit_mask], 1)
    # Exact 3D SC D(0) = 0.14266 / t
    print(f"3D SC fitted slope dPi/dln(W/T) = {slope_3d:.5f} / t  (exact D_3D(0) ~ 0.14266 / t)")
    print(f"At T/t = 0.05: Pi_3D(Q,T) = {Pi_3d[np.argmin(np.abs(T_vals-0.05))]:.4f}/t, Pi_2D(Q,T) = {Pi_2d[np.argmin(np.abs(T_vals-0.05))]:.4f}/t")

    # Plot 1: Nesting divergence (3D log vs 2D log^2) & Slater folded bands (1D/2D cut)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    ax = axes[0]
    ax.plot(log_invT, Pi_3d, "bo-", ms=3.5, lw=1.6, label=r"3D Simple Cubic $\Pi(\mathbf{Q}, T)$ (linear in $\ln(W/T)$)")
    ax.plot(log_invT, slope_3d * log_invT + intercept_3d, "b--", lw=1.2,
            label=rf"3D fit: slope $\approx {slope_3d:.3f}/t \approx D_{{3\mathrm{{D}}}}(0)$")
    ax.plot(log_invT, Pi_2d, "rs-", ms=3.5, lw=1.6, label=r"2D Square $\Pi(\mathbf{Q}, T)$ (faster: $\ln^2$ from vHS)")
    ax.set_xlabel(r"$\ln(W_{3\mathrm{D}} / k_B T)$", fontsize=11)
    ax.set_ylabel(r"$\Pi(\mathbf{Q}, T) \cdot t = [\chi_s^{(0)}(\mathbf{Q}, T)/(2\mu_B^2)]\,t$", fontsize=10.5)
    ax.set_title("Nesting Divergence of Bare Spin Susceptibility", fontsize=11)
    ax.legend(fontsize=8.2, loc="upper left")
    ax.grid(True, alpha=0.3)

    # Panel 2: Slater gap in folded BZ along (0,0) -> (pi,pi) cut in 2D (or (0,0,0)->(pi,pi,pi) in 3D)
    ax = axes[1]
    k_path = np.linspace(0.0, np.pi, 300)
    eps_k = -4.0 * t * np.cos(k_path)  # 2D diagonal (k,k): eps = -2t(cos k + cos k) = -4t cos k
    eps_kQ = -eps_k
    Delta = 1.2 * t
    E_minus = -np.sqrt(eps_k**2 + Delta**2)
    E_plus = +np.sqrt(eps_k**2 + Delta**2)

    ax.plot(k_path / np.pi, eps_k, "k:", lw=1.3, label=r"Unfolded $\varepsilon_{\mathbf{k}}$ ($U=0$)")
    ax.plot(k_path / np.pi, eps_kQ, color="gray", ls="--", lw=1.2, label=r"Folded $\varepsilon_{\mathbf{k}+\mathbf{Q}} = -\varepsilon_{\mathbf{k}}$")
    ax.plot(k_path / np.pi, E_minus, "b-", lw=2.2, label=r"Slater lower band $E_{\mathbf{k},-}$ (filled)")
    ax.plot(k_path / np.pi, E_plus, "r-", lw=2.2, label=r"Slater upper band $E_{\mathbf{k},+}$ (empty)")
    ax.axvline(0.5, color="k", ls="-.", lw=0.9, alpha=0.6)
    ax.annotate("", xy=(0.5, Delta), xytext=(0.5, -Delta),
                arrowprops=dict(arrowstyle="<->", color="darkgreen", lw=1.8))
    ax.text(0.52, 0.0, r"$2\Delta = U|m|$", color="darkgreen", fontsize=10, va="center")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-4.6, 4.6)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels([r"$(0,0)$", r"$(\pi/2,\pi/2)$ [RBZ edge]", r"$(\pi,\pi)$"])
    ax.set_ylabel(r"Energy / $t$", fontsize=11)
    ax.set_title(r"Slater Mechanism: Band Folding & Gap ($\Delta = 1.2t$)", fontsize=11)
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "sec14_2_weak_coupling.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {out_path}\n")


# =============================================================================
# 1. Section 14.3: 2-site Hubbard model exact diagonalization vs. -4t^2/U
# =============================================================================
def verify_two_site():
    print("=" * 72)
    print("[14.3] Two-Site Hubbard Model: Exact Diagonalization vs. Kinetic Exchange")
    print("=" * 72)
    t = 1.0
    U_vals = np.linspace(0.01, 16.0, 400)
    E_exact, E_pert2, E_pert4, g_exact, d_exact = [], [], [], [], []

    for U in U_vals:
        H = np.array([
            [0.0, 0.0, -t, -t],
            [0.0, 0.0, -t, -t],
            [-t,  -t,   U, 0.0],
            [-t,  -t, 0.0,  U],
        ])
        evals, evecs = np.linalg.eigh(H)
        E_exact.append(evals[0])
        E_pert2.append(-4.0 * t**2 / U)
        E_pert4.append(-4.0 * t**2 / U + 16.0 * t**4 / U**3)
        v0 = evecs[:, 0]
        g_exact.append(abs(v0[2]) / abs(v0[0]))
        d_exact.append(0.5 * (abs(v0[2])**2 + abs(v0[3])**2))

    E_exact = np.array(E_exact)
    E_pert2 = np.array(E_pert2)
    E_pert4 = np.array(E_pert4)
    g_exact = np.array(g_exact)
    d_exact = np.array(d_exact)

    g_analytic = (np.sqrt(U_vals**2 + 16 * t**2) - U_vals) / (4 * t)
    E_analytic = -2 * t * g_analytic
    print(f"Max |E_exact - (-2tg)|          = {np.max(np.abs(E_exact - E_analytic)):.3e}")
    print(f"Max |g_exact - g_analytic|      = {np.max(np.abs(g_exact - g_analytic)):.3e}")
    for U_chk in [2.0, 4.0, 8.0, 12.0]:
        idx = np.argmin(np.abs(U_vals - U_chk))
        u = U_vals[idx]
        rel_err = abs(E_exact[idx] - E_pert2[idx]) / abs(E_exact[idx]) * 100
        print(f"  U/t = {u:5.2f}: E_S = {E_exact[idx]:9.5f}, -4t^2/U = {E_pert2[idx]:9.5f} (rel err {rel_err:5.2f}%), g = {g_exact[idx]:.4f}, d = {d_exact[idx]:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    ax.plot(U_vals, E_exact, "b-", lw=2.2, label=r"Exact $E_S = (U - \sqrt{U^2+16t^2})/2$")
    mask = U_vals >= 2.2
    ax.plot(U_vals[mask], E_pert2[mask], "r--", lw=1.8, label=r"2nd-order kinetic exchange $-4t^2/U$")
    mask4 = U_vals >= 3.2
    ax.plot(U_vals[mask4], E_pert4[mask4], "g:", lw=1.8, label=r"4th-order $-4t^2/U + 16t^4/U^3$")
    ax.axhline(0.0, color="k", lw=0.9, ls="-.", label=r"Triplet $E_T = 0$")
    ax.set_xlim(0, 16)
    ax.set_ylim(-2.2, 0.25)
    ax.set_xlabel(r"$U / t$", fontsize=11)
    ax.set_ylabel(r"Energy / $t$", fontsize=11)
    ax.set_title("Two-Site Hubbard Model: Singlet vs. Perturbation", fontsize=11)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(U_vals, g_exact, "b-", lw=2.2, label=r"Gutzwiller parameter $g = (\sqrt{U^2+16t^2}-U)/(4t)$")
    ax.plot(U_vals[mask], 2.0 * t / U_vals[mask], "r--", lw=1.5, label=r"Strong-coupling asymptote $2t/U$")
    ax.plot(U_vals, d_exact, "m-", lw=2.0, label=r"Double occupancy per site $d = g^2/[2(1+g^2)]$")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(r"$U / t$", fontsize=11)
    ax.set_ylabel("Dimensionless value", fontsize=11)
    ax.set_title("Two-Site Variational Parameter g & Double Occupancy d", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "sec14_3_two_site.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {out_path}\n")


# =============================================================================
# 2. Section 14.4: Gutzwiller Variational Method & Brinkman-Rice Transition
# =============================================================================
def verify_gutzwiller():
    print("=" * 72)
    print("[14.4] Gutzwiller Variational Method & Brinkman-Rice Transition")
    print("=" * 72)
    W = 1.0
    D0 = lambda e: (2.0 / (np.pi * W)) * np.sqrt(max(0.0, 1.0 - (e / W)**2))
    norm, _ = quad(D0, -W, W)
    eps0_num, _ = quad(lambda e: 2.0 * e * D0(e), -W, 0.0)
    eps0_exact = -4.0 * W / (3.0 * np.pi)
    Uc_exact = 8.0 * abs(eps0_exact)
    print(f"DOS normalization int D^(0)(e) de = {norm:.10f}")
    print(f"eps0 / W (numerical)              = {eps0_num:.10f}")
    print(f"eps0 / W (-4 / 3pi)               = {eps0_exact:.10f}")
    print(f"Uc / W   (32 / 3pi)               = {Uc_exact:.10f}")

    d_grid = np.linspace(0.0, 0.30, 300)
    q_of_d = lambda d: 8.0 * d * (1.0 - 2.0 * d)
    E_of_d = lambda d, U: q_of_d(d) * eps0_exact + U * d

    U_grid = np.linspace(0.0, 4.5, 450)
    d_star = np.where(U_grid <= Uc_exact, 0.25 * (1.0 - U_grid / Uc_exact), 0.0)
    q_star = np.where(U_grid <= Uc_exact, 1.0 - (U_grid / Uc_exact)**2, 0.0)
    E_star = np.where(U_grid <= Uc_exact, eps0_exact * (1.0 - U_grid / Uc_exact)**2, 0.0)
    dE_dU = np.gradient(E_star, U_grid)
    d2E_dU2 = np.gradient(dE_dU, U_grid)
    idx_left = np.argmin(np.abs(U_grid - (Uc_exact - 0.1)))
    idx_right = np.argmin(np.abs(U_grid - (Uc_exact + 0.1)))
    print(f"dE/dU just below Uc = {dE_dU[idx_left]:.5f} (analytic d = {d_star[idx_left]:.5f}), just above Uc = {dE_dU[idx_right]:.5f}")
    print(f"d2E/dU2 just below Uc = {d2E_dU2[idx_left]:.5f} (analytic -1/(4 Uc) = {-1/(4*Uc_exact):.5f}), just above Uc = {d2E_dU2[idx_right]:.5f}")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    ax = axes[0]
    for U_val, col in [(0.0, "C0"), (1.0, "C1"), (2.0, "C2"), (Uc_exact, "C3"), (4.2, "C4")]:
        lbl = f"U/W = {U_val:.2f}" + (" (Uc)" if abs(U_val - Uc_exact) < 1e-6 else "")
        vals = E_of_d(d_grid, U_val)
        ax.plot(d_grid, vals, color=col, lw=1.8, label=lbl)
        d_opt = 0.25 * (1.0 - U_val / Uc_exact) if U_val <= Uc_exact else 0.0
        ax.plot(d_opt, E_of_d(d_opt, U_val), "o", color=col, ms=6)
    ax.axhline(0, color="k", lw=0.7, ls=":")
    ax.set_xlim(0, 0.30)
    ax.set_ylim(-0.48, 0.45)
    ax.set_xlabel("Double occupancy $d$", fontsize=11)
    ax.set_ylabel(r"Variational energy $E_G / (N_s W)$", fontsize=11)
    ax.set_title("Gutzwiller Variational Energy Landscape", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.plot(U_grid, q_star, "b-", lw=2.2, label=r"$q = Z = 1 - (U/U_c)^2$")
    ax.plot(U_grid, 4.0 * d_star, "g--", lw=2.0, label=r"$4d = 1 - U/U_c$")
    m_ratio = np.where(U_grid < Uc_exact * 0.96, 1.0 / np.maximum(q_star, 1e-6), np.nan)
    ax.plot(U_grid, m_ratio / 10.0, "r-.", lw=1.8, label=r"$(m^*/m) / 10$ (diverges at $U_c$)")
    ax.axvline(Uc_exact, color="k", ls=":", lw=1.2, label=rf"$U_c/W = 32/(3\pi) \approx {Uc_exact:.2f}$")
    ax.set_xlim(0, 4.5)
    ax.set_ylim(0, 1.25)
    ax.set_xlabel(r"$U / W$", fontsize=11)
    ax.set_ylabel("Dimensionless value", fontsize=11)
    ax.set_title("Brinkman-Rice Transition (Gutzwiller Approximation)", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "sec14_4_gutzwiller.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {out_path}\n")


# =============================================================================
# 3. Section 14.5: DMFT with Iterated Perturbation Theory (IPT) — Fig. 14.3
# =============================================================================
def hilbert_semicircle(zeta, W=1.0):
    """Exact Hilbert transform for semicircular DOS D^(0)(e) = (2/(pi W)) sqrt(1-(e/W)^2)."""
    root = np.sqrt(zeta**2 - W**2)
    g1 = (2.0 / W**2) * (zeta - root)
    g2 = (2.0 / W**2) * (zeta + root)
    return np.where(np.imag(g1) < 0, g1, g2)


def solve_dmft_ipt(U, T=0.01, W=1.0, init="metal", Sigma2_init=None, N=16384, w_max=16.0,
                   eta=0.004, mix=0.25, max_iter=500, tol=1e-6):
    """
    Real-frequency DMFT + IPT solver at half-filling (mu = U/2, particle-hole symmetric).
    Uses the exact Bethe-lattice self-consistency identity (algebraically equivalent to
    Eqs. (14.74) + (14.85) for the semicircular DOS):
        (G_loc^(0+1)(w))^{-1} = w + i*eta - (W^2 / 4) * G_loc(w)
    which avoids 0/0 cancellation inside the Mott gap!
    """
    dw = 2.0 * w_max / N
    w = (np.arange(N) - N // 2) * dw
    x = np.clip(w / T, -500.0, 500.0)
    f_w = 1.0 / (np.exp(x) + 1.0)

    if Sigma2_init is not None:
        Sigma2 = Sigma2_init.copy()
    elif init == "metal":
        Sigma2 = np.zeros_like(w, dtype=np.complex128)
    elif init == "insulator":
        # Atomic-limit seed: Sigma^(2)(w) = (U^2 / 4) / (w + i*eta)
        Sigma2 = (U**2 / 4.0) / (w + 1j * eta)
    else:
        raise ValueError("init must be 'metal' or 'insulator'")

    theta_t = np.zeros(N, dtype=np.float64)
    theta_t[0] = 0.5
    theta_t[1 : N // 2] = 1.0

    for it in range(max_iter):
        # Step (1): Lattice Hilbert transform Eq. (14.74)
        G_loc = hilbert_semicircle(w - Sigma2 + 1j * eta, W=W)

        # Step (2): Weiss Green's function Eq. (14.85) via exact Bethe identity
        #   G_loc^(0+1)(w) = [ w + i*eta - (W^2/4) * G_loc(w) ]^{-1}
        G01 = 1.0 / (w + 1j * eta - 0.25 * (W**2) * G_loc)

        # Step (3): Bath spectral function Eq. (14.84)
        D_loc0 = np.maximum(-np.imag(G01) / np.pi, 0.0)
        norm0 = np.sum(D_loc0) * dw
        if norm0 > 0:
            D_loc0 /= norm0

        # Step (4): 2nd-order self-energy Eq. (14.83) via FFT
        A_minus = D_loc0 * f_w
        A_plus = D_loc0 * (1.0 - f_w)
        Am_t = np.fft.fft(np.fft.ifftshift(A_minus)) * dw
        Ap_t = np.fft.fft(np.fft.ifftshift(A_plus)) * dw
        S_t = (U**2) * (np.conj(Am_t) * (Ap_t**2) + np.conj(Ap_t) * (Am_t**2))
        Sigma2_new = np.fft.fftshift(np.fft.ifft(-2.0 * np.pi * 1j * theta_t * S_t)) / dw
        # Enforce particle-hole symmetry Sigma^(2)(w) = -(Sigma^(2)(-w))^* (p.323)
        # to suppress floating-point drift near U_c2
        Sigma2_new[1:] = 0.5 * (Sigma2_new[1:] - np.conj(Sigma2_new[1:][::-1]))
        Sigma2_new[0] = 1j * np.imag(Sigma2_new[0])

        # Check convergence on G_loc (more stable than Sigma2 near insulating pole at w=0)
        G_loc_new = hilbert_semicircle(w - Sigma2_new + 1j * eta, W=W)
        diff = np.max(np.abs(G_loc_new - G_loc))
        Sigma2 = (1.0 - mix) * Sigma2 + mix * Sigma2_new
        if diff < tol:
            break

    G_loc = hilbert_semicircle(w - Sigma2 + 1j * eta, W=W)
    D_w = -np.imag(G_loc) / np.pi
    return w, D_w, Sigma2, G_loc, it + 1, diff


def verify_dmft_ipt():
    print("=" * 72)
    print("[14.5] DMFT + IPT (Semicircular DOS, k_B T / W = 1e-2) — Fig. 14.3")
    print("=" * 72)

    T = 0.01
    U_list = [0.0, 1.0, 2.0, 2.5, 3.0, 4.0]
    results_metal = {}
    results_ins = {}

    for U in U_list:
        if U == 0.0:
            w, D_w, S2, Gloc, n_it, diff = solve_dmft_ipt(0.0, T=T, init="metal", max_iter=5)
            results_metal[U] = (w, D_w, S2)
            print(f"  U/W = {U:3.1f} (metal)    : it={n_it:3d}, diff={diff:.2e}, pi*W*D(mu) = {np.pi*D_w[len(w)//2]:.4f}")
        elif U == 3.0:
            # Adiabatic continuation from U=2.5 -> 2.8 -> 3.0 to stay on the metallic branch
            _, _, S2_28, _, _, _ = solve_dmft_ipt(2.8, T=T, Sigma2_init=results_metal[2.5][2], mix=0.2, max_iter=400)
            w, Dm, S2m, _, itm, diffm = solve_dmft_ipt(U, T=T, Sigma2_init=S2_28, mix=0.2, max_iter=500)
            _, Di, S2i, _, iti, diffi = solve_dmft_ipt(U, T=T, init="insulator", mix=0.25, max_iter=500)
            results_metal[U] = (w, Dm, S2m)
            results_ins[U] = (w, Di, S2i)
            print(f"  U/W = {U:3.1f} (metal)    : it={itm:3d}, diff={diffm:.2e}, pi*W*D(mu) = {np.pi*Dm[len(w)//2]:.4f}")
            print(f"  U/W = {U:3.1f} (insulator): it={iti:3d}, diff={diffi:.2e}, pi*W*D(mu) = {np.pi*Di[len(w)//2]:.4f}")
        elif U == 4.0:
            w, Di, S2i, _, iti, diffi = solve_dmft_ipt(U, T=T, init="insulator", mix=0.3, max_iter=500)
            results_metal[U] = (w, Di, S2i)
            print(f"  U/W = {U:3.1f} (insulator): it={iti:3d}, diff={diffi:.2e}, pi*W*D(mu) = {np.pi*Di[len(w)//2]:.4f}")
        else:
            w, Dm, S2m, _, itm, diffm = solve_dmft_ipt(U, T=T, init="metal", mix=0.3, max_iter=500)
            results_metal[U] = (w, Dm, S2m)
            print(f"  U/W = {U:3.1f} (metal)    : it={itm:3d}, diff={diffm:.2e}, pi*W*D(mu) = {np.pi*Dm[len(w)//2]:.4f}")

    # Quasiparticle weight Z and particle-hole symmetry check
    print("\nQuasiparticle weight Z from d(Re Sigma)/dw|_{w=0} vs. Gutzwiller Z = 1 - (U/Uc)^2:")
    Uc_G = 32.0 / (3.0 * np.pi)
    for U in [0.0, 1.0, 2.0, 2.5, 3.0]:
        w, D_w, S2 = results_metal[U]
        mid = len(w) // 2
        dw = w[1] - w[0]
        dReS = (np.real(S2[mid + 1]) - np.real(S2[mid - 1])) / (2 * dw)
        Z_dmft = 1.0 / (1.0 - dReS)
        Z_gutz = 1.0 - (U / Uc_G)**2
        ph_err = np.max(np.abs(D_w[1:] - D_w[1:][::-1]))
        print(f"  U/W = {U:3.1f}: Z_DMFT(IPT) = {Z_dmft:.4f}, Z_Gutzwiller = {Z_gutz:.4f}, max|D(w)-D(-w)| = {ph_err:.2e}")

    # Reproduce Fig. 14.3
    fig, axes = plt.subplots(len(U_list), 1, figsize=(5.8, 8.2), sharex=True)
    for idx, U in enumerate(U_list):
        ax = axes[idx]
        w, D_w, _ = results_metal[U]
        mask = (w >= -4.0) & (w <= 4.0)
        ax.plot(w[mask], np.pi * D_w[mask], "k-", lw=1.4, label="Metallic" if U == 3.0 else None)
        if U in results_ins:
            wi, Di, _ = results_ins[U]
            ax.plot(wi[mask], np.pi * Di[mask], "r--", lw=1.3, label="Insulating")
            ax.legend(fontsize=8, loc="upper left", frameon=False)
        ax.set_xlim(-4.0, 4.0)
        ax.set_ylim(0.0, 2.35)
        ax.set_yticks([0, 1, 2])
        ax.text(3.7, 1.65, f"$U/W = {U:g}$", ha="right", va="top", fontsize=9.5)
        ax.grid(True, alpha=0.25)
        if idx == len(U_list) // 2:
            ax.set_ylabel(r"$\pi W D(\epsilon)$", fontsize=11)
    axes[-1].set_xlabel(r"$(\epsilon - \mu) / W$", fontsize=11)
    axes[0].set_title(r"Reproduction of Fig. 14.3: DMFT (IPT), $k_B T / W = 10^{-2}$", fontsize=11)
    fig.subplots_adjust(hspace=0.08)
    out_path = os.path.join(OUT_DIR, "sec14_5_dmft_fig14_3.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}\n")


if __name__ == "__main__":
    verify_weak_coupling()
    verify_two_site()
    verify_gutzwiller()
    verify_dmft_ipt()
