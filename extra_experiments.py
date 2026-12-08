#!/usr/bin/env python3
"""
Three Bonus Numerical Experiments Extending Chapter 14 (Not yet added to PDF):
  1. Static Hartree-Fock vs. AF-DMFT (IPT) on the Bethe lattice:
     Seeing the Slater -> Mott-Heisenberg Neel temperature dome T_N(U/W)!
  2. DMFT (IPT) Optical Conductivity sigma(w) across the Mott transition:
     Drude peak collapse, mid-infrared (Hubbard <-> quasiparticle) peak, and Mott optical gap!
  3. 1D Hubbard Ring Exact Diagonalization (L=6) vs. Exact Lieb-Wu (1968) Bethe Ansatz:
     Spin-charge separation (Delta_c ~ U vs. Delta_s ~ J_H -> 0) and U_c = 0^+ in 1D!
"""

import os
from itertools import combinations
import numpy as np
from scipy.integrate import quad
from scipy.special import jv
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import eigsh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# Helper: Semicircular Hilbert transform & Paramagnetic DMFT-IPT
# =============================================================================
def hilbert_semicircle(zeta, W=1.0):
    root = np.sqrt(zeta**2 - W**2)
    g1 = (2.0 / W**2) * (zeta - root)
    g2 = (2.0 / W**2) * (zeta + root)
    return np.where(np.imag(g1) < 0, g1, g2)


def solve_pm_dmft_ipt(U, T=0.02, W=1.0, init="metal", Sigma2_init=None,
                      N=4096, w_max=12.0, eta=0.01, mix=0.3, max_iter=350, tol=1e-5):
    dw = 2.0 * w_max / N
    w = (np.arange(N) - N // 2) * dw
    x = np.clip(w / T, -500.0, 500.0)
    f_w = 1.0 / (np.exp(x) + 1.0)
    if Sigma2_init is not None:
        Sigma2 = Sigma2_init.copy()
    elif init == "metal":
        Sigma2 = np.zeros_like(w, dtype=np.complex128)
    else:
        Sigma2 = (U**2 / 4.0) / (w + 1j * eta)

    theta_t = np.zeros(N, dtype=np.float64)
    theta_t[0] = 0.5
    theta_t[1 : N // 2] = 1.0

    for _ in range(max_iter):
        G_loc = hilbert_semicircle(w - Sigma2 + 1j * eta, W=W)
        G01 = 1.0 / (w + 1j * eta - 0.25 * (W**2) * G_loc)
        D0 = np.maximum(-np.imag(G01) / np.pi, 0.0)
        norm0 = np.sum(D0) * dw
        if norm0 > 0:
            D0 /= norm0
        Am_t = np.fft.fft(np.fft.ifftshift(D0 * f_w)) * dw
        Ap_t = np.fft.fft(np.fft.ifftshift(D0 * (1.0 - f_w))) * dw
        S_t = (U**2) * (np.conj(Am_t) * (Ap_t**2) + np.conj(Ap_t) * (Am_t**2))
        S2_new = np.fft.fftshift(np.fft.ifft(-2.0 * np.pi * 1j * theta_t * S_t)) / dw
        S2_new[1:] = 0.5 * (S2_new[1:] - np.conj(S2_new[1:][::-1]))
        S2_new[0] = 1j * np.imag(S2_new[0])
        G_new = hilbert_semicircle(w - S2_new + 1j * eta, W=W)
        if np.max(np.abs(G_new - G_loc)) < tol:
            Sigma2 = S2_new
            break
        Sigma2 = (1.0 - mix) * Sigma2 + mix * S2_new

    G_loc = hilbert_semicircle(w - Sigma2 + 1j * eta, W=W)
    return w, G_loc, Sigma2


# =============================================================================
# Experiment 1: Static HF vs. AF-DMFT (IPT) Neel Temperature Dome T_N(U/W)
# =============================================================================
def run_exp1_af_dome():
    print("=" * 72)
    print("[Exp 1] Static Hartree-Fock vs. AF-DMFT (IPT): Slater-to-Mott T_N Dome")
    print("=" * 72)
    W = 1.0
    # 1a) Static Hartree-Fock / RPA: 1 = U * int_0^W D^(0)(e) tanh(e/(2T))/e de
    D0_semi = lambda e: (2.0 / (np.pi * W)) * np.sqrt(max(0.0, 1.0 - (e / W)**2))
    U_hf = np.linspace(0.6, 8.0, 60)
    T_hf = []
    for U in U_hf:
        # Bisection for T where U * Pi(T) = 1
        lo, hi = 1e-4, 4.0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            pi_val, _ = quad(lambda e: D0_semi(e) * np.tanh(e / (2.0 * mid)) / e, 1e-9, W)
            if U * pi_val > 1.0:
                lo = mid
            else:
                hi = mid
        T_hf.append(0.5 * (lo + hi))
    T_hf = np.array(T_hf)

    # 1b) AF-DMFT (IPT) on bipartite Bethe lattice:
    # Sublattice A spin-up sees bath (W^2/4) * G_{B,up} = (W^2/4) * G_{A,dn}
    # At half-filling, particle-hole + sublattice symmetry implies G_dn(w) = -(G_up(-w))^*!
    # So we only need to track ONE Green's function G_up(w) and magnetization m = n_up - n_dn!
    def solve_af_dmft_m(U, T, N=2048, w_max=12.0, eta=0.015, mix=0.35, max_iter=180):
        dw = 2.0 * w_max / N
        w = (np.arange(N) - N // 2) * dw
        x = np.clip(w / T, -500.0, 500.0)
        f_w = 1.0 / (np.exp(x) + 1.0)
        theta_t = np.zeros(N, dtype=np.float64)
        theta_t[0] = 0.5
        theta_t[1 : N // 2] = 1.0

        # Seed small staggered magnetization m = 0.25
        m = 0.25
        Sigma2_up = np.zeros_like(w, dtype=np.complex128)
        G_up = hilbert_semicircle(w + 0.5 * U * m + 1j * eta, W=W)

        for it in range(max_iter):
            # By PH + AF symmetry: G_dn(w) = -(G_up(-w))^*
            G_dn = np.empty_like(G_up)
            G_dn[1:] = -np.conj(G_up[1:][::-1])
            G_dn[0] = -np.conj(G_up[0])

            # Bethe AF Weiss field (with Hartree term +U*m/2 for up, -U*m/2 for dn):
            # G_{0+1, up}^{-1}(w) = w + i*eta + (U/2)*m - (W^2/4)*G_dn(w)
            G01_up = 1.0 / (w + 1j * eta + 0.5 * U * m - 0.25 * (W**2) * G_dn)
            G01_dn = np.empty_like(G01_up)
            G01_dn[1:] = -np.conj(G01_up[1:][::-1])
            G01_dn[0] = -np.conj(G01_up[0])

            D0_up = np.maximum(-np.imag(G01_up) / np.pi, 0.0)
            D0_dn = np.maximum(-np.imag(G01_dn) / np.pi, 0.0)
            n0u = np.sum(D0_up) * dw
            n0d = np.sum(D0_dn) * dw
            if n0u > 0:
                D0_up /= n0u
            if n0d > 0:
                D0_dn /= n0d

            # 2nd-order IPT self-energy for spin up (1 up + 2 down propagators)
            # With Kajueter-Kotliar / spin-polarized scaling A_up = n_dn*(1-n_dn) / (n0_dn*(1-n0_dn))
            # (reduces identically to 1 in the paramagnetic limit m -> 0!)
            Au_m = np.fft.fft(np.fft.ifftshift(D0_up * f_w)) * dw
            Au_p = np.fft.fft(np.fft.ifftshift(D0_up * (1.0 - f_w))) * dw
            Ad_m = np.fft.fft(np.fft.ifftshift(D0_dn * f_w)) * dw
            Ad_p = np.fft.fft(np.fft.ifftshift(D0_dn * (1.0 - f_w))) * dw

            S_t = (U**2) * (np.conj(Ad_m) * Ad_p * Au_p + np.conj(Ad_p) * Ad_m * Au_m)
            S2_new = np.fft.fftshift(np.fft.ifft(-2.0 * np.pi * 1j * theta_t * S_t)) / dw

            # New lattice G_up from Dyson: G_up^{-1} = G_{0+1,up}^{-1} - Sigma2_up
            # Wait: using mixed Sigma2_up
            Sigma2_up = (1.0 - mix) * Sigma2_up + mix * S2_new
            G_up_new = 1.0 / (w + 1j * eta + 0.5 * U * m - 0.25 * (W**2) * G_dn - Sigma2_up)
            D_up = np.maximum(-np.imag(G_up_new) / np.pi, 0.0)
            n_up = np.sum(D_up * f_w) * dw / max(np.sum(D_up) * dw, 1e-12)
            m_new = 2.0 * n_up - 1.0  # since n_up + n_dn = 1

            diff = abs(m_new - m)
            G_up = (1.0 - mix) * G_up + mix * G_up_new
            m = (1.0 - mix) * m + mix * m_new
            if diff < 2e-4 and it > 15:
                break
        return abs(m)

    U_dmft = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.5])
    T_dmft = []
    for U in U_dmft:
        # Bisection for T_N where m(U, T) crosses 0.03
        lo, hi = 0.015, 0.35
        for _ in range(11):
            mid = 0.5 * (lo + hi)
            m_val = solve_af_dmft_m(U, mid)
            if m_val > 0.03:
                lo = mid
            else:
                hi = mid
        tn = 0.5 * (lo + hi)
        T_dmft.append(tn)
        print(f"  U/W = {U:4.1f}: T_N(AF-DMFT) / W ~ {tn:.4f}   (Static HF: {np.interp(U, U_hf, T_hf):.4f})")
    T_dmft = np.array(T_dmft)

    # Strong-coupling Heisenberg mean-field on Bethe lattice:
    # With <e^2> = W^2/4 = z t^2, J_H = 4 t^2 / U => z J_H / 4 = W^2 / (4 U)
    T_heis = (W**2) / (4.0 * U_hf)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(U_hf, T_hf, "k--", lw=1.8, label=r"Static Hartree-Fock / RPA ($T_N \to U/4$ fails at large $U$!)")
    ax.plot(U_dmft, T_dmft, "ro-", lw=2.2, ms=6, label="AF-DMFT (IPT): Slater-to-Mott Dome")
    mask_h = U_hf >= 2.2
    ax.plot(U_hf[mask_h], T_heis[mask_h], "b:", lw=2.0, label=r"Strong-coupling Heisenberg limit $k_B T_N = W^2/(4U)$")
    ax.set_xlim(0.5, 8.0)
    ax.set_ylim(0.0, 0.55)
    ax.set_xlabel(r"$U / W$", fontsize=11.5)
    ax.set_ylabel(r"Néel Temperature $k_B T_N / W$", fontsize=11.5)
    ax.set_title("Slater vs. Mott Crossover: Failure of Static HF & DMFT Néel Dome", fontsize=11.5)
    ax.legend(fontsize=8.8, loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "extra1_af_dmft_dome.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {out_path}\n")


# =============================================================================
# Experiment 2: Optical Conductivity sigma(w) across the Mott Transition
# =============================================================================
def run_exp2_optical_conductivity():
    print("=" * 72)
    print("[Exp 2] DMFT (IPT) Optical Conductivity sigma(w) across Mott Transition")
    print("=" * 72)
    W = 1.0
    T = 0.02
    # Gauss-Legendre quadrature on eps in [-W, W] with transport function Phi(eps) = (1 - eps^2)^(3/2)
    eps_nodes, eps_wts = np.polynomial.legendre.leggauss(48)
    Phi_wts = eps_wts * (1.0 - eps_nodes**2)**1.5  # shape (48,)

    U_cases = [
        (0.5, "metal", "C0", r"$U/W = 0.5$ (weakly correlated metal)"),
        (1.5, "metal", "C1", r"$U/W = 1.5$ (correlated metal)"),
        (2.5, "metal", "C2", r"$U/W = 2.5$ (Drude + mid-IR peak)"),
        (4.0, "insulator", "C3", r"$U/W = 4.0$ (Mott insulator: gap $\approx U-2W$)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    w_opt = np.linspace(0.03, 5.5, 160)

    for U, init, col, lbl in U_cases:
        w, G_loc, S2 = solve_pm_dmft_ipt(U, T=T, W=W, init=init, N=4096, w_max=10.0, eta=0.015)
        D_w = -np.imag(G_loc) / np.pi
        mask_d = (w >= -4.0) & (w <= 4.0)
        axes[0].plot(w[mask_d], np.pi * D_w[mask_d], color=col, lw=1.7, label=lbl)

        # Evaluate Kubo optical conductivity on coarse nu grid [-5, 5]
        nu = np.linspace(-5.0, 5.0, 500)
        dnu = nu[1] - nu[0]
        S2_nu = np.interp(nu, w, np.real(S2)) + 1j * np.interp(nu, w, np.imag(S2))
        # A(eps, nu): shape (48, 500)
        A_nu = -np.imag(1.0 / (nu[None, :] - eps_nodes[:, None] - S2_nu[None, :] + 0.015j)) / np.pi
        f_nu = 1.0 / (np.exp(np.clip(nu / T, -500, 500)) + 1.0)

        sigma = np.zeros_like(w_opt)
        for idx, om in enumerate(w_opt):
            nu_p = nu + om
            S2_p = np.interp(nu_p, w, np.real(S2)) + 1j * np.interp(nu_p, w, np.imag(S2))
            A_p = -np.imag(1.0 / (nu_p[None, :] - eps_nodes[:, None] - S2_p[None, :] + 0.015j)) / np.pi
            f_p = 1.0 / (np.exp(np.clip(nu_p / T, -500, 500)) + 1.0)
            # Integrate over eps then nu
            eps_int = np.dot(Phi_wts, A_nu * A_p)  # shape (500,)
            sigma[idx] = np.sum(eps_int * (f_nu - f_p) / om) * dnu

        axes[1].plot(w_opt, sigma, color=col, lw=1.9, label=lbl)
        print(f"  U/W = {U:3.1f} ({init:9s}): sigma(w->0) = {sigma[0]:.4f}, integral int sigma dw = {np.trapezoid(sigma, w_opt):.4f}")

    axes[0].set_xlim(-4.0, 4.0)
    axes[0].set_ylim(0.0, 2.2)
    axes[0].set_xlabel(r"$(\epsilon - \mu) / W$", fontsize=11)
    axes[0].set_ylabel(r"$\pi W D(\epsilon)$", fontsize=11)
    axes[0].set_title(r"Single-Particle DOS ($k_B T/W = 0.02$)", fontsize=11)
    axes[0].legend(fontsize=8.0, loc="upper right")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlim(0.0, 5.5)
    axes[1].set_ylim(0.0, 0.85)
    axes[1].set_xlabel(r"Photon frequency $\hbar\omega / W$", fontsize=11)
    axes[1].set_ylabel(r"Optical conductivity $\sigma(\omega)$ (arb. units)", fontsize=11)
    axes[1].set_title("Optical Conductivity: Drude Collapse & Weight Transfer", fontsize=11)
    axes[1].legend(fontsize=8.0, loc="upper right")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "extra2_optical_conductivity.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {out_path}\n")


# =============================================================================
# Experiment 3: 1D Hubbard Ring ED (L=6) vs. Exact Lieb-Wu (1968) Bethe Ansatz
# =============================================================================
def hubbard_1d_gs(L, n_up, n_dn, U, t=1.0):
    """Exact ground-state energy of 1D periodic Hubbard ring via sparse Lanczos."""
    up_states = [sum(1 << i for i in comb) for comb in combinations(range(L), n_up)]
    dn_states = [sum(1 << i for i in comb) for comb in combinations(range(L), n_dn)]
    up_idx = {s: i for i, s in enumerate(up_states)}
    dn_idx = {s: i for i, s in enumerate(dn_states)}
    Nu, Nd = len(up_states), len(dn_states)
    dim = Nu * Nd
    H = lil_matrix((dim, dim), dtype=np.float64)

    # Diagonal U term
    for iu, su in enumerate(up_states):
        for idn, sd in enumerate(dn_states):
            d_cnt = (su & sd).bit_count()
            if d_cnt:
                H[iu * Nd + idn, iu * Nd + idn] += U * d_cnt

    # Helper for 1D ring hopping with fermionic sign
    def hop_list(states, idx_map):
        hops = []
        for i_s, s in enumerate(states):
            for site in range(L):
                nxt = (site + 1) % L
                for src, dst in ((site, nxt), (nxt, site)):
                    if ((s >> src) & 1) and not ((s >> dst) & 1):
                        # Count occupied bits strictly between src and dst
                        lo, hi = min(src, dst), max(src, dst)
                        mask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
                        sign = -1.0 if ((s & mask).bit_count() % 2 == 1) else 1.0
                        s_new = s ^ (1 << src) ^ (1 << dst)
                        hops.append((i_s, idx_map[s_new], -t * sign))
        return hops

    up_hops = hop_list(up_states, up_idx)
    dn_hops = hop_list(dn_states, dn_idx)
    for i_u, j_u, val in up_hops:
        for idn in range(Nd):
            H[j_u * Nd + idn, i_u * Nd + idn] += val
    for i_d, j_d, val in dn_hops:
        for iu in range(Nu):
            H[iu * Nd + j_d, iu * Nd + i_d] += val

    H_csr = H.tocsr()
    if dim <= 60:
        evals = np.linalg.eigvalsh(H_csr.toarray())
        return float(evals[0])
    evals, _ = eigsh(H_csr, k=1, which="SA")
    return float(evals[0])


def lieb_wu_charge_gap(U, t=1.0):
    """Exact thermodynamic-limit 1D Hubbard charge gap (Lieb & Wu, PRL 20, 1445 (1968))."""
    if U <= 1e-6:
        return 0.0
    u = U / (4.0 * t)
    # Delta_c / t = (U/t) - 4 + 8 * int_0^inf J_1(w) / (w * (1 + exp(2*w*u))) dw
    integrand = lambda w: jv(1, w) / (w * (1.0 + np.exp(min(2.0 * w * u, 500.0))))
    val, _ = quad(integrand, 1e-9, 80.0, limit=200)
    return U - 4.0 * t + 8.0 * t * val


def run_exp3_1d_hubbard():
    print("=" * 72)
    print("[Exp 3] 1D Hubbard Ring ED (L=6) vs. Exact Lieb-Wu Charge & Spin Gaps")
    print("=" * 72)
    L = 6
    t = 1.0
    U_vals = np.linspace(0.0, 12.0, 25)
    dc_ed, ds_ed, dc_lw = [], [], []
    for U in U_vals:
        E_N = hubbard_1d_gs(L, 3, 3, U, t=t)
        E_Np1 = hubbard_1d_gs(L, 4, 3, U, t=t)
        E_Nm1 = hubbard_1d_gs(L, 3, 2, U, t=t)
        E_Sz1 = hubbard_1d_gs(L, 4, 2, U, t=t)
        dc = E_Np1 + E_Nm1 - 2.0 * E_N
        ds = E_Sz1 - E_N
        lw = lieb_wu_charge_gap(U, t=t)
        dc_ed.append(dc)
        ds_ed.append(ds)
        dc_lw.append(lw)
    dc_ed, ds_ed, dc_lw = np.array(dc_ed), np.array(ds_ed), np.array(dc_lw)

    for u_chk in [2.0, 4.0, 8.0, 12.0]:
        idx = np.argmin(np.abs(U_vals - u_chk))
        print(f"  U/t = {U_vals[idx]:4.1f}: Delta_c(L=6) = {dc_ed[idx]:.4f}, Lieb-Wu(L=inf) = {dc_lw[idx]:.4f}, Delta_s(L=6) = {ds_ed[idx]:.4f}")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(U_vals, dc_lw, "b-", lw=2.3, label=r"Exact 1D Lieb-Wu charge gap $\Delta_c(L=\infty)$ ($U_c = 0^+$!)")
    ax.plot(U_vals, dc_ed, "bo", ms=5, mfc="none", lw=1.4, label=r"Exact Diag ($L=6$ ring) charge gap $\Delta_c$")
    ax.plot(U_vals, ds_ed, "r-s", ms=4.5, lw=1.8, label=r"Exact Diag ($L=6$ ring) spin gap $\Delta_s \sim O(J_H/L) \to 0$")
    ax.plot(U_vals[U_vals >= 4.0], U_vals[U_vals >= 4.0] - 4.0, "k:", lw=1.4, label=r"Strong-coupling asymptote $U - 4t$")
    ax.axvline(3.40 * 2.0, color="gray", ls="--", lw=1.1, label=r"Gutzwiller $U_c = 3.40 W$ ($W=2t$ in 1D)")
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.2, 8.8)
    ax.set_xlabel(r"$U / t$", fontsize=11.5)
    ax.set_ylabel(r"Energy Gap / $t$", fontsize=11.5)
    ax.set_title("1D Hubbard Model: Spin-Charge Separation & Absence of Finite $U_c$", fontsize=11)
    ax.legend(fontsize=8.3, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "extra3_1d_hubbard_lieb_wu.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved: {out_path}\n")


if __name__ == "__main__":
    run_exp1_af_dome()
    run_exp2_optical_conductivity()
    run_exp3_1d_hubbard()
