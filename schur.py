
import numpy as np
from scipy.linalg import (
    schur,
    solve_continuous_lyapunov,
    svd,
    eigvals
)


# ------------------------------------------------------------
# Gramianove matrice
# ------------------------------------------------------------

def gramians(A, B, C):

    P = solve_continuous_lyapunov(A, -(B @ B.T))
    Q = solve_continuous_lyapunov(A.T, -(C.T @ C))

    # Osiguravanje simetričnosti Gramianovih matrica

    P = (P + P.T) / 2
    Q = (Q + Q.T) / 2

    return P, Q


# ------------------------------------------------------------
# Schurova dekompozicija i spektar produkta PQ
# ------------------------------------------------------------

def _schur_spectrum(P, Q, tol=1e-12):

    # Formiranje produkta Gramianovih matrica

    M = P @ Q

    # Realna Schurova dekompozicija:
    # PQ = U R U^T

    R, U = schur(M, output="real")

    # Izravno računanje svojstvenih vrijednosti
    # produkta PQ pomoću LAPACK-ove rutine.
    # Balansiranje matrice unutar rutine može poboljšati
    # numeričku točnost za loše skalirane matrice.

    lam_raw = eigvals(M)

    # Određivanje numeričke skale

    scale = max(
        np.max(np.abs(lam_raw)),
        np.finfo(float).tiny
    )

    # Provjera imaginarnih dijelova

    if np.max(np.abs(lam_raw.imag)) > tol * scale:
        raise ValueError(
            "Značajni imaginarni dijelovi "
            "svojstvenih vrijednosti PQ."
        )

    # Provjera negativnih svojstvenih vrijednosti

    if np.min(lam_raw.real) < -tol * scale:
        raise ValueError(
            "Značajne negativne svojstvene "
            "vrijednosti PQ."
        )

    # Uklanjanje malih negativnih vrijednosti
    # nastalih zbog numeričkih pogrešaka.
    # Male pozitivne vrijednosti ne uklanjamo.

    lam = np.maximum(lam_raw.real, 0.0)

    # Sortiranje u silaznom poretku

    lam = np.sort(lam)[::-1]

    return lam, lam_raw, R, U


# ------------------------------------------------------------
# Svojstvene vrijednosti produkta PQ
# ------------------------------------------------------------

def eigenvalues_PQ(P, Q, tol=1e-12):

    lam, _, _, _ = _schur_spectrum(P, Q, tol)

    return lam


# ------------------------------------------------------------
# Hankelove singularne vrijednosti
# ------------------------------------------------------------

def hankel_singular_values(P, Q, tol=1e-12):

    lam = eigenvalues_PQ(P, Q, tol)

    return np.sqrt(lam)


# ------------------------------------------------------------
# Uređene Schurove dekompozicije
# ------------------------------------------------------------

def _ordered_schur(M, r, threshold, largest_first):

    n = M.shape[0]

    if largest_first:

        # Dominantne svojstvene vrijednosti
        # smještaju se na početak Schurove forme.

        sel = lambda re, im: re > threshold
        expected = r

    else:

        # Dominantne svojstvene vrijednosti
        # smještaju se na kraj Schurove forme.

        sel = lambda re, im: re <= threshold
        expected = n - r

    R, U, sdim = schur(
        M,
        output="real",
        sort=sel
    )

    # Provjera uspješnosti uređivanja

    if sdim != expected:
        raise RuntimeError(
            f"Schurovo sortiranje nije uspjelo. "
            f"Dobiveno: {sdim}, očekivano: {expected}."
        )

    return R, U


# ------------------------------------------------------------
# Schurove baze invarijantnih potprostora
# ------------------------------------------------------------

def schur_bases(P, Q, r, threshold):

    M = P @ Q

    # Schurova dekompozicija s dominantnim
    # svojstvenim vrijednostima na početku

    R_D, U_D = _ordered_schur(
        M, r, threshold, largest_first=True
    )

    # Schurova dekompozicija s dominantnim
    # svojstvenim vrijednostima na kraju

    R_A, U_A = _ordered_schur(
        M, r, threshold, largest_first=False
    )

    # Baza desnog dominantnog
    # invarijantnog potprostora

    V_R_big = U_D[:, :r]

    # Baza lijevog dominantnog
    # invarijantnog potprostora

    V_L_big = U_A[:, -r:]

    return V_L_big, V_R_big


# ------------------------------------------------------------
# Schurova metoda za balansiranu redukciju modela
# ------------------------------------------------------------

def schur_balanced_truncation(
        A, B, C, D, r,
        return_info=False,
        tol=1e-12):

    # --------------------------------------------------------
    # 1. Provjera ulaznih podataka
    # --------------------------------------------------------

    A, B, C, D = (
        np.asarray(X, dtype=float)
        for X in (A, B, C, D)
    )

    if any(X.ndim != 2 for X in (A, B, C, D)):
        raise ValueError(
            "Sve matrice moraju biti dvodimenzionalne."
        )

    if not all(
        np.all(np.isfinite(X)) for X in (A, B, C, D)
    ):
        raise ValueError(
            "Elementi matrica moraju biti konačni."
        )

    n = A.shape[0]

    if A.shape != (n, n):
        raise ValueError(
            "A mora biti kvadratna matrica."
        )

    if B.shape[0] != n or C.shape[1] != n:
        raise ValueError(
            "Dimenzije matrica nisu kompatibilne."
        )

    if D.shape != (C.shape[0], B.shape[1]):
        raise ValueError(
            "Dimenzije matrice D nisu kompatibilne."
        )

    if not isinstance(r, (int, np.integer)) or not 1 <= r < n:
        raise ValueError(
            "Mora vrijediti 1 <= r < n."
        )

    if not 0 < tol < 1:
        raise ValueError(
            "Tolerancija mora biti između 0 i 1."
        )

    if np.max(eigvals(A).real) >= 0:
        raise ValueError(
            "Matrica A nije Hurwitzova."
        )

    # --------------------------------------------------------
    # 2. Gramianove matrice
    # --------------------------------------------------------

    P, Q = gramians(A, B, C)

    # --------------------------------------------------------
    # 3. Realna Schurova dekompozicija produkta PQ
    #    i računanje Hankelovih singularnih vrijednosti
    # --------------------------------------------------------

    lam, lam_raw, R, U = _schur_spectrum(P, Q, tol)

    sigma = np.sqrt(lam)

    # --------------------------------------------------------
    # 4. Provjera spektralnog razmaka
    # --------------------------------------------------------

    scale = max(
        lam[0],
        np.finfo(float).tiny
    )

    if lam[r - 1] <= tol * scale:
        raise ValueError(
            "Odabrani red uključuje numerički "
            "zanemarive komponente."
        )

    if lam[r - 1] - lam[r] <= tol * scale:
        raise ValueError(
            "Hankelove singularne vrijednosti "
            "nisu dovoljno razdvojene."
        )

    # Prag između zadržanih i odbačenih
    # svojstvenih vrijednosti

    lo = lam[r]
    hi = lam[r - 1]

    threshold = (
        np.sqrt(lo) * np.sqrt(hi)
        if lo > 0
        else hi / 2
    )

    # --------------------------------------------------------
    # 5. Uređene Schurove dekompozicije i
    #    baze invarijantnih potprostora
    # --------------------------------------------------------

    V_L, V_R = schur_bases(
        P, Q, r, threshold
    )

    # --------------------------------------------------------
    # 6. Konstrukcija matrice E_BIG
    # --------------------------------------------------------

    E = V_L.T @ V_R

    # --------------------------------------------------------
    # 7. Dekompozicija matrice E_BIG
    #    na singularne vrijednosti
    # --------------------------------------------------------

    U_E, s_E, Vt_E = svd(E)

    # Provjera numeričke regularnosti matrice E_BIG

    if s_E[0] == 0 or s_E[-1] <= tol * s_E[0]:
        raise ValueError(
            "Matrica E_BIG je numerički gotovo singularna."
        )

    if s_E[-1] <= tol:
        raise ValueError(
            "Najmanja singularna vrijednost E_BIG "
            "numerički je zanemariva."
        )

    # Konstrukcija matrice Sigma_E^(-1/2)

    S_inv_sqrt = np.diag(
        1.0 / np.sqrt(s_E)
    )

    # --------------------------------------------------------
    # 8. Biortogonalne projekcijske matrice
    # --------------------------------------------------------

    S_L = V_L @ U_E @ S_inv_sqrt

    S_R = V_R @ Vt_E.T @ S_inv_sqrt

    # --------------------------------------------------------
    # 9. Konstrukcija reduciranog modela
    # --------------------------------------------------------

    Ar = S_L.T @ A @ S_R

    Br = S_L.T @ B

    Cr = C @ S_R

    Dr = D.copy()

    # --------------------------------------------------------
    # 10. Dodatni numerički rezultati
    # --------------------------------------------------------

    if return_info:

        info = dict(

            # Gramianove matrice

            P=P,
            Q=Q,
            PQ=P @ Q,

            # Realna Schurova dekompozicija

            R=R,
            U=U,

            # Svojstvene vrijednosti

            lambda_PQ=lam,
            lambda_PQ_raw=lam_raw,

            # Hankelove singularne vrijednosti

            sigma=sigma,

            # Baze invarijantnih potprostora

            V_L=V_L,
            V_R=V_R,

            # Matrica E_BIG i njezine
            # singularne vrijednosti

            E=E,
            s_E=s_E,

            # Projekcijske matrice

            S_L=S_L,
            S_R=S_R,

            # Brojevi uvjetovanosti

            cond_SL=np.linalg.cond(S_L),
            cond_SR=np.linalg.cond(S_R),
            cond_E=np.linalg.cond(E),

            # Odstupanje od biortogonalnosti

            biorthogonality_error=np.linalg.norm(
                S_L.T @ S_R - np.eye(r), 2
            ),

            # Provjera stabilnosti

            stable=bool(
                np.all(eigvals(Ar).real < 0)
            ),

            # Numerička procjena teorijske
            # gornje granice pogreške

            error_bound=2.0 * np.sum(sigma[r:])
        )

        return Ar, Br, Cr, Dr, info

    return Ar, Br, Cr, Dr


# ------------------------------------------------------------
# Frekvencijski odziv
# ------------------------------------------------------------

def freq_response(A, B, C, D, w):

    n = A.shape[0]

    I = np.eye(n)

    # G(iw) = C(iwI - A)^(-1)B + D

    return np.array([
        C @ np.linalg.solve(
            1j * wi * I - A, B
        ) + D
        for wi in w
    ])


# ------------------------------------------------------------
# Numerička procjena H_inf pogreške
# ------------------------------------------------------------

def hinf_error_grid(
        A, B, C, D,
        Ar, Br, Cr, Dr,
        w=None):

    # Frekvencijska mreža

    if w is None:

        w = np.concatenate((
            [0.0],
            np.logspace(-4, 4, 2000)
        ))

    # Frekvencijski odziv izvornog sustava

    G = freq_response(A, B, C, D, w)

    # Frekvencijski odziv reduciranog sustava

    Gr = freq_response(Ar, Br, Cr, Dr, w)

    # Maksimum najvećih singularnih vrijednosti
    # razlike funkcija prijelaza na zadanoj mreži

    return max(
        np.linalg.norm(G[k] - Gr[k], 2)
        for k in range(len(w))
    )
