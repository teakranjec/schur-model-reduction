
import numpy as np
import mpmath as mp

from schur import gramians, hankel_singular_values

# Preciznost računanja
mp.mp.dps = 50

np.set_printoptions(precision=10, suppress=False)


# ------------------------------------------------------------
# 1. Matrice izvornog sustava
# ------------------------------------------------------------

A = np.array([
    [-6, -1,   0,  0,   0,  0,  0,   0,  0,  0],
    [ 1, -8,   0,  0,   0,  0,  0,   0,  0,  0],
    [ 0,  0, -10,  3,   0,  0,  0,   0,  0,  0],
    [ 0,  0,   1, -8,   0,  0,  0,   0,  0,  0],
    [ 0,  0,   0,  0, -13, -3,  9,   0,  0,  0],
    [ 0,  0,   0,  0,   1, -8,  0,   0,  0,  0],
    [ 0,  0,   0,  0,   0,  1, -8,   0,  0,  0],
    [ 0,  0,   0,  0,   0,  0,  0, -14, -9,  0],
    [ 0,  0,   0,  0,   0,  0,  0,   1, -8,  0],
    [ 0,  0,   0,  0,   0,  0,  0,   0,  0, -2]
], dtype=float)

B = np.array([
    [1,    0],
    [0,    0],
    [0,    1],
    [0,    0],
    [1,    0],
    [0,    0],
    [0,    0],
    [0,    1],
    [0,    0],
    [1e-3, 1e-3]
], dtype=float)

C = np.array([
    [0, 1, 0, 1, 0, 0,  0, 0,  0, 5e5],
    [0, 0, 0, 0, 0, 0, -6, 1, -2, 5e5]
], dtype=float)

r = 4


# ------------------------------------------------------------
# 2. Pretvorba u aritmetiku povećane preciznosti
# ------------------------------------------------------------

def pretvori_matricu(M):
    """
    Pretvara NumPy matricu u mpmath matricu.
    """

    return mp.matrix([
        [mp.mpf(str(element)) for element in redak]
        for redak in M
    ])


# ------------------------------------------------------------
# 3. Rješavanje Lyapunovljeve jednadžbe
# ------------------------------------------------------------

def lyapunov_mp(A, F):
    """
    Rješava Lyapunovljevu jednadžbu

        AX + XA^T = -F

    u aritmetici povećane preciznosti.
    """

    n = A.rows

    K = mp.zeros(n * n, n * n)
    b = mp.zeros(n * n, 1)

    # Konstrukcija sustava linearnih jednadžbi

    for i in range(n):
        for j in range(n):

            t = i * n + j

            b[t] = -F[i, j]

            for k in range(n):

                K[t, k * n + j] += A[i, k]
                K[t, i * n + k] += A[j, k]

    # Rješavanje sustava

    x = mp.lu_solve(K, b)

    # Rekonstrukcija matrice

    X = mp.matrix([
        [x[i * n + j] for j in range(n)]
        for i in range(n)
    ])

    # Uklanjanje odstupanja od simetrije

    return (X + X.T) / 2


# ------------------------------------------------------------
# 4. Hankelove singularne vrijednosti
#    u aritmetici povećane preciznosti
# ------------------------------------------------------------

def hankel_mp(A, B, C):

    A = pretvori_matricu(A)
    B = pretvori_matricu(B)
    C = pretvori_matricu(C)

    # Gramian upravljivosti

    print(
        "\nRačunam Gramian upravljivosti P...",
        flush=True
    )

    P = lyapunov_mp(A, B * B.T)

    print("Gramian P izračunat.", flush=True)

    # Gramian osmotrivosti

    print(
        "\nRačunam Gramian osmotrivosti Q...",
        flush=True
    )

    Q = lyapunov_mp(A.T, C.T * C)

    print("Gramian Q izračunat.", flush=True)

    # Produkt Gramianovih matrica

    print("\nRačunam produkt PQ...", flush=True)

    PQ = P * Q

    # Svojstvene vrijednosti

    print(
        "Računam svojstvene vrijednosti PQ...",
        flush=True
    )

    lam = mp.eig(
        PQ,
        left=False,
        right=False
    )

    print(
        "Svojstvene vrijednosti izračunate.",
        flush=True
    )

    # Relativna numerička tolerancija

    skala = max(abs(v) for v in lam)

    tol = mp.mpf("1e-40") * skala

    sigma = []

    for vrijednost in lam:

        if abs(mp.im(vrijednost)) > tol:
            raise ValueError(
                "Značajan imaginarni dio svojstvene vrijednosti."
            )

        vrijednost = mp.re(vrijednost)

        if vrijednost < -tol:
            raise ValueError(
                "Značajna negativna svojstvena vrijednost."
            )

        # Numerički zanemarive vrijednosti

        if abs(vrijednost) <= tol:
            vrijednost = mp.mpf("0")

        sigma.append(mp.sqrt(vrijednost))

    sigma.sort(reverse=True)

    return sigma, P, Q, lam


# ------------------------------------------------------------
# 5. Standardna dvostruka preciznost
# ------------------------------------------------------------

print("ANALIZA NUMERIČKE PRECIZNOSTI")
print("=" * 80)

print("\nRačunam Hankelove singularne vrijednosti u Float64...")

P, Q = gramians(A, B, C)

sigma_float64 = hankel_singular_values(P, Q)

print("Izračun u Float64 završen.")


# ------------------------------------------------------------
# 6. Povećana preciznost
# ------------------------------------------------------------

print(
    f"\nRačunam s {mp.mp.dps} decimalnih znamenaka...",
    flush=True
)

sigma_mp, P_mp, Q_mp, lam_mp = hankel_mp(A, B, C)

print("\nIzračun povećane preciznosti završen.")


# ------------------------------------------------------------
# 7. Vrijednosti iz izvornog članka
# ------------------------------------------------------------

sigma_clanak = np.array([
    2.5001e2,
    2.5168e-2,
    5.5789e-3,
    2.4142e-3,
    9.2182e-4,
    1.3086e-5,
    1.1386e-7,
    6.7051e-9,
    0.0,
    0.0
])


# ------------------------------------------------------------
# 8. Usporedba Hankelovih singularnih vrijednosti
# ------------------------------------------------------------

print("\nUSPOREDBA HANKELOVIH SINGULARNIH VRIJEDNOSTI")
print("=" * 80)

print(
    f"{'i':>3} "
    f"{'Članak':>20} "
    f"{'Float64':>20} "
    f"{'50 znamenaka':>20}"
)

print("-" * 80)

for i in range(len(sigma_clanak)):

    print(
        f"{i + 1:3d} "
        f"{sigma_clanak[i]:20.10e} "
        f"{sigma_float64[i]:20.10e} "
        f"{mp.nstr(sigma_mp[i], 12):>20}"
    )


# ------------------------------------------------------------
# 9. Svojstvene vrijednosti PQ prije obrade
# ------------------------------------------------------------

print("\nSVOJSTVENE VRIJEDNOSTI PQ PRIJE OBRADE")
print("=" * 80)

print("\nFloat64:")

lam_float64 = np.linalg.eigvals(P @ Q)

for vrijednost in sorted(
        lam_float64,
        key=abs,
        reverse=True):

    print(vrijednost)

print("\nPovećana preciznost:")

for vrijednost in sorted(
        lam_mp,
        key=abs,
        reverse=True):

    print(mp.nstr(vrijednost, 20))


# ------------------------------------------------------------
# 10. Usporedba teorijskih granica pogreške
# ------------------------------------------------------------

granica_float64 = 2 * np.sum(sigma_float64[r:])

granica_mp = 2 * mp.fsum(sigma_mp[r:])

granica_clanak = 1.8701e-3

print("\nTEORIJSKE GRANICE POGREŠKE")
print("=" * 80)

print(f"Članak:       {granica_clanak:.12e}")

print(f"Float64:      {granica_float64:.12e}")

print(f"50 znamenaka: {mp.nstr(granica_mp, 16)}")


# ------------------------------------------------------------
# 11. Odstupanja Float64 od povećane preciznosti
# ------------------------------------------------------------

print("\nODSTUPANJA FLOAT64 OD POVEĆANE PRECIZNOSTI")
print("=" * 80)

for i in range(len(sigma_mp)):

    referentna = sigma_mp[i]

    apsolutno = abs(
        mp.mpf(float(sigma_float64[i])) - referentna
    )

    if referentna != 0:

        relativno = (
            apsolutno / abs(referentna) * 100
        )

        print(
            f"sigma_{i + 1}: "
            f"aps. = {mp.nstr(apsolutno, 8)}, "
            f"rel. = {mp.nstr(relativno, 8)} %"
        )

    else:

        print(
            f"sigma_{i + 1}: "
            f"aps. = {mp.nstr(apsolutno, 8)}, "
            "relativno odstupanje nije definirano"
        )


# ------------------------------------------------------------
# 12. Uvjetovanost Gramianovih matrica
# ------------------------------------------------------------

print("\nNUMERIČKA SVOJSTVA GRAMIANOVIH MATRICA")
print("=" * 80)

print("Broj uvjetovanosti P:")
print(np.linalg.cond(P))

print("\nBroj uvjetovanosti Q:")
print(np.linalg.cond(Q))

print("\nBroj uvjetovanosti PQ:")
print(np.linalg.cond(P @ Q))

print("\nNumerički rang P:")
print(np.linalg.matrix_rank(P))

print("\nNumerički rang Q:")
print(np.linalg.matrix_rank(Q))

print("\nNumerički rang PQ:")
print(np.linalg.matrix_rank(P @ Q))

print("\nStrojni epsilon za Float64:")
print(np.finfo(float).eps)


# ------------------------------------------------------------
# 13. Provjera Lyapunovljevih jednadžbi
# ------------------------------------------------------------

A_mp = pretvori_matricu(A)
B_mp = pretvori_matricu(B)
C_mp = pretvori_matricu(C)

rezidual_P = (
    A_mp * P_mp
    + P_mp * A_mp.T
    + B_mp * B_mp.T
)

rezidual_Q = (
    A_mp.T * Q_mp
    + Q_mp * A_mp
    + C_mp.T * C_mp
)

print("\nREZIDUALI LYAPUNOVLJEVIH JEDNADŽBI")
print("=" * 80)

print("Norma reziduala za P:")
print(mp.nstr(mp.norm(rezidual_P), 10))

print("\nNorma reziduala za Q:")
print(mp.nstr(mp.norm(rezidual_Q), 10))

print("\nAnaliza numeričke preciznosti završena.")

import sympy as sp


def egzaktna_matrica(M):
    return sp.Matrix([
        [sp.Rational(str(x)) for x in redak]
        for redak in M
    ])


A_ex = egzaktna_matrica(A)
B_ex = egzaktna_matrica(B)
C_ex = egzaktna_matrica(C)

n = A_ex.rows

# Matrica upravljivosti

K = sp.Matrix.hstack(*[
    A_ex**i * B_ex
    for i in range(n)
])

# Matrica osmotrivosti

O = sp.Matrix.vstack(*[
    C_ex * A_ex**i
    for i in range(n)
])

# Egzaktni rangovi

rang_K = K.rank()
rang_O = O.rank()
rang_OK = (O * K).rank()

print("\nEGZAKTNA ANALIZA SUSTAVA")
print("=" * 60)

print("Rang matrice upravljivosti:", rang_K)
print("Rang matrice osmotrivosti:", rang_O)
print("Rang produkta O K:", rang_OK)

print("Dimenzija minimalne realizacije:", rang_OK)

print("Broj pozitivnih HSV:", rang_OK)
print("Broj nultih HSV:", n - rang_OK)


import matplotlib.pyplot as plt
from pathlib import Path

# ------------------------------------------------------------
# Graf utjecaja računalne preciznosti
# ------------------------------------------------------------

mapa = Path(__file__).resolve().parent / "grafovi"
mapa.mkdir(exist_ok=True)

indeksi = np.arange(1, len(sigma_clanak) + 1)

sigma_mp_graf = np.array([
    float(v) for v in sigma_mp
])

plt.figure(figsize=(8, 5))

podaci = [
    (
        np.asarray(sigma_clanak),
        "Izvorni članak",
        "s--"
    ),
    (
        np.asarray(sigma_float64),
        "Float64",
        "o--"
    ),
    (
        sigma_mp_graf,
        "50 decimalnih znamenaka",
        "x-"
    )
]

for vrijednosti, naziv, stil in podaci:

    pozitivne = vrijednosti > 0

    plt.semilogy(
        indeksi[pozitivne],
        vrijednosti[pozitivne],
        stil,
        linewidth=1.5,
        markersize=6,
        label=naziv
    )

# Granica između egzaktno pozitivnih
# i egzaktno nultih singularnih vrijednosti

plt.axvline(
    6.5,
    color="black",
    linestyle=":",
    label="Granica egzaktno pozitivnih HSV"
)

plt.xlabel(r"Indeks $i$")
plt.ylabel(r"$\sigma_i$")

plt.title(
    "Utjecaj računalne preciznosti na "
    "Hankelove singularne vrijednosti"
)

plt.xticks(indeksi)

plt.grid(
    True,
    which="major",
    alpha=0.25
)
plt.text(
    8.3, 1e-1,
    r"$\sigma_7=\sigma_8=\sigma_9=\sigma_{10}=0$",
    ha="center",
    fontsize=10
)
plt.legend()
plt.tight_layout()

plt.savefig(
    mapa / "analiza_preciznosti.pdf",
    bbox_inches="tight"
)

plt.close()

print("\nGraf analize preciznosti uspješno je spremljen.")
print(f"Lokacija: {mapa / 'analiza_preciznosti.pdf'}")
