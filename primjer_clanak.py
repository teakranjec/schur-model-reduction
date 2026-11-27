import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.linalg import eigvals
from schur import (
    schur_balanced_truncation,
    hinf_error_grid,
    freq_response
)


np.set_printoptions(precision=8, suppress=False)


# ------------------------------------------------------------
# 1. Matrice izvornog sustava
# Safonov i Chiang (1989), tablica I, str. 732.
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

D = np.zeros((2, 2))


# ------------------------------------------------------------
# 2. Željeni red reduciranog modela
# ------------------------------------------------------------

r = 4

print("NUMERIČKI PRIMJER IZ IZVORNOG ČLANKA")
print("=" * 60)

print(f"Red izvornog sustava: {A.shape[0]}")
print(f"Red reduciranog sustava: {r}")


# ------------------------------------------------------------
# 3. Primjena Schurove metode
# ------------------------------------------------------------

Ar, Br, Cr, Dr, info = schur_balanced_truncation(
    A, B, C, D,
    r=r,
    return_info=True
)

sigma = info["sigma"]
S_L = info["S_L"]
S_R = info["S_R"]


# ------------------------------------------------------------
# 4. Hankelove singularne vrijednosti
# ------------------------------------------------------------

print("\nHankelove singularne vrijednosti (Float64):")

for i, vrijednost in enumerate(sigma, start=1):
    print(f"sigma_{i} = {vrijednost:.8e}")


# ------------------------------------------------------------
# 5. Matrice reduciranog sustava
# ------------------------------------------------------------

print("\nMatrica Ar:")
print(Ar)

print("\nMatrica Br:")
print(Br)

print("\nMatrica Cr:")
print(Cr)

print("\nMatrica Dr:")
print(Dr)


# ------------------------------------------------------------
# 6. Provjera biortogonalnosti
# ------------------------------------------------------------

produkt = S_L.T @ S_R

pogreska_biortogonalnosti = np.linalg.norm(
    produkt - np.eye(r), 2
)

print("\nProdukt S_L^T S_R:")
print(produkt)

print("\nOdstupanje od biortogonalnosti:")
print(f"{pogreska_biortogonalnosti:.8e}")


# ------------------------------------------------------------
# 7. Provjera stabilnosti
# ------------------------------------------------------------

svojstvene_vrijednosti = eigvals(Ar)

stabilnost = np.all(
    svojstvene_vrijednosti.real < 0
)

print("\nSvojstvene vrijednosti matrice Ar:")
print(svojstvene_vrijednosti)

print("\nReducirani sustav je stabilan:")
print(bool(stabilnost))


# ------------------------------------------------------------
# 8. Brojevi uvjetovanosti
# ------------------------------------------------------------

print("\nBroj uvjetovanosti S_L:")
print(info["cond_SL"])

print("\nBroj uvjetovanosti S_R:")
print(info["cond_SR"])

if "cond_E" in info:
    print("\nBroj uvjetovanosti E_BIG:")
    print(info["cond_E"])


# ------------------------------------------------------------
# 9. Numerički izračun teorijske gornje granice pogreške
# ------------------------------------------------------------

teorijska_granica = info["error_bound"]

print("\nTeorijska gornja granica pogreške (Float64):")
print(f"{teorijska_granica:.8e}")


# ------------------------------------------------------------
# 10. Numerička procjena pogreške redukcije
# ------------------------------------------------------------

omega = np.concatenate((
    [0.0],
    np.logspace(-4, 4, 2000)
))

pogreska = hinf_error_grid(
    A, B, C, D,
    Ar, Br, Cr, Dr,
    w=omega
)

print("\nNumerička procjena H_inf pogreške:")
print(f"{pogreska:.8e}")

print("\nProcijenjena pogreška unutar izračunate granice:")
print(bool(pogreska <= teorijska_granica))

print("\nOmjer procijenjene pogreške i izračunate granice:")
print(f"{pogreska / teorijska_granica:.6f}")


# ------------------------------------------------------------
# 11. Rezultati iz izvornog članka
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

granica_clanak = 1.8701e-3


# ------------------------------------------------------------
# 12. Referentne Hankelove singularne vrijednosti
# ------------------------------------------------------------

# Vrijednosti prethodno dobivene pomoću biblioteke mpmath
# računanjem s 50 decimalnih znamenaka.
#
# Egzaktna analiza rangova pokazuje:
# rang matrice upravljivosti = 8
# rang matrice osmotrivosti = 7
# red minimalne realizacije = 6
#
# Stoga sustav ima šest pozitivnih Hankelovih
# singularnih vrijednosti, dok su preostale četiri
# u egzaktnoj aritmetici jednake nuli.

sigma_mp = np.array([
    250.009342455,
    0.0251680537461,
    0.0055789244807,
    0.00241421670941,
    0.000921820553587,
    0.0000130783006788,
    0.0,
    0.0,
    0.0,
    0.0
])

granica_mp = 2.0 * np.sum(sigma_mp[r:])


# ------------------------------------------------------------
# 13. Usporedba Hankelovih singularnih vrijednosti
# ------------------------------------------------------------

print("\nUSPOREDBA HANKELOVIH SINGULARNIH VRIJEDNOSTI")
print("=" * 110)

print(
    f"{'i':>3} "
    f"{'Članak':>19} "
    f"{'Float64':>19} "
    f"{'mpmath (50)':>19} "
    f"{'Rel. pogreška (%)':>22}"
)

print("-" * 110)

for i in range(len(sigma)):

    if i < 6:

        relativna_pogreska = (
            abs(sigma[i] - sigma_mp[i])
            / sigma_mp[i] * 100
        )

        print(
            f"{i + 1:>3} "
            f"{sigma_clanak[i]:>19.8e} "
            f"{sigma[i]:>19.8e} "
            f"{sigma_mp[i]:>19.8e} "
            f"{relativna_pogreska:>22.8e}"
        )

    else:

        # Sedma i osma vrijednost iz članka
        # numeričke su aproksimacije egzaktnih nula.

        if sigma_clanak[i] > 0:
            vrijednost_clanak = "Numerički šum"
        else:
            vrijednost_clanak = "0"

        # Relativna pogreška nije definirana
        # kada je referentna vrijednost jednaka nuli.

        print(
            f"{i + 1:>3} "
            f"{vrijednost_clanak:>19} "
            f"{sigma[i]:>19.8e} "
            f"{sigma_mp[i]:>19.8e} "
            f"{'---':>22}"
        )

print("-" * 110)

print(
    "\nRelativna pogreška računa se u odnosu "
    "na referentne mpmath vrijednosti."
)

print(
    "\nEgzaktna analiza rangova pokazuje da sustav "
    "ima šest pozitivnih Hankelovih singularnih vrijednosti."
)

print(
    "Preostale četiri Hankelove singularne vrijednosti "
    "u egzaktnoj aritmetici iznose nula."
)

print(
    "Njihove pozitivne numeričke aproksimacije "
    "predstavljaju numerički šum."
)

print(
    "Za egzaktno nulte vrijednosti relativna "
    "pogreška nije definirana."
)

print(
    "\nIzvorne vrijednosti navedene u članku:"
)

print(f"sigma_7 = {sigma_clanak[6]:.8e}")
print(f"sigma_8 = {sigma_clanak[7]:.8e}")


# ------------------------------------------------------------
# 14. Usporedba prvih šest vrijednosti s člankom
# ------------------------------------------------------------

print("\nUSPOREDBA POZITIVNIH HSV S IZVORNIM ČLANKOM")
print("=" * 90)

print(
    f"{'i':>3} "
    f"{'Članak':>19} "
    f"{'Float64':>19} "
    f"{'Aps. odstupanje':>22}"
)

print("-" * 90)

for i in range(6):

    odstupanje = abs(
        sigma[i] - sigma_clanak[i]
    )

    print(
        f"{i + 1:>3} "
        f"{sigma_clanak[i]:>19.8e} "
        f"{sigma[i]:>19.8e} "
        f"{odstupanje:>22.8e}"
    )


# ------------------------------------------------------------
# 15. Usporedba brojeva uvjetovanosti
# ------------------------------------------------------------

print("\nUSPOREDBA BROJEVA UVJETOVANOSTI")
print("=" * 65)

print(
    f"{'Veličina':<20} "
    f"{'Članak':>15} "
    f"{'Implementacija':>20}"
)

print(
    f"{'kappa(S_L)':<20} "
    f"{6.1:15.4f} "
    f"{info['cond_SL']:20.4f}"
)

print(
    f"{'kappa(S_R)':<20} "
    f"{6.1:15.4f} "
    f"{info['cond_SR']:20.4f}"
)


# ------------------------------------------------------------
# 16. Usporedba teorijskih granica pogreške
# ------------------------------------------------------------

print("\nUSPOREDBA TEORIJSKIH GRANICA POGREŠKE")
print("=" * 75)

print(
    f"{'Implementacija (Float64):':<45}"
    f"{teorijska_granica:.12e}"
)

print(
    f"{'Referentna vrijednost (mpmath):':<45}"
    f"{granica_mp:.12e}"
)

# Granica navedena u članku odnosi se na r = 4.

if r == 4:

    print(
        f"{'Izvorni članak:':<45}"
        f"{granica_clanak:.12e}"
    )

print(
    f"{'Numerička procjena H_inf pogreške:':<45}"
    f"{pogreska:.12e}"
)


# ------------------------------------------------------------
# 17. Relativna odstupanja teorijskih granica
# ------------------------------------------------------------

print("\nRelativna odstupanja teorijskih granica:")

if granica_mp > 0:

    odstupanje_mp = (
        abs(teorijska_granica - granica_mp)
        / granica_mp * 100
    )

    print(
        f"Float64 u odnosu na mpmath: "
        f"{odstupanje_mp:.6f} %"
    )

if r == 4:

    odstupanje_clanak = (
        abs(teorijska_granica - granica_clanak)
        / granica_clanak * 100
    )

    odstupanje_clanak_mp = (
        abs(granica_clanak - granica_mp)
        / granica_mp * 100
    )

    print(
        f"Float64 u odnosu na članak: "
        f"{odstupanje_clanak:.6f} %"
    )

    print(
        f"Članak u odnosu na mpmath: "
        f"{odstupanje_clanak_mp:.6f} %"
    )


# ------------------------------------------------------------
# 18. Usporedba pogreške s referentnom granicom
# ------------------------------------------------------------

print(
    "\nProcijenjena pogreška unutar "
    "referentne teorijske granice:"
)

print(bool(pogreska <= granica_mp))

if granica_mp > 0:

    print(
        "\nOmjer procijenjene pogreške "
        "i referentne teorijske granice:"
    )

    print(f"{pogreska / granica_mp:.8f}")


# ------------------------------------------------------------
# 19. Osnovne provjere
# ------------------------------------------------------------

assert Ar.shape == (r, r)
assert Br.shape == (r, B.shape[1])
assert Cr.shape == (C.shape[0], r)
assert np.array_equal(Dr, D)

assert np.allclose(
    S_L.T @ S_R,
    np.eye(r),
    atol=1e-10,
    rtol=0
)

assert stabilnost

print("\nSve osnovne provjere uspješno su prošle.")


# ============================================================
# GRAFIČKI PRIKAZ REZULTATA
# ============================================================

# Direktorij za spremanje grafova.
# Mapa se stvara uz ovu Python datoteku.

mapa = Path(__file__).resolve().parent / "grafovi"
mapa.mkdir(exist_ok=True)


# ------------------------------------------------------------
# GRAF 1: Hankelove singularne vrijednosti
# ------------------------------------------------------------

indeksi = np.arange(1, len(sigma) + 1)

zadrzane = (
    (indeksi <= r)
    & (sigma > 0)
)

odbacene = (
    (indeksi > r)
    & (indeksi <= 6)
    & (sigma > 0)
)

numericki_sum = (
    (indeksi > 6)
    & (sigma > 0)
)

plt.figure(figsize=(8, 5))

plt.semilogy(
    indeksi[zadrzane],
    sigma[zadrzane],
    "o-",
    linewidth=1.8,
    label="Zadržane vrijednosti"
)

plt.semilogy(
    indeksi[odbacene],
    sigma[odbacene],
    "o--",
    linewidth=1.8,
    label="Odbačene pozitivne HSV"
)

if np.any(numericki_sum):

    plt.semilogy(
        indeksi[numericki_sum],
        sigma[numericki_sum],
        "x",
        markersize=8,
        color="gray",
        label="Numerički šum"
    )

plt.axvline(
    r + 0.5,
    color="black",
    linestyle=":",
    label=f"Red redukcije r = {r}"
)

plt.axvline(
    6.5,
    color="gray",
    linestyle="--",
    alpha=0.7,
    label="Granica egzaktno pozitivnih HSV"
)

plt.xlabel(r"Indeks $i$")
plt.ylabel(r"$\sigma_i$")

plt.title(
    "Hankelove singularne vrijednosti (Float64)"
)

plt.xticks(indeksi)

plt.grid(
    True,
    which="major",
    alpha=0.25
)

plt.legend()
plt.tight_layout()

plt.savefig(
    mapa / "hankelove_singularne_vrijednosti.pdf",
    bbox_inches="tight"
)

plt.close()

print("\nGraf 1 uspješno je spremljen.")


# ------------------------------------------------------------
# GRAF 2: Frekvencijski odziv
# ------------------------------------------------------------

omega_graf = np.logspace(-4, 4, 2000)

G = freq_response(
    A, B, C, D, omega_graf
)

Gr = freq_response(
    Ar, Br, Cr, Dr, omega_graf
)

odziv_G = np.linalg.norm(
    G, ord=2, axis=(1, 2)
)

odziv_Gr = np.linalg.norm(
    Gr, ord=2, axis=(1, 2)
)

plt.figure(figsize=(8, 5))

plt.loglog(
    omega_graf,
    odziv_G,
    linewidth=2,
    label=f"Izvorni sustav (n = {A.shape[0]})"
)

plt.loglog(
    omega_graf,
    odziv_Gr,
    "--",
    linewidth=2,
    label=f"Reducirani sustav (r = {r})"
)

plt.xlabel(
    r"Kružna frekvencija $\omega$ [rad/s]"
)

plt.ylabel(
    r"Najveća singularna vrijednost $\sigma_{\max}$"
)

plt.title("Usporedba frekvencijskih odziva")

plt.grid(
    True,
    which="major",
    alpha=0.25
)

plt.legend()
plt.tight_layout()

plt.savefig(
    mapa / "frekvencijski_odziv.pdf",
    bbox_inches="tight"
)

plt.close()

print("Graf 2 uspješno je spremljen.")


# ------------------------------------------------------------
# GRAF 3: Pogreška redukcije
# ------------------------------------------------------------

pogreska_frekvencije = np.linalg.norm(
    G - Gr,
    ord=2,
    axis=(1, 2)
)

plt.figure(figsize=(8, 5))

plt.loglog(
    omega_graf,
    pogreska_frekvencije,
    linewidth=2,
    label="Pogreška Schurove redukcije"
)

if teorijska_granica > 0:

    plt.axhline(
        teorijska_granica,
        color="black",
        linestyle="--",
        label="Teorijska granica (Float64)"
    )

if granica_mp > 0:

    plt.axhline(
        granica_mp,
        color="red",
        linestyle=":",
        label="Referentna granica (mpmath)"
    )

plt.xlabel(
    r"Kružna frekvencija $\omega$ [rad/s]"
)

plt.ylabel(
    r"$\sigma_{\max}(G(i\omega)-G_r(i\omega))$"
)

plt.title(
    "Pogreška redukcije Schurovom metodom"
)

plt.grid(
    True,
    which="major",
    alpha=0.25
)

plt.legend()
plt.tight_layout()

plt.savefig(
    mapa / "pogreska_redukcije.pdf",
    bbox_inches="tight"
)

plt.close()

print("Graf 3 uspješno je spremljen.")


# ------------------------------------------------------------
# Završetak programa
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("Svi grafovi uspješno su spremljeni.")
print(f"Lokacija grafova: {mapa}")
print("Program je uspješno završio.")
print("=" * 60)