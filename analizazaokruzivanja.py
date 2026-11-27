
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.linalg import eigvals
from schur import (
    schur_balanced_truncation,
    freq_response
)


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

r = 4


# ------------------------------------------------------------
# 2. Schurova redukcija bez dodatnog zaokruživanja
# ------------------------------------------------------------

Ar, Br, Cr, Dr, info = schur_balanced_truncation(
    A, B, C, D,
    r=r,
    return_info=True
)

S_L = info["S_L"]
S_R = info["S_R"]

teorijska_granica = info["error_bound"]

# Preciznija granica dobivena pomoću mpmath
# za konkretni sustav i r = 4.

granica_precizna = 0.001869797708530624


# ------------------------------------------------------------
# 3. Frekvencijska mreža
# ------------------------------------------------------------

omega = np.concatenate((
    [0.0],
    np.logspace(-4, 4, 2000)
))

G = freq_response(
    A, B, C, D, omega
)

Gr = freq_response(
    Ar, Br, Cr, Dr, omega
)

pogreska_referentna = np.linalg.norm(
    G - Gr,
    ord=2,
    axis=(1, 2)
)

hinf_referentna = np.max(
    pogreska_referentna
)

biortogonalnost_referentna = np.linalg.norm(
    S_L.T @ S_R - np.eye(r),
    2
)

stabilnost_referentna = np.max(
    eigvals(Ar).real
)


# ------------------------------------------------------------
# 4. Referentni rezultati
# ------------------------------------------------------------

print("ANALIZA OSJETLJIVOSTI NA ZAOKRUŽIVANJE")
print("=" * 80)

print(f"Red izvornog sustava: {A.shape[0]}")
print(f"Red reduciranog sustava: {r}")

print("\nRezultati bez dodatnog zaokruživanja:")

print(
    f"Odstupanje od biortogonalnosti: "
    f"{biortogonalnost_referentna:.8e}"
)

print(
    f"Najveći realni dio svojstvenih vrijednosti: "
    f"{stabilnost_referentna:.8e}"
)

print(
    f"Numerička procjena H_inf pogreške: "
    f"{hinf_referentna:.8e}"
)

print(
    f"Teorijska granica: "
    f"{teorijska_granica:.8e}"
)


# ------------------------------------------------------------
# 5. Zaokruživanje projekcijskih matrica
# ------------------------------------------------------------

decimalna_mjesta = [2, 3, 4, 6, 8]

rezultati = []

print("\nREZULTATI ZAOKRUŽIVANJA")
print("=" * 100)

print(
    f"{'Decimale':>10} "
    f"{'Biortog.':>15} "
    f"{'Max Re(lambda)':>17} "
    f"{'Stabilan':>10} "
    f"{'Pogreška':>15} "
    f"{'Omjer':>12}"
)

print("-" * 100)

for d in decimalna_mjesta:

    # Zaokružene projekcijske matrice

    S_L_z = np.round(S_L, decimals=d)
    S_R_z = np.round(S_R, decimals=d)

    # Odstupanje od biortogonalnosti

    biortogonalnost = np.linalg.norm(
        S_L_z.T @ S_R_z - np.eye(r),
        2
    )

    # Konstrukcija reduciranog modela
    # bez ponovne biortogonalizacije

    Ar_z = S_L_z.T @ A @ S_R_z
    Br_z = S_L_z.T @ B
    Cr_z = C @ S_R_z
    Dr_z = D.copy()

    # Provjera stabilnosti

    najveci_realni_dio = np.max(
        eigvals(Ar_z).real
    )

    stabilan = bool(
        najveci_realni_dio < 0
    )

    # Frekvencijski odziv zaokruženog modela

    Gr_z = freq_response(
        Ar_z, Br_z, Cr_z, Dr_z, omega
    )

    pogreska_frekvencije = np.linalg.norm(
        G - Gr_z,
        ord=2,
        axis=(1, 2)
    )

    # Za nestabilan model ne interpretiramo
    # maksimum na mreži kao H_inf normu.

    if stabilan:

        hinf = np.max(
            pogreska_frekvencije
        )

        omjer = hinf / hinf_referentna

        relativna_promjena = (
            (hinf - hinf_referentna)
            / hinf_referentna * 100
        )

    else:

        hinf = np.nan
        omjer = np.nan
        relativna_promjena = np.nan

    rezultati.append({
        "decimale": d,
        "biortogonalnost": biortogonalnost,
        "najveci_realni_dio": najveci_realni_dio,
        "stabilan": stabilan,
        "hinf": hinf,
        "omjer": omjer,
        "relativna_promjena": relativna_promjena,
        "pogreska_frekvencije": pogreska_frekvencije
    })

    print(
        f"{d:10d} "
        f"{biortogonalnost:15.8e} "
        f"{najveci_realni_dio:17.8e} "
        f"{str(stabilan):>10} "
        f"{hinf:15.8e} "
        f"{omjer:12.4f}"
    )


# ------------------------------------------------------------
# 6. Relativna promjena pogreške
# ------------------------------------------------------------

print("\nRELATIVNA PROMJENA POGREŠKE")
print("=" * 60)

for rezultat in rezultati:

    d = rezultat["decimale"]
    promjena = rezultat["relativna_promjena"]

    print(
        f"{d} decimalnih mjesta: "
        f"{promjena:+.6f} %"
    )


# ------------------------------------------------------------
# 7. Direktorij za spremanje grafova
# ------------------------------------------------------------

mapa = Path(__file__).resolve().parent / "grafovi"
mapa.mkdir(exist_ok=True)


# ------------------------------------------------------------
# GRAF 1: Odstupanje od biortogonalnosti
# ------------------------------------------------------------

biortogonalnosti = [
    rezultat["biortogonalnost"]
    for rezultat in rezultati
]

plt.figure(figsize=(8, 5))

plt.semilogy(
    decimalna_mjesta,
    biortogonalnosti,
    "o-",
    linewidth=2,
    label="Zaokružene projekcijske matrice"
)

plt.axhline(
    biortogonalnost_referentna,
    color="black",
    linestyle="--",
    label="Bez dodatnog zaokruživanja"
)

plt.xlabel("Broj decimalnih mjesta")

plt.ylabel(
    r"$\|\widehat S_L^T\widehat S_R-I_r\|_2$"
)

plt.title(
    "Utjecaj zaokruživanja na biortogonalnost"
)

plt.xticks(decimalna_mjesta)
plt.grid(True, which="major", alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    mapa / "zaokruzivanje_biortogonalnost.pdf",
    bbox_inches="tight"
)

plt.close()


# ------------------------------------------------------------
# GRAF 2: Utjecaj zaokruživanja na pogrešku
# ------------------------------------------------------------

pogreske = [
    rezultat["hinf"]
    for rezultat in rezultati
]

plt.figure(figsize=(8, 5))

plt.semilogy(
    decimalna_mjesta,
    pogreske,
    "o-",
    linewidth=2,
    label="Zaokruženi reducirani model"
)

plt.axhline(
    hinf_referentna,
    color="black",
    linestyle="--",
    label="Bez dodatnog zaokruživanja"
)

plt.axhline(
    granica_precizna,
    color="red",
    linestyle=":",
    label="Teorijska granica nezaokružene redukcije"
)

plt.xlabel("Broj decimalnih mjesta")

plt.ylabel(
    r"Numerička procjena $\mathcal{H}_\infty$ pogreške"
)

plt.title(
    "Utjecaj zaokruživanja na pogrešku redukcije"
)

plt.xticks(decimalna_mjesta)
plt.grid(True, which="major", alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    mapa / "zaokruzivanje_pogreska.pdf",
    bbox_inches="tight"
)

plt.close()


# ------------------------------------------------------------
# GRAF 3: Pogreška u ovisnosti o frekvenciji
# ------------------------------------------------------------

pozitivne_frekvencije = omega > 0

plt.figure(figsize=(8, 5))

plt.loglog(
    omega[pozitivne_frekvencije],
    pogreska_referentna[pozitivne_frekvencije],
    color="black",
    linewidth=2,
    label="Bez dodatnog zaokruživanja"
)

for rezultat in rezultati:

    d = rezultat["decimale"]

    # Radi preglednosti prikazujemo
    # samo odabrane brojeve decimalnih mjesta.

    if d in [2, 3, 4, 6] and rezultat["stabilan"]:

        plt.loglog(
            omega[pozitivne_frekvencije],
            rezultat["pogreska_frekvencije"][
                pozitivne_frekvencije
            ],
            "--",
            linewidth=1.5,
            label=f"Zaokruživanje: {d} dec."
        )

plt.axhline(
    granica_precizna,
    color="red",
    linestyle=":",
    label="Teorijska granica nezaokružene redukcije"
)

plt.xlabel(
    r"Kružna frekvencija $\omega$ [rad/s]"
)

plt.ylabel(
    r"$\sigma_{\max}(G(i\omega)-\widehat G_r(i\omega))$"
)

plt.title(
    "Utjecaj zaokruživanja na frekvencijsku pogrešku"
)

plt.grid(True, which="major", alpha=0.25)
plt.legend()
plt.tight_layout()

plt.savefig(
    mapa / "zaokruzivanje_frekvencijska_pogreska.pdf",
    bbox_inches="tight"
)

plt.close()


# ------------------------------------------------------------
# Završetak programa
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("Analiza zaokruživanja uspješno je završena.")
print(f"Grafovi su spremljeni u: {mapa}")
print("=" * 60)
