import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.linalg import eigvals
from schur import (
    schur_balanced_truncation,
    hinf_error_grid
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

n = A.shape[0]


# ------------------------------------------------------------
# 2. Referentne Hankelove singularne vrijednosti
# ------------------------------------------------------------

# Vrijednosti prethodno dobivene računanjem
# s 50 decimalnih znamenaka pomoću mpmath.
#
# Egzaktna analiza rangova pokazuje da sustav
# ima šest pozitivnih Hankelovih singularnih vrijednosti.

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

minimalni_red = 6


# ------------------------------------------------------------
# 3. Parametri numeričkog eksperimenta
# ------------------------------------------------------------

redovi = np.arange(1, minimalni_red + 1)

tol = 1e-12

omega = np.concatenate((
    [0.0],
    np.logspace(-4, 4, 2000)
))

rezultati = []

neuspjeli_redovi = []


print("ANALIZA RAZLIČITIH REDOVA REDUKCIJE")
print("=" * 75)

print(f"Red izvornog sustava: {n}")
print(f"Red minimalne realizacije: {minimalni_red}")
print(f"Promatrani redovi redukcije: {redovi}")
print(f"Numerička tolerancija: {tol:.2e}")


# ------------------------------------------------------------
# 4. Primjena Schurove metode za različite redove
# ------------------------------------------------------------

for r in redovi:

    print("\n" + "-" * 75)
    print(f"RED REDUKCIJE r = {r}")
    print("-" * 75)

    # Referentna teorijska granica pogreške.
    # Može se izračunati i kada numerička
    # implementacija ne uspije konstruirati model.

    granica_mp = 2.0 * np.sum(sigma_mp[r:])

    try:

        Ar, Br, Cr, Dr, info = schur_balanced_truncation(
            A, B, C, D,
            r=int(r),
            return_info=True,
            tol=tol
        )

        S_L = info["S_L"]
        S_R = info["S_R"]

        sigma = info["sigma"]

        # ----------------------------------------------------
        # 4.1. Provjera dimenzija reduciranog sustava
        # ----------------------------------------------------

        assert Ar.shape == (r, r)
        assert Br.shape == (r, B.shape[1])
        assert Cr.shape == (C.shape[0], r)
        assert np.array_equal(Dr, D)

        # ----------------------------------------------------
        # 4.2. Provjera stabilnosti
        # ----------------------------------------------------

        svojstvene_vrijednosti = eigvals(Ar)

        najveci_realni_dio = np.max(
            svojstvene_vrijednosti.real
        )

        stabilnost = bool(
            najveci_realni_dio < 0
        )

        # ----------------------------------------------------
        # 4.3. Odstupanje od biortogonalnosti
        # ----------------------------------------------------

        biortogonalnost = np.linalg.norm(
            S_L.T @ S_R - np.eye(r),
            2
        )

        # ----------------------------------------------------
        # 4.4. Brojevi uvjetovanosti
        # ----------------------------------------------------

        cond_SL = info["cond_SL"]
        cond_SR = info["cond_SR"]
        cond_E = info["cond_E"]

        # ----------------------------------------------------
        # 4.5. Teorijska granica u Float64
        # ----------------------------------------------------

        granica_float64 = info["error_bound"]

        # ----------------------------------------------------
        # 4.6. Numerička procjena pogreške redukcije
        # ----------------------------------------------------

        if stabilnost:

            pogreska = hinf_error_grid(
                A, B, C, D,
                Ar, Br, Cr, Dr,
                w=omega
            )

        else:

            # Za nestabilan reducirani sustav
            # ne prikazujemo rezultat kao H_inf pogrešku.

            pogreska = np.nan

        # ----------------------------------------------------
        # 4.7. Omjer pogreške i referentne granice
        # ----------------------------------------------------

        if granica_mp > 0 and stabilnost:

            omjer = pogreska / granica_mp

        else:

            omjer = np.nan

        # ----------------------------------------------------
        # 4.8. Relativno odstupanje teorijskih granica
        # ----------------------------------------------------

        if granica_mp > 0:

            odstupanje_granice = (
                abs(granica_float64 - granica_mp)
                / granica_mp * 100
            )

        else:

            odstupanje_granice = np.nan

        # ----------------------------------------------------
        # 4.9. Spektralni razmak
        # ----------------------------------------------------

        spektralni_razmak = (
            sigma[r - 1] - sigma[r]
        )

        # ----------------------------------------------------
        # 4.10. Postotak smanjenja reda
        # ----------------------------------------------------

        smanjenje_reda = (
            (n - r) / n * 100
        )

        # ----------------------------------------------------
        # 4.11. Spremanje rezultata
        # ----------------------------------------------------

        rezultati.append({
            "r": r,
            "pogreska": pogreska,
            "granica_float64": granica_float64,
            "granica_mp": granica_mp,
            "omjer": omjer,
            "odstupanje_granice": odstupanje_granice,
            "cond_SL": cond_SL,
            "cond_SR": cond_SR,
            "cond_E": cond_E,
            "biortogonalnost": biortogonalnost,
            "stabilnost": stabilnost,
            "najveci_realni_dio": najveci_realni_dio,
            "spektralni_razmak": spektralni_razmak,
            "smanjenje_reda": smanjenje_reda
        })

        # ----------------------------------------------------
        # 4.12. Ispis rezultata za pojedini red
        # ----------------------------------------------------

        print(f"Smanjenje reda: {smanjenje_reda:.2f} %")

        print(f"Stabilnost: {stabilnost}")

        print(
            "Najveći realni dio svojstvenih vrijednosti: "
            f"{najveci_realni_dio:.8e}"
        )

        print(f"kappa(S_L): {cond_SL:.8e}")
        print(f"kappa(S_R): {cond_SR:.8e}")
        print(f"kappa(E_BIG): {cond_E:.8e}")

        print(
            "Odstupanje od biortogonalnosti: "
            f"{biortogonalnost:.8e}"
        )

        print(
            "Spektralni razmak HSV: "
            f"{spektralni_razmak:.8e}"
        )

        print(
            "Numerička procjena H_inf pogreške: "
            f"{pogreska:.8e}"
        )

        print(
            "Teorijska granica (Float64): "
            f"{granica_float64:.8e}"
        )

        print(
            "Referentna teorijska granica (mpmath): "
            f"{granica_mp:.8e}"
        )

        if granica_mp > 0 and stabilnost:

            print(
                "Omjer pogreške i referentne granice: "
                f"{omjer:.8f}"
            )

            print(
                "Procijenjena pogreška unutar "
                "referentne granice: "
                f"{bool(pogreska <= granica_mp)}"
            )

    except (ValueError, RuntimeError, np.linalg.LinAlgError) as greska:

        # Numerički nedopušteni redovi ne prekidaju
        # izvršavanje cijelog eksperimenta.

        neuspjeli_redovi.append({
            "r": r,
            "razlog": str(greska),
            "granica_mp": granica_mp
        })

        print("Redukcija nije uspješno provedena.")

        print(f"Razlog: {greska}")

        print(
            "Referentna teorijska granica: "
            f"{granica_mp:.8e}"
        )


# ------------------------------------------------------------
# 5. Tablični prikaz pogrešaka redukcije
# ------------------------------------------------------------

print("\nUSPOREDBA POGREŠAKA REDUKCIJE")
print("=" * 100)

print(
    f"{'r':>3} "
    f"{'H_inf pogreška':>19} "
    f"{'Granica Float64':>19} "
    f"{'Granica mpmath':>19} "
    f"{'Omjer':>12} "
    f"{'Stabilnost':>12}"
)

print("-" * 100)

for rez in rezultati:

    print(
        f"{rez['r']:>3} "
        f"{rez['pogreska']:>19.8e} "
        f"{rez['granica_float64']:>19.8e} "
        f"{rez['granica_mp']:>19.8e} "
        f"{rez['omjer']:>12.6f} "
        f"{'DA' if rez['stabilnost'] else 'NE':>12}"
    )


# ------------------------------------------------------------
# 6. Tablični prikaz brojeva uvjetovanosti
# ------------------------------------------------------------

print("\nUSPOREDBA BROJEVA UVJETOVANOSTI")
print("=" * 85)

print(
    f"{'r':>3} "
    f"{'kappa(S_L)':>18} "
    f"{'kappa(S_R)':>18} "
    f"{'kappa(E_BIG)':>18} "
    f"{'Biortogonalnost':>20}"
)

print("-" * 85)

for rez in rezultati:

    print(
        f"{rez['r']:>3} "
        f"{rez['cond_SL']:>18.8e} "
        f"{rez['cond_SR']:>18.8e} "
        f"{rez['cond_E']:>18.8e} "
        f"{rez['biortogonalnost']:>20.8e}"
    )


# ------------------------------------------------------------
# 7. Tablični prikaz stabilnosti i spektralnog razmaka
# ------------------------------------------------------------

print("\nUSPOREDBA STABILNOSTI I SPEKTRALNOG RAZMAKA")
print("=" * 85)

print(
    f"{'r':>3} "
    f"{'Smanjenje (%)':>16} "
    f"{'Max Re(lambda)':>20} "
    f"{'Spektralni razmak':>20} "
    f"{'Stabilnost':>12}"
)

print("-" * 85)

for rez in rezultati:

    print(
        f"{rez['r']:>3} "
        f"{rez['smanjenje_reda']:>16.2f} "
        f"{rez['najveci_realni_dio']:>20.8e} "
        f"{rez['spektralni_razmak']:>20.8e} "
        f"{'DA' if rez['stabilnost'] else 'NE':>12}"
    )


# ------------------------------------------------------------
# 8. Usporedba teorijskih granica
# ------------------------------------------------------------

print("\nRELATIVNA ODSTUPANJA TEORIJSKIH GRANICA")
print("=" * 65)

print(
    f"{'r':>3} "
    f"{'Float64':>18} "
    f"{'mpmath':>18} "
    f"{'Odstupanje (%)':>20}"
)

print("-" * 65)

for rez in rezultati:

    print(
        f"{rez['r']:>3} "
        f"{rez['granica_float64']:>18.8e} "
        f"{rez['granica_mp']:>18.8e} "
        f"{rez['odstupanje_granice']:>20.8e}"
    )


# ------------------------------------------------------------
# 9. Numerički nedopušteni redovi redukcije
# ------------------------------------------------------------

print("\nNUMERIČKI NEDOPUŠTENI REDOVI REDUKCIJE")
print("=" * 75)

if neuspjeli_redovi:

    for rez in neuspjeli_redovi:

        print(f"\nr = {rez['r']}")

        print(f"Razlog: {rez['razlog']}")

        print(
            "Referentna teorijska granica: "
            f"{rez['granica_mp']:.8e}"
        )

else:

    print("Svi promatrani redovi uspješno su reducirani.")


# ============================================================
# GRAFIČKI PRIKAZ REZULTATA
# ============================================================

mapa = Path(__file__).resolve().parent / "grafovi"

mapa.mkdir(exist_ok=True)


# ------------------------------------------------------------
# 10. Priprema podataka za grafove
# ------------------------------------------------------------

# Za neuspjele redove koristimo NaN kako grafovi
# ne bi povezivali nepostojeće numeričke rezultate.

uspjesni_redovi = {
    int(rez["r"]): rez
    for rez in rezultati
}


def dohvati_rezultate(kljuc):

    return np.array([
        uspjesni_redovi[int(r)][kljuc]
        if int(r) in uspjesni_redovi
        else np.nan
        for r in redovi
    ], dtype=float)


pogreske = dohvati_rezultate("pogreska")

granice_float64 = dohvati_rezultate(
    "granica_float64"
)

granice_mp = np.array([
    2.0 * np.sum(sigma_mp[r:])
    for r in redovi
])

cond_SL = dohvati_rezultate("cond_SL")
cond_SR = dohvati_rezultate("cond_SR")
cond_E = dohvati_rezultate("cond_E")

biortogonalnosti = dohvati_rezultate(
    "biortogonalnost"
)

neuspjeli = [
    rez["r"]
    for rez in neuspjeli_redovi
]


# Nulte vrijednosti ne mogu se prikazati
# na logaritamskoj skali.

def pozitivne_vrijednosti(vrijednosti):

    return np.where(
        vrijednosti > 0,
        vrijednosti,
        np.nan
    )


# ------------------------------------------------------------
# GRAF 1: Utjecaj reda redukcije na pogrešku
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.semilogy(
    redovi,
    pozitivne_vrijednosti(pogreske),
    "o-",
    linewidth=2,
    markersize=6,
    label="Numerička procjena pogreške"
)

plt.semilogy(
    redovi,
    pozitivne_vrijednosti(granice_float64),
    "s--",
    linewidth=1.8,
    markersize=6,
    label="Teorijska granica (Float64)"
)

plt.semilogy(
    redovi,
    pozitivne_vrijednosti(granice_mp),
    "x:",
    linewidth=2,
    markersize=8,
    label="Referentna granica (mpmath)"
)

# Red redukcije korišten u izvornom članku.

plt.axvline(
    4,
    color="gray",
    linestyle=":",
    alpha=0.7,
    label="Red redukcije iz članka"
)

# Označavanje redova za koje algoritam nije
# uspješno konstruirao reducirani model.

for i, r in enumerate(neuspjeli):

    plt.axvspan(
        r - 0.2,
        r + 0.2,
        color="gray",
        alpha=0.15,
        label="Numerički odbijen red" if i == 0 else None
    )

plt.xlabel(r"Red reduciranog modela $r$")

plt.ylabel("Pogreška redukcije")

plt.title(
    "Utjecaj reda redukcije na pogrešku"
)

plt.xticks(redovi)

plt.grid(
    True,
    which="major",
    alpha=0.25
)

plt.legend()
plt.tight_layout()

plt.savefig(
    mapa / "analiza_redova_pogreska.pdf",
    bbox_inches="tight"
)

plt.close()

print("\nGraf 1 uspješno je spremljen.")


# ------------------------------------------------------------
# GRAF 2: Utjecaj reda redukcije na uvjetovanost
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.semilogy(
    redovi,
    pozitivne_vrijednosti(cond_SL),
    "o-",
    linewidth=2,
    markersize=7,
    label=r"$\kappa_2(S_L)$"
)

plt.semilogy(
    redovi,
    pozitivne_vrijednosti(cond_SR),
    "x--",
    linewidth=1.8,
    markersize=8,
    label=r"$\kappa_2(S_R)$"
)

plt.semilogy(
    redovi,
    pozitivne_vrijednosti(cond_E),
    "s-.",
    linewidth=1.8,
    markersize=6,
    label=r"$\kappa_2(E_{\mathrm{BIG}})$"
)

plt.axvline(
    4,
    color="gray",
    linestyle=":",
    alpha=0.7,
    label="Red redukcije iz članka"
)

for i, r in enumerate(neuspjeli):

    plt.axvspan(
        r - 0.2,
        r + 0.2,
        color="gray",
        alpha=0.15,
        label="Numerički odbijen red" if i == 0 else None
    )

plt.xlabel(r"Red reduciranog modela $r$")

plt.ylabel("Broj uvjetovanosti")

plt.title(
    "Utjecaj reda redukcije na uvjetovanost"
)

plt.xticks(redovi)

plt.grid(
    True,
    which="major",
    alpha=0.25
)

plt.legend()
plt.tight_layout()

plt.savefig(
    mapa / "analiza_redova_uvjetovanost.pdf",
    bbox_inches="tight"
)

plt.close()

print("Graf 2 uspješno je spremljen.")


# ------------------------------------------------------------
# GRAF 3: Utjecaj reda redukcije na biortogonalnost
# ------------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.semilogy(
    redovi,
    pozitivne_vrijednosti(biortogonalnosti),
    "o-",
    linewidth=2,
    markersize=6,
    label="Odstupanje od biortogonalnosti"
)

# Strojni epsilon za dvostruku preciznost.

strojni_epsilon = np.finfo(float).eps

plt.axhline(
    strojni_epsilon,
    color="red",
    linestyle=":",
    label="Strojni epsilon (Float64)"
)

plt.axvline(
    4,
    color="gray",
    linestyle=":",
    alpha=0.7,
    label="Red redukcije iz članka"
)

for i, r in enumerate(neuspjeli):

    plt.axvspan(
        r - 0.2,
        r + 0.2,
        color="gray",
        alpha=0.15,
        label="Numerički odbijen red" if i == 0 else None
    )

plt.xlabel(r"Red reduciranog modela $r$")

plt.ylabel(
    r"$\|S_L^T S_R-I_r\|_2$"
)

plt.title(
    "Utjecaj reda redukcije na biortogonalnost"
)

plt.xticks(redovi)

plt.grid(
    True,
    which="major",
    alpha=0.25
)

plt.legend()
plt.tight_layout()

plt.savefig(
    mapa / "analiza_redova_biortogonalnost.pdf",
    bbox_inches="tight"
)

plt.close()

print("Graf 3 uspješno je spremljen.")


# ------------------------------------------------------------
# 11. Završetak programa
# ------------------------------------------------------------

print("\n" + "=" * 75)

print("SAŽETAK EKSPERIMENTA")

print(
    f"Broj promatranih redova: {len(redovi)}"
)

print(
    f"Broj uspješno konstruiranih modela: "
    f"{len(rezultati)}"
)

print(
    f"Broj numerički odbijenih redova: "
    f"{len(neuspjeli_redovi)}"
)

print(f"Lokacija grafova: {mapa}")

print("Program je uspješno završio.")

print("=" * 75)