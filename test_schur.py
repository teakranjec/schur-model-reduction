
import numpy as np
from scipy.linalg import eigvals
from schur import schurova_metoda

np.set_printoptions(precision=8, suppress=False)

# 1. Definiranje izvornog sustava

A = np.diag([-1.0, -2.0, -5.0, -10.0])

B = np.array([
    [1.0],
    [0.8],
    [0.3],
    [0.1]
])

C = np.array([
    [1.0, 0.8, 0.3, 0.1]
])

D = np.array([[0.0]])

# 2. Odabir reda reduciranog modela

r = 2

# 3. Primjena Schurove metode

Ar, Br, Cr, Dr, sigma, S_L, S_R, podaci = (
    schurova_metoda(
        A, B, C, D,
        r=r,
        medurezultati=True
    )
)

# 4. Gramianove matrice

print("Gramian upravljivosti P:")
print(podaci["P"])

print("\nGramian osmotrivosti Q:")
print(podaci["Q"])

# 5. Hankelove singularne vrijednosti

print("\nHankelove singularne vrijednosti:")
print(sigma)

# 6. Matrice reduciranog sustava

print("\nReducirana matrica Ar:")
print(Ar)

print("\nReducirana matrica Br:")
print(Br)

print("\nReducirana matrica Cr:")
print(Cr)

print("\nReducirana matrica Dr:")
print(Dr)

# 7. Provjera biortogonalnosti

print("\nProdukt S_L^T S_R:")
print(S_L.T @ S_R)

print("\nOdstupanje od biortogonalnosti:")
print(podaci["pogreska_biortogonalnosti"])

# 8. Provjera stabilnosti

print("\nSvojstvene vrijednosti matrice Ar:")
print(eigvals(Ar))

print("\nReducirani sustav je stabilan:")
print(podaci["stabilnost"])

# 9. Brojevi uvjetovanosti

print("\nBroj uvjetovanosti S_L:")
print(podaci["uvjetovanost_SL"])

print("\nBroj uvjetovanosti S_R:")
print(podaci["uvjetovanost_SR"])

# 10. Teorijska gornja granica pogreške

print("\nTeorijska gornja granica pogreške:")
print(podaci["teorijska_granica"])

# 11. Automatske provjere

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

assert podaci["stabilnost"]

print("\nSve osnovne provjere uspješno su prošle.")
