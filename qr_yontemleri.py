"""BMM5005 • Tam sütun ranklı gerçek matrisler için üç ince QR yöntemi.

CGS ve MGS: Giraud, Langou ve Rozložník (2005), Tablo 1.
Householder: Coulaud, Giraud ve Iannacito (2025), §3, Denklem (3.3).
Ayrıntılı kaynaklar ve varsayımlar README.md dosyasındadır.
"""

import numpy as np


class SifirPivotHatasi(np.linalg.LinAlgError):
    """Sıfır kalan vektörü birim uzunluğa getiremeyiz."""

    status = "zero_pivot_before_normalization"

    def __init__(self, j):
        self.sutun = j + 1
        super().__init__(f"{self.sutun}. sütunda kalan vektörün normu sıfır.")


def _girdi(A):
    """m >= n koşulunu denetle, orijinal girdiyi değiştirme."""
    A = np.asarray(A)
    if A.ndim != 2 or A.shape[1] == 0 or A.shape[0] < A.shape[1]:
        raise ValueError("En az bir sütun ve m >= n gereklidir.")
    if A.dtype.kind not in "iuf":
        raise TypeError("Girdi gerçek sayılardan oluşmalıdır.")
    A = np.asarray(A, dtype=np.float64)
    if not np.isfinite(A).all():
        raise FloatingPointError("A içinde NaN veya sonsuz değer var.")
    return A


def _uzunluk(x, j):
    """Ölçekleyerek Öklid normunu hesapla. Sadece tam sıfırda dur."""
    olcek = np.max(np.abs(x))
    if olcek == 0:
        raise SifirPivotHatasi(j)
    if not np.isfinite(olcek):
        raise FloatingPointError(f"{j + 1}. sütunda sonlu olmayan değer.")
    # Önce en büyük bileşene bölmek, kare alırken taşma riskini azaltır.
    norm = olcek * np.linalg.norm(x / olcek)
    if not np.isfinite(norm):
        raise FloatingPointError(f"{j + 1}. sütunun normu sonlu değil.")
    return norm


def cgs(A):
    """Klasik Gram–Schmidt. Katsayılar başlangıç sütunundan hesaplanır."""
    A = _girdi(A)
    m, n = A.shape
    Q = np.zeros((m, n), order="F")
    R = np.zeros((n, n))

    for j in range(n):
        a = A[:, j]                  # Orijinal sütun, salt okunur kullanılır.
        v = a.copy()                 # Çıkarmaları ayrı bir vektörde yap.
        for i in range(j):
            q = Q[:, i]
            R[i, j] = q @ a          # CGS her defasında a'yı kullanır.
            v -= R[i, j] * q

        R[j, j] = _uzunluk(v, j)
        Q[:, j] = v / R[j, j]

    return Q, R


def mgs(A):
    """Değiştirilmiş Gram–Schmidt. Katsayılar kalan vektörden hesaplanır."""
    A = _girdi(A)
    m, n = A.shape
    Q = np.zeros((m, n), order="F")
    R = np.zeros((n, n))

    for j in range(n):
        v = A[:, j].copy()
        for i in range(j):
            q = Q[:, i]
            R[i, j] = q @ v          # Önceki çıkarmaların sonucunu kullan.
            v -= R[i, j] * q

        R[j, j] = _uzunluk(v, j)
        Q[:, j] = v / R[j, j]

    return Q, R


def _yansit(blok, u):
    """Birim u için H = I - 2uuᵀ. H'yi saklamadan H @ blok hesapla."""
    katsayilar = u @ blok
    blok -= np.outer(u, 2.0 * katsayilar)


def householder(A):
    """Yansıma vektörlerini sakla ve ters sırada uygulayarak ince Q üret."""
    A = _girdi(A)
    m, n = A.shape
    B = A.copy(order="F")
    yansimalar = []

    for k in range(n):
        x = B[k:, k]
        uzunluk = _uzunluk(x, k)
        if not np.any(x[1:]):        # Köşegen altı zaten sıfır.
            continue

        # x[0] sıfır olduğunda işaret +1 alınır.
        isaret = 1.0 if x[0] >= 0 else -1.0
        alfa = -isaret * uzunluk
        # v = x - alfa * e1 ile aynı yönde, ölçeklenmiş bir vektör.
        u = x / uzunluk
        u[0] += isaret
        u /= _uzunluk(u, k)
        yansimalar.append((k, u))

        # Hx = alfa * e1 biliniyor. Yalnız sağdaki sütunlar güncellenir.
        if k + 1 < n:
            _yansit(B[k:, k + 1:], u)
        B[k, k] = alfa
        B[k + 1:, k] = 0.0

    R = B[:n, :].copy()
    # İnce Q için birim matrisin ilk n sütunu yeterli.
    Q = np.eye(m, n, dtype=np.float64, order="F")
    for k, u in reversed(yansimalar):
        _yansit(Q[k:, k:], u)
    if not (np.isfinite(Q).all() and np.isfinite(R).all()):
        raise FloatingPointError("Householder sonucunda sonlu olmayan değer.")
    return Q, R


YONTEMLER = {"CGS": cgs, "MGS": mgs, "Householder": householder}
