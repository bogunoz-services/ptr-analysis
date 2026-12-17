import numpy as np

from domain.methods.thermal_impedance_layer import thermal_impedance_layer
from domain.models.service.ptr_parameters import PtrConfiguration


class MultilayerPtrModel:

    # W celach optymalizacyjnych model wstępnie oblicza wszystkie elementy niezależne od dopasowywanych
    #  parametrów (k2, alfa2, R32): częstotliwości, węzły całkowania Hankela,
    #  impedancję podłoża oraz wagi wynikające z rozkładu wiązki Gaussa.
    # Kształty tablic: F - liczba częstotliwości, N - liczba węzłów całkowania
    def __init__(
            self,
            frequency: np.ndarray,
            ptr_configuration: PtrConfiguration,
            n_nodes: int = 96,
            beam_divisor: float = 32.0,
            normalized_by_reference: bool = True
    ):
        self._ptr_configuration = ptr_configuration
        self._beam_divisor = beam_divisor

        omega = 2 * np.pi * frequency
        # UWAGA 1: omega jako kolumna (F, 1), żeby wraz z lam (N,) dawała (F, N).
        # Bez [:, None] kod działa tylko przypadkiem, gdy F == N, a w pozostałych błąd broadcastingu
        self._i_omega = 1j * omega[:, None]

        # Węzły całkowania Hankela (kwadratura Gaussa-Legendre'a na [0, lam_max])
        # lam_max dobrano tak, aby waga Gaussa spadała do około 1e-12
        lam, weights = self._build_hankel_nodes(self._ptr_configuration.d_pump, n_nodes, beam_divisor)
        self._lam2 = lam ** 2

        # Wektor falowy cieplny warstwy 1 (stały) – niezależny od parametrów dopasowania
        self._sigma1 = np.sqrt(self._lam2 + self._i_omega / self._ptr_configuration.alfa1)

        # Impedancja podłoża (warstwa 3) – niezależna od parametrów dopasowania
        self._z_substrate = 1.0 / (self._ptr_configuration.k3 * np.sqrt(self._lam2 + self._i_omega / self._ptr_configuration.alfa3))

        # Wagi całkowania: (Q / 2π) * w * λ * exp(-(λ * d_pump)² / beam_divisor)
        self._weights = (self._ptr_configuration.Q / (2.0 * np.pi)) * weights * lam * np.exp(
            -(lam * self._ptr_configuration.d_pump) ** 2 / beam_divisor
        )

        # Dane podzielone przez próbkę referencyjną (półnieskończone ciało, |θ_ref| ~ 1/sqrt(f))
        # odpowiadają θ * sqrt(f). Stała skala i faza są wchłaniane przez A i phi
        frequency = np.asarray(frequency, dtype=float)
        self._reference_scale = np.sqrt(frequency) if normalized_by_reference else np.ones_like(frequency)

    @staticmethod
    # Węzły i wagi kwadratury Gaussa-Legendre'a przekształcone na przedział [0, lam_max].
    def _build_hankel_nodes(d_pump, n_nodes, beam_divisor):
        lam_max = np.sqrt(beam_divisor * np.log(1e12)) / d_pump
        x, w = np.polynomial.legendre.leggauss(n_nodes)
        lam = 0.5 * lam_max * (x + 1.0)
        weights = 0.5 * lam_max * w
        return lam, weights

    # Wektor falowy cieplny dopasowywanej warstwy 2, uwzględniający anizotropię.
    # alfa2 ma kształt (..., 1, 1), więc wynik to (..., F, N)
    def _sigma2(self, alfa2):
        # Anizotropia = k_radial / k_cross; mnoży wyłącznie składnik radialny
        return np.sqrt(self._ptr_configuration.anisotropy * self._lam2 + self._i_omega / alfa2)

    # Temperatura powierzchni θ(ω) dla jednego lub wielu zestawów parametrów.
    # k2, alfa2, r32: skalary albo tablice (M,). Wynik: (F,) albo (M, F)
    def surface_temperature(self, k2, alfa2, r32) -> np.ndarray:
        cfg = self._ptr_configuration

        # UWAGA 2: osie na końcu, żeby zestawy parametrów (M) mogły liczyć się naraz.
        # Skalar daje kształt (1, 1), tablica (M,) daje (M, 1, 1)
        k2, alfa2, r32 = (np.asarray(v, dtype=float)[..., None, None] for v in (k2, alfa2, r32))

        # Kaskada impedancji: podłoże → interfejs R32 → warstwa 2 → interfejs R21 → warstwa 1
        z = thermal_impedance_layer(self._z_substrate + r32, self._sigma2(alfa2), k2, cfg.l2)
        z = thermal_impedance_layer(z + cfg.r21, self._sigma1, cfg.k1, cfg.l1)

        # Całka Hankela → temperatura powierzchni (razy sqrt(f), jeśli dane są znormalizowane referencją)
        return (z @ self._weights) * self._reference_scale

    # log_parameters: [log_k2, log_alfa2, log_r32] albo tablica (M, 3)
    # Przyjmuje tablicę, a nie ResidualPoints, bo least_squares i szukanie punktów startowych
    # operują na wektorach, a tylko tablica pozwala policzyć wiele zestawów w jednym wywołaniu
    def __call__(self, log_parameters) -> np.ndarray:
        p = 10 ** np.asarray(log_parameters, dtype=float)
        return self.surface_temperature(p[..., 0], p[..., 1], p[..., 2])