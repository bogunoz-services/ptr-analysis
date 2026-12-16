import numpy as np

from domain.models.analysis.residual_points import ResidualPoints
from domain.models.service.ptr_parameters import PtrConfiguration
from domain.models.service.ptr_result import PtrResult
from domain.ports.ptr_analysis import PtrAnalysis
from domain.ports.start_points import StartPointsFinder
from infrastructure.ptr.multilayer_ptr_model import MultilayerPtrModel
from scipy.optimize import least_squares


def _wrap(angle):
    return np.angle(np.exp(1j * angle))


def r_squared(measured, residual):
    ss_tot = np.sum((measured - measured.mean()) ** 2)
    return float(1.0 - np.sum(residual ** 2) / ss_tot) if ss_tot > 0 else float("nan")

LOWER = np.log10([0.05, 1e-7, 1e-9])
UPPER = np.log10([15.0, 1e-5, 1e-6])

class MultilayerPtrAnalysis(PtrAnalysis):

    # start_finder jest wymagany: bez niego nie ma skąd wziąć punktów startowych
    def __init__(
            self,
            start_finder: StartPointsFinder,
            ptr_configuration: PtrConfiguration,
            f_scale: float = 0.05,
            normalized_by_reference: bool = True
    ):
        self._start_finder = start_finder
        self._ptr_configuration = ptr_configuration
        # True, gdy dane zostały podzielone przez próbkę referencyjną (model dostaje wtedy czynnik sqrt(f))
        self._normalized_by_reference = normalized_by_reference
        # Mówi od jakiego błędu punkt traktowany jest jak odstający
        self._f_scale = f_scale

        # Ustalenie dolnych i górnych grani pozwoli to na uniknięcie minimów lokalnych
        keep = [0, 2] if ptr_configuration.rho_c else [0, 1, 2]
        self._lower, self._upper = LOWER[keep], UPPER[keep]
        self._n_p = len(keep)

    # [log_k2, log_r32] -> [log_k2, log_alfa2, log_r32]
    def _expand(self, p):
        if self._ptr_configuration.rho_c is None:
            return p
        return np.stack([p[..., 0], p[..., 0] - np.log10(self._ptr_configuration.rho_c), p[..., 1]], axis=-1)

    def ptr_analysis(
            self,
            frequency: np.ndarray,  # Hz
            experiment_amplitude: np.ndarray,
            experiment_phase: np.ndarray,  # deg
            n_starts: int = 3,
    ) -> PtrResult:
        frequency = np.asarray(frequency, dtype=float)
        experiment_amplitude = np.asarray(experiment_amplitude, dtype=float)
        experiment_phase = np.asarray(experiment_phase, dtype=float)
        phase = np.deg2rad(experiment_phase)
        model = MultilayerPtrModel(frequency, self._ptr_configuration,
                                   normalized_by_reference=self._normalized_by_reference)

        n_p = self._n_p
        expand = self._expand

        # 1. Zdefiniowanie funkcji odpowiadającej za oszacowanie A i phi (odporne na odstające punkty)
        #    theta: zespolona temperatura powierzchni, (F,) albo (M, F)
        def scale_and_phase(theta: np.ndarray):
            a = np.median(experiment_amplitude / np.abs(theta), axis=-1, keepdims=True)
            diff = np.angle(theta) - phase
            phi = np.angle(np.mean(np.exp(1j * diff), axis=-1, keepdims=True))
            return a, phi, diff

        # 2. Koszt dla wielu zestawów [log_k2, log_alfa2, log_r32] naraz (do przeszukiwania przestrzeni).
        #    A i phi są tu szacowane wprost z danych, więc przestrzeń ma tylko 3 wymiary
        def screening_cost(points: np.ndarray):
            # Model wylicza temperature powierzchni theta
            theta = model(expand(points))

            a, phi, diff = scale_and_phase(theta)
            r = np.concatenate([a * np.abs(theta) / experiment_amplitude - 1.0, _wrap(diff - phi)], axis=-1)
            z = (r / self._f_scale) ** 2
            # ta sama funkcja straty co soft_l1 w least_squares
            return np.sum(np.sqrt(1.0 + z) - 1.0, axis=-1)

        # 3. Wektor reszt dla least_squares: błąd względny amplitudy i zawinięty błąd fazy
        # x = [log_k2, log_alfa2, log_r32, log_A, phi]
        def residuals(x):
            theta = model(expand(x[:n_p]))
            return np.concatenate([
                10 ** x[n_p] * np.abs(theta) / experiment_amplitude - 1.0,
                _wrap(np.angle(theta) - x[n_p + 1] - phase),
            ])

        # 4. Jakobian różnicami skończonymi. Wszystkie zaburzenia liczone w jednym wywołaniu modelu,
        #    a A i phi (kolumny 3 i 4) mają pochodne analityczne
        def jacobian(x, h=1e-6):
            theta = model(expand(x[:n_p] + np.vstack([np.zeros(n_p), h * np.eye(n_p)])))
            amp_ratio = 10 ** x[n_p] * np.abs(theta) / experiment_amplitude
            ang = np.angle(theta)
            n = len(frequency)
            jac = np.zeros((2 * n, n_p + 2))
            jac[:n, :n_p] = ((amp_ratio[1:] - amp_ratio[0]) / h).T
            jac[n:, :n_p] = (_wrap(ang[1:] - ang[0]) / h).T
            jac[:n, n_p] = np.log(10) * amp_ratio[0]
            jac[n:, n_p + 1] = -1.0
            return jac

        # 5. Znalezienie punktów startowych dla algorytmu
        starts = self._start_finder.find(screening_cost, self._lower, self._upper, n_starts)

        # 6. Dokładne dopasowanie z każdego punktu startowego
        #    Do x0 dokładamy A i phi oszacowane z danych
        solutions = []
        for start in starts:
            a0, phi0, _ = scale_and_phase(model(expand(start)))
            x0 = np.r_[start, np.log10(a0.item()), phi0.item()]
            solutions.append(least_squares(
                residuals, x0, jac=jacobian,
                bounds=(np.r_[self._lower, -np.inf, -2 * np.pi], np.r_[self._upper, np.inf, 2 * np.pi]),
                loss="soft_l1",  # odstające punkty mają mniejszy wpływ
                f_scale=self._f_scale,
                ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=200,
            ))

        # 7. Wybór rozwiązania o najmniejszym koszcie
        best = min(solutions, key=lambda s: s.cost)
        p_full = expand(best.x[:n_p])
        log_k2, log_alfa2, log_r32 = p_full
        log_a, phi = best.x[n_p], best.x[n_p + 1]

        # 8. Krzywe modelu w tych samych jednostkach co pomiar
        theta = model(p_full)
        y = 10 ** log_a * np.exp(-1j * phi) * theta
        model_amplitude = np.abs(y)
        model_phase = np.angle(y)

        # 9. R2. Amplitudę ważymy przez sqrt(f), bo surowa maleje ~f^-0.5 i dawałaby R2 bliskie 1
        #    nawet dla słabego dopasowania. Fazę porównujemy po zawinięciu różnicy
        weight = np.sqrt(frequency)
        r2_amp = r_squared(experiment_amplitude * weight, (experiment_amplitude - model_amplitude) * weight)
        r2_phase = r_squared(phase, _wrap(phase - model_phase))

        # 10. Wynik
        k2 = float(10 ** log_k2)
        return PtrResult(
            k2=k2,
            k_parallel=k2 * self._ptr_configuration.anisotropy,
            alfa2=float(10 ** log_alfa2),
            r32=float(10 ** log_r32),
            residual_norm=float(best.cost),
            amplitude=model_amplitude,
            phase=np.rad2deg(model_phase),
            k3=self._ptr_configuration.k3,
            anisotropy=self._ptr_configuration.anisotropy,
            r2_amp=r2_amp,
            r2_phase=r2_phase,
            experiment_amplitude=experiment_amplitude,
            experiment_phase=experiment_phase,
            frequency=frequency,
        )