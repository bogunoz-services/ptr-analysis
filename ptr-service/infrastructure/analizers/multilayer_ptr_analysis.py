import numpy as np

from domain.methods.transfer_matrix import thermal_wavevector, layer_transfer_matrix, interface_matrix
from domain.models.analysis.residual_points import ResidualPoints
from domain.models.analysis.residual_result import ResidualResult
from domain.models.analysis.simulation_parameters import SimulationParameters
from domain.models.service.ptr_parameters import PtrConfiguration
from domain.models.service.ptr_result import PtrResult
from domain.ports.ptr_analysis import PtrAnalysis
from scipy.integrate import quad
from scipy.optimize import least_squares


class MultilayerPtrAnalysis(PtrAnalysis):

    def ptr_residual(
            self,
            starting_points: ResidualPoints,
            frequency: np.ndarray,  # w kHz
            experiment_phases: np.ndarray,  # Deg
            experiment_amplitude: np.ndarray,
            ptr_configuration: PtrConfiguration
    ) -> ResidualResult:

        k2 = 10 ** starting_points.log_k2
        alfa2 = 10 ** starting_points.log_alfa2
        r32 = 10 ** starting_points.log_r32
        a = 10 ** starting_points.logA

        omega = 2 * np.pi * frequency

        theta_surface = np.array(
            [
                self.simulate_single_frequency(
                    parameters=SimulationParameters(
                        omega=w,
                        k2=k2,
                        alfa2=alfa2,
                        r32=r32,
                    ),
                    ptr_configuration=ptr_configuration,
                )
                for w in omega
            ],
            dtype=np.complex128,
        )

        norm_factor = a * np.exp(-1j * starting_points.phi) * np.sqrt(frequency)
        y_norm = theta_surface * norm_factor

        amplitude = (np.abs(y_norm) - experiment_amplitude) / (experiment_amplitude + 1e-12)
        phase_difference = np.angle(y_norm) - experiment_phases # Pytanie czy dobrze to licze faza jest w stopniach
        phase = np.arctan2(np.sin(phase_difference), np.cos(phase_difference))

        return ResidualResult(
            calculated_amplitude=amplitude,
            calculated_phase=phase,
            k2=k2,
            alfa2=alfa2,
            r32=r32,
            a=a,
        )


    def simulate_single_frequency(
            self,
            parameters: SimulationParameters,
            ptr_configuration: PtrConfiguration
    ) -> complex:

        # 1. Definiujemy wewnętrzną funkcję podcałkową dla pojedynczego lambda (skalara)
        def integrand_core(lam):
            # Co do sigm to nie wiem czy dobrze to wyliczam
            sigma1 = thermal_wavevector(lam, parameters.omega, ptr_configuration.alfa1, anisotropy=1.0)
            sigma2 = thermal_wavevector(lam, parameters.omega, parameters.alfa2, anisotropy=ptr_configuration.anisotropy)
            sigma3 = thermal_wavevector(lam, parameters.omega, ptr_configuration.alfa1, anisotropy=1.0)

            m1 = layer_transfer_matrix(sigma1, ptr_configuration.k1, ptr_configuration.l1)
            m_interface_12 = interface_matrix(ptr_configuration.r21)
            m2 = layer_transfer_matrix(sigma2, parameters.k2, ptr_configuration.l2)
            m_interface_23 = interface_matrix(parameters.r32)

            m = m1 @ m_interface_12 @ m_interface_23
            y_sub = ptr_configuration.k3 * sigma3

            theta_lam = (m[0, 0] + m[0, 1] * y_sub) / (m[1, 0] + m[1, 1] * y_sub)

            # Szerokość wiązki (Beam Spot) – poprawiony dzielnik na 8 zgodnie z transformatą Hankela
            gauss = np.exp(-(lam * ptr_configuration.d_pump) ** 2 / 8)

            return theta_lam * gauss * lam

        # skad się wzieło 35
        # 2. Zakres całkowania (tam, gdzie funkcja Gaussa bezpiecznie wygasza do zera)
        lam_max = 35.0 / ptr_configuration.d_pump

        # 3. Adaptacyjne całkowanie numeryczne (Odpowiednik MATLAB quadgk)
        # Ponieważ scipy.integrate.quad nie obsługuje bezpośrednio liczb zespolonych,
        # rozbijamy całkę na część rzeczywistą (real) i urojoną (imag).
        res_real, _ = quad(lambda l: np.real(integrand_core(l)), 0, lam_max, epsabs=1e-10, epsrel=1e-10, limit=100)
        res_imag, _ = quad(lambda l: np.imag(integrand_core(l)), 0, lam_max, epsabs=1e-10, epsrel=1e-10, limit=100)

        integral = res_real + 1j * res_imag

        # Ostateczna temperatura powierzchni
        theta_surface = (-ptr_configuration.Q / (2 * np.pi)) * integral
        return theta_surface

    def ptr_analysis(
            self,
            frequency: np.ndarray,
            experiment_amplitude: np.ndarray,
            experiment_phase: np.ndarray,  # Deg
            ptr_configuration: PtrConfiguration,
            n_starts: int = 20
        ) -> PtrResult:

            # 1. Sztywne dopbiór granic i oczekiwanych wyników zastąpić uczeniem bayesowskim.
            # Trzeba dodać nowy moduł dodawany w konstruktorze, który przyjmie przed obróbką plik
            # i odpowiednio przeprowadzi uczenie maszynowe w celu dobrania odpowiednich punktów
            # left_bound = np.array([np.log10(0.5), np.log10(1e-7), np.log10(1e-9), -10.0, -np.pi])
            # upper_bound = np.array([np.log10(15.0), np.log10(1e-5), np.log10(1e-6), 10.0, np.pi])
            left_bound = ResidualPoints(
                log_k2= np.log10(0.05),
                log_alfa2= np.log10(1e-7),
                log_r32=np.log10(1e-9),
                logA=np.log10(1e-6),
            )
            upper_bound = ResidualPoints(
                log_k2=np.log10(15.0),
                log_alfa2=np.log10(1e-5),
                log_r32=np.log10(1e-6),
                logA=np.log10(1e-4),
            )
            expected_points = ResidualPoints(
                log_k2= np.log10(0.18),
                log_alfa2= np.log10(1.3e-7),
                log_r32=np.log10(1e-8),
                logA=np.log10(1e-5),
            )

            # 2. Przeprowadzenie wyliczeń rezyduł na dla zmiennych punktów startowych.
            # Operacja tam ma na celu uniknięcie wpadania w minima lokalne
            residuals = []
            for i in range(n_starts):
                next_points = ResidualPoints(
                    log_k2=expected_points.log_k2 + np.random.uniform(-0.2, 0.2),
                    log_alfa2=expected_points.log_alfa2 + np.random.uniform(-0.2, 0.2),
                    log_r32=expected_points.log_r32 + np.random.uniform(-0.2, 0.2),
                    logA=expected_points.logA + np.random.uniform(-0.2, 0.2),
                )
                #starting_points = np.clip(starting_points, left_bound, upper_bound)
                starting_points=ResidualPoints(
                    log_k2=np.clip(next_points.log_k2, left_bound.log_k2, upper_bound.log_k2),
                    log_alfa2=np.clip(next_points.log_alfa2, left_bound.log_alfa2, upper_bound.log_alfa2),
                    log_r32=np.clip(next_points.log_r32, left_bound.log_r32, upper_bound.log_r32),
                    logA=np.clip(next_points.logA, left_bound.logA, upper_bound.logA),
                )

                residual = self.ptr_residual(
                    starting_points=starting_points,
                    frequency=frequency,
                    experiment_phases=experiment_phase,
                    experiment_amplitude=experiment_amplitude,
                    ptr_configuration=ptr_configuration,
                )
                residuals.append(residual)

            # 3. Definiujemy wewnętrzną funkcję do wyliczenia kosztu
            def cost(residual: ResidualResult):
                ls = least_squares(
                    residual,
                    # Pytanie czy to dobre parametry
                    max_nfev = 350,
                    ftol = 1e-9,
                    xtol = 1e-9,
                    gtol = 1e-9,
                    verbose = 0
                )
                return ls.cost

            # 4. Znalezienie najlepszego wyniku o najmniejszym koszcie
            best_cost = np.inf
            best_residual = None
            for res in residuals:
                cost = cost(res)
                if cost < best_cost:
                    best_cost = cost
                    best_residual = res

            # 5. Wyliczenie rezyduły końcowej na podstawie wyliczonych punktów startowych
            # z rezyduły z najmniejszym kosztem
            final_residual = self.ptr_residual(
                ResidualPoints(
                    log_k2=np.log10(best_residual.k2),
                    log_alfa2=np.log10(best_residual.alfa2),
                    log_r32=np.log10(best_residual.r32),
                    logA=np.log10(best_residual.a),
                ),
                frequency=frequency,
                experiment_amplitude=experiment_amplitude,
                experiment_phases=experiment_phase,
                ptr_configuration=ptr_configuration,
            )

            # 6. Wyliczenie R2 dla fazy i amplitudy
            # To trzeba zrobić !!!

            return PtrResult(
                k2=final_residual.k2,
                k_parallel=final_residual.k2 * ptr_configuration.anisotropy,
                alfa2=final_residual.alfa2,
                r32=final_residual.r32,
                residual_norm=best_cost,
                amplitude=final_residual.calculated_amplitude,
                phase=final_residual.calculated_phase,



                k3=ptr_configuration.k3,
                anisotropy=ptr_configuration.anisotropy,
                r2_amp=...,
                r2_phase=...,
                experiment_amplitude=experiment_amplitude,
                experiment_phase=experiment_phase,
                frequency=frequency,
            )





