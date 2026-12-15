import numpy as np
import warnings

from domain.ports.start_points import StartPointsFinder, CostFn
from scipy.stats import norm, qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


# Optymalizacja bayesowska: proces gaussowski (Matern 5/2)
class BayesianStartPointFinder(StartPointsFinder):

    def __init__(
            self,
            n_init: int = 16,  # punkty początkowe (Sobol) przed pierwszym modelem GP
            n_iter: int = 30,  # liczba kolejnych punktów wybieranych przez EI
            n_candidates: int = 1024,  # ile kandydatów ocenia EI w każdej iteracji
            refit_every: int = 5,  # co ile iteracji stroić hiperparametry GP (najdroższy krok)
            xi: float = 0.01,  # nagroda za eksplorację w EI
            min_distance: float = 0.15,  # minimalny dystans między zwracanymi punktami
            seed: int = 0,
    ):
        self._n_init = n_init
        self._n_iter = n_iter
        self._n_candidates = n_candidates
        self._refit_every = refit_every
        self._xi = xi
        self._min_distance = min_distance
        self._seed = seed

    def find(self, cost_fn: CostFn, lower: np.ndarray, upper: np.ndarray, n_best: int) -> np.ndarray:
        rng = np.random.default_rng(self._seed)
        dim, span = len(lower), upper - lower

        # 1. Pracujemy w sześcianie [0, 1]^dim, żeby jedna skala długości pasowała do każdego parametru.
        #    Koszt w logarytmie: powierzchnia jest wtedy dużo łagodniejsza dla GP
        def evaluate(x_unit):
            return np.log(cost_fn(lower + x_unit * span) + 1e-12)

        # 2. Punkty początkowe równomiernie pokrywające przestrzeń
        x = qmc.Sobol(dim, seed=self._seed).random(self._n_init)
        y = evaluate(x)

        kernel = (ConstantKernel(1.0) * Matern([0.3] * dim, (1e-2, 1e1), nu=2.5)
                  + WhiteKernel(1e-5, (1e-8, 1e-1)))

        # 3. Pętla: dopasuj GP -> wybierz punkt o największym EI -> policz koszt
        for iteration in range(self._n_iter):
            refit = iteration % self._refit_every == 0
            gp = self._fit_gp(kernel, x, y, refit)
            kernel = gp.kernel_  # kolejne iteracje startują ze strojonymi hiperparametrami

            candidates = self._candidates(x, y, rng, dim)
            x_next = candidates[np.argmax(self._expected_improvement(gp, candidates, y.min()))][None, :]

            x = np.vstack([x, x_next])
            y = np.append(y, evaluate(x_next))

        # 4. Zwracamy najlepsze punkty, ale nie z jednego dołka
        return lower + self._pick_diverse(x, y, n_best) * span


    @staticmethod
    def _fit_gp(kernel, x, y, refit: bool) -> GaussianProcessRegressor:
        gp = GaussianProcessRegressor(
            kernel, normalize_y=True,
            optimizer="fmin_l_bfgs_b" if refit else None,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gp.fit(x, y)
        return gp


    # Kandydaci: cała dziedzina + okolica dotychczas najlepszego punktu
    def _candidates(self, x, y, rng, dim):
        local = x[np.argmin(y)] + rng.normal(0, 0.05, (self._n_candidates // 4, dim))
        return np.vstack([rng.random((self._n_candidates, dim)), np.clip(local, 0, 1)])


    # EI = oczekiwana poprawa względem najlepszego dotąd kosztu (minimalizujemy)
    def _expected_improvement(self, gp, candidates, best_y):
        mu, std = gp.predict(candidates, return_std=True)
        std = np.maximum(std, 1e-9)
        gain = best_y - mu - self._xi
        return gain * norm.cdf(gain / std) + std * norm.pdf(gain / std)


    # Najlepsze punkty, każdy oddalony od już wybranych o więcej niż min_distance
    def _pick_diverse(self, x, y, n_best):
        chosen = []
        for i in np.argsort(y):
            if all(np.linalg.norm(x[i] - x[j]) > self._min_distance for j in chosen):
                chosen.append(i)
            if len(chosen) == n_best:
                break
        return x[chosen]