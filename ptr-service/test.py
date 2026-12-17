"""Lokalny test nowego rozwiązania na plikach z pomiarów (zastępuje stary main.py)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from domain.methods.ptr_data_reader import read_ptr_dat
from domain.models.service.ptr_parameters import PtrConfiguration
from domain.models.service.ptr_result import PtrResult
from infrastructure.service.ptr_processors_builder import PtrProcessorBuilder
from scipy.signal import savgol_filter

# ============================== DANE ==============================
DATA_DIR = Path(__file__).resolve().parent / "data"
REFERENCE_FILE = DATA_DIR / "PTR_ref sample.dat"

# Grubość warstwy ZnO [m] z arkusza "ZnO_Sb_Bi_implanted_samples...xlsx".
# Zasada z arkusza: wartość RBS, a gdy jej brak, wartość z refleksji.
THICKNESS = {
    # "X32A": 323e-9,  # RBS (cieńsza po implantacji)
    # "X32B": 421e-9,  # UWAGA: brak RBS i refleksji. To grubość tuż po osadzeniu, czyli górne ograniczenie
    # "X35B": 426e-9,  # RBS
    # "X38A": 356e-9,  # RBS
    # "X38B": 148e-9,  # RBS (silnie zmniejszona, arkusz: wartość niepewna)
    # "PEDOTPSS": 500e-9,
    "X30A": 321e-9,
    "X31A": 393e-9,
    "X32A": 399e-9,
    "X32B": 421e-9,
}


import re
from pathlib import Path

def sample_file(sample: str, temperature: int) -> Path:
    """
    Znajduje plik pomiarowy dla danej próbki i temperatury.
    Szuka w DATA_DIR pliku, którego nazwa zawiera identyfikator próbki
    (bez wiodącego 'X') oraz temperaturę w formacie {temp}C.
    """
    sample_id = sample[1:] if sample.startswith("X") else sample  # "X30A" → "30A"
    temp_str = f"{temperature}C"

    candidates = []
    for path in DATA_DIR.iterdir():
        if not path.is_file():
            continue
        name = path.name
        # musi zawierać zarówno ID próbki, jak i temperaturę
        if sample_id in name and temp_str in name:
            candidates.append(path)

    if not candidates:
        raise FileNotFoundError(
            f"Nie znaleziono pliku dla próbki {sample} @ {temperature}°C "
            f"w katalogu {DATA_DIR}"
        )

    if len(candidates) > 1:
        # Preferuj pliki z "nor_" (znormalizowane), potem sortuj alfabetycznie
        candidates.sort(key=lambda p: (0 if p.name.startswith("nor_") else 1, p.name))
        print(f"Uwaga: znaleziono {len(candidates)} plików dla {sample}/{temperature}C, "
              f"wybieram: {candidates[0].name}")

    return candidates[0]



# ============================== KONFIGURACJA ==============================
def build_configuration(sample: str) -> PtrConfiguration:
    return PtrConfiguration(
        l1=50e-9,  # transduktor 50 nm (wcześniej 50e-8 = 500 nm, co dawało k2 ok. 0.5)
        k1=21.9,  # może być inna dla Twojej próbki
        alfa1=9.4e-6,
        l2=THICKNESS[sample],  # warstwa ZnO
        alfa3=0.5e-6,  # szkło sodowo-wapniowe (soda-lime)
        k3=1.0,  # szkło sodowo-wapniowe (soda-lime)
        r21=1e-9,
        d_pump=2.6e-3,  # WIĄZKA MILIMETROWA: wartość orientacyjna, podaj rzeczywistą z układu pomiarowego
        Q=1.0,
        anisotropy=2,  # przy wiązce mm anizotropii nie da się wyznaczyć, więc nie udajemy, że jest znana
    )


# Górna granica pasma [Hz]. Powyżej ~600 kHz faza próbek skacze o dziesiątki stopni (szum)
MAX_FREQUENCY = 600e3
# Usuwanie punktów odstających wyłączone: przy progu 5 filtr wycinał 6 najwyższych częstotliwości
# (159-564 kHz), czyli pasmo niosące informację o warstwie ZnO (X31A: k2 3.9 zamiast ok. 1.6)
OUTLIER_THRESHOLD = None


# ============================== URUCHOMIENIE ==============================
def run_sample(sample: str, temperature: int, file_path: Path | None = None,
               n_starts: int = 25, already_normalized: bool = True):
    file_path = file_path or sample_file(sample, temperature)
    processor = (PtrProcessorBuilder()
                 .load_data_from_file(str(file_path), already_normalized=already_normalized,
                                      max_frequency=MAX_FREQUENCY)
                 .load_ptr_starting_configuration(build_configuration(sample))
                 .configure_start_finder()
                 .set_outlier_threshold(OUTLIER_THRESHOLD)
                 .set_number_of_starts(n_starts)
                 .build())
    result = processor.process()
    return result, processor.removed_points



def print_report(sample: str, temperature: int, result: PtrResult, removed):
    print("\n" + "=" * 45)
    print(f"   === RAPORT: {sample}, {temperature} C ===")
    print("=" * 45)
    print(f"Zadana anizotropia (sztywna)            : {result.anisotropy:.2f}")
    print(f"Przewodnictwo cross-plane (k_cross)     : {result.k2:.4f} W/(m·K)")
    print(f"Dyfuzyjność cross-plane (alfa)          : {result.alfa2:.2e} m²/s")
    print(f"Rezystancja termiczna interfejsu (R_th) : {result.r32:.2e} m²·K/W")
    print("-" * 45)
    print(f"Wyprowadzone przewodnictwo in-plane     : {result.k_parallel:.4f} W/(m·K)")
    print("-" * 45)
    print(f"R² (Amplituda)                          : {result.r2_amp:.4f}")
    print(f"R² (Faza)                               : {result.r2_phase:.4f}")
    print(f"Koszt (soft_l1)                         : {result.residual_norm:.6e}")
    print(f"Punkty użyte / usunięte                 : {len(result.frequency)} / {len(removed)}")
    for f, z in removed:
        print(f"    usunięto f = {f:.4g} Hz (z = {z:.1f})")
    print("=" * 45)


def draw_fit(ax_amplitude, ax_phase, result: PtrResult):
    ax_amplitude.loglog(result.frequency, result.experiment_amplitude, 'ro', markersize=4, label='Experiment')
    ax_amplitude.loglog(result.frequency, result.amplitude, 'b-', lw=2, label='Model')
    ax_amplitude.set_ylabel('Amplitude / reference')
    ax_amplitude.legend()
    ax_amplitude.grid(True, which='both', ls='--', alpha=0.5)

    ax_phase.semilogx(result.frequency, result.experiment_phase, 'ro', markersize=4, label='Experiment')
    ax_phase.semilogx(result.frequency, result.phase, 'b-', lw=2, label='Model')
    ax_phase.set_xlabel('Frequency (Hz)')
    ax_phase.set_ylabel('Phase - reference phase (deg)')
    ax_phase.legend()
    ax_phase.grid(True, which='both', ls='--', alpha=0.5)


def plot_ptr_result(result: PtrResult, title: str = "", filename: str | None = None):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    draw_fit(ax1, ax2, result)
    ax1.set_title(title)
    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()


# ============================== RAPORT PDF ==============================
# Jeden wpis raportu: próbka, temperatura, wynik i punkty usunięte przez korekcję
ReportEntry = tuple[str, int, PtrResult, list]

A4_PORTRAIT = (8.27, 11.69)


def _summary_page(entries: list[ReportEntry]):
    fig = plt.figure(figsize=A4_PORTRAIT)
    fig.suptitle("Raport PTR - podsumowanie", fontsize=14, y=0.97)
    ax = fig.add_axes([0.04, 0.55, 0.92, 0.35])
    ax.axis("off")

    columns = ["Próbka", "T [C]", "l2 [nm]", "k2 [W/mK]", "alfa2 [m²/s]", "R32 [m²K/W]", "R² amp", "R² faza", "pkt"]
    rows = [[sample, temperature, f"{THICKNESS[sample] * 1e9:.0f}", f"{r.k2:.3f}", f"{r.alfa2:.2e}",
             f"{r.r32:.2e}", f"{r.r2_amp:.3f}", f"{r.r2_phase:.3f}", f"{len(r.frequency)}/{len(r.frequency) + len(rem)}"]
            for sample, temperature, r, rem in entries]
    table = ax.table(cellText=rows, colLabels=columns, loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.4)

    cfg = build_configuration(entries[0][0])
    fig.text(0.05, 0.45,
             "Konfiguracja (wspólna):\n"
             f"  warstwa 1: l1 = {cfg.l1:.2e} m, k1 = {cfg.k1}, alfa1 = {cfg.alfa1:.2e}\n"
             f"  podłoże: k3 = {cfg.k3}, alfa3 = {cfg.alfa3:.2e}\n"
             f"  r21 = {cfg.r21:.1e}, d_pump = {cfg.d_pump:.1e} m, anizotropia = {cfg.anisotropy}\n"
             "  dane podzielone przez PTR_ref_sample.dat (dzielenie zespolone)",
             fontsize=8, va="top", family="monospace")
    return fig


def _fit_page(sample: str, temperature: int, result: PtrResult, removed):
    fig = plt.figure(figsize=A4_PORTRAIT)
    fig.suptitle(f"{sample}, {temperature} C", fontsize=14, y=0.97)

    ax_amplitude = fig.add_axes([0.12, 0.60, 0.80, 0.30])
    ax_phase = fig.add_axes([0.12, 0.33, 0.80, 0.22], sharex=ax_amplitude)
    draw_fit(ax_amplitude, ax_phase, result)

    removed_text = ", ".join(f"{f:.4g}" for f, _ in removed) or "brak"
    fig.text(0.08, 0.27,
             f"k_cross (k2)      : {result.k2:.4f} W/(m·K)\n"
             f"k in-plane        : {result.k_parallel:.4f} W/(m·K)  (anizotropia {result.anisotropy})\n"
             f"alfa2             : {result.alfa2:.2e} m²/s\n"
             f"R32               : {result.r32:.2e} m²·K/W\n"
             f"R² amplituda      : {result.r2_amp:.4f}\n"
             f"R² faza           : {result.r2_phase:.4f}\n"
             f"koszt (soft_l1)   : {result.residual_norm:.4e}\n"
             f"l2 (warstwa ZnO)  : {THICKNESS[sample] * 1e9:.0f} nm\n"
             f"usunięte punkty [Hz]: {removed_text}",
             fontsize=9, va="top", family="monospace")
    return fig


def _data_page(sample: str, temperature: int, result: PtrResult):
    fig = plt.figure(figsize=A4_PORTRAIT)
    fig.suptitle(f"{sample}, {temperature} C - dane", fontsize=12, y=0.975)
    ax = fig.add_axes([0.05, 0.03, 0.90, 0.92])
    ax.axis("off")

    rows = [[f"{f:.4f}", f"{ea:.5e}", f"{ma:.5e}", f"{ep:.2f}", f"{mp:.2f}", f"{mp - ep:.2f}"]
            for f, ea, ma, ep, mp in zip(result.frequency, result.experiment_amplitude, result.amplitude,
                                         result.experiment_phase, result.phase)]
    table = ax.table(cellText=rows,
                     colLabels=["f [Hz]", "Amp exp", "Amp model", "Faza exp [deg]", "Faza model [deg]", "model - exp"],
                     loc="upper center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.25)
    return fig


# Zapisuje raport: strona podsumowania, a dla każdej próbki strona z wykresem i strona z danymi
def save_report_pdf(entries: list[ReportEntry], filename: str = "ptr_report.pdf"):
    with PdfPages(filename) as pdf:
        pages = [_summary_page(entries)]
        for sample, temperature, result, removed in entries:
            pages.append(_fit_page(sample, temperature, result, removed))
            pages.append(_data_page(sample, temperature, result))

        for fig in pages:
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Raport zapisany do: {filename}")


def save_fit_to_dat(result: PtrResult, filename: str = "fit_result.dat"):
    data = np.column_stack([result.frequency, result.amplitude, result.phase])
    np.savetxt(filename, data, fmt="%.10e", delimiter="\t", comments="",
               header="Frequency_Hz\tModelAmplitude\tModelPhase_deg")
    print(f"Fit saved to: {filename}")

def available_measurements() -> list[tuple[str, int]]:
    """Zwraca listę (sample, temperature) dla których istnieje plik."""
    found = []
    for sample in THICKNESS:
        for temperature in (25, 50):
            try:
                sample_file(sample, temperature)  # tylko sprawdza istnienie
                found.append((sample, temperature))
            except FileNotFoundError:
                pass
    return found

def plot_raw(sample_path: Path, reference_path: Path):
    """Surowa próbka i referencja osobno: dla idealnego półnieskończonego ciała
    amplituda*sqrt(f) = const, a faza = -45 deg."""
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for label, path in (("próbka", sample_path), ("referencja", reference_path)):
        f, a, p = read_ptr_dat(path)
        ax[0].loglog(f, a * np.sqrt(f), 'o-', ms=3, label=label)
        ax[1].semilogx(f, p, 'o-', ms=3, label=label)
    ax[0].set_ylabel("amplituda · √f"); ax[1].set_ylabel("faza [deg]")
    ax[1].set_xlabel("f [Hz]")
    for a_ in ax: a_.legend(); a_.grid(True, which="both", alpha=0.4)
    plt.show()


def causality_check(f, amp, phase_deg):
    """Relacja Bodego: dla układu minimalnofazowego faza ≈ 90° · d ln A / d ln f
    (+ stała, którą usuwamy medianą). Zwraca różnicę dane - przewidywanie [deg]."""
    d = np.log(f[1] / f[0])                      # siatka jest log-równomierna
    slope = savgol_filter(np.log(amp), 7, 2, deriv=1, delta=d)
    predicted = 90.0 * slope
    diff = phase_deg - predicted
    return diff - np.median(diff)


if __name__ == '__main__':
    entries: list[ReportEntry] = []


    for sample, temperature in available_measurements():


        result, removed = run_sample(sample, temperature)

        plot_raw(sample_file(sample, temperature), Path("/Users/bnozdryn/Projects/bogunoz-services/ptr-analysis/ptr-service/data/PTR_ref sample.dat"))

        print("causality check: ", causality_check(result.frequency, result.amplitude, result.phase))
        print_report(sample, temperature, result, removed)
        entries.append((sample, temperature, result, removed))

    if entries:
        save_report_pdf(entries, "ptr_report.pdf")
    else:
        print("Brak danych — żaden plik nie pasuje do THICKNESS × temperatur.")