from pathlib import Path

import numpy as np

# Obsługiwane formaty: liczba kolumn -> (kolumna f, kolumna amplitudy, kolumna fazy)
#  9 kolumn: Freq X sdX Y sdY Amp sdamp Phas sdPhas   (surowy plik z układu pomiarowego)
#  3 kolumny: Freq Amp Phas                           (plik przygotowany ręcznie)
COLUMNS_BY_WIDTH = {
    9: (0, 5, 7),
    3: (0, 1, 2),
}


# Mnożnik do Hz dla jednostki częstotliwości w pliku. Układ pomiarowy zapisuje kHz
# (nagłówek "Freq(kHz)"), a pliki nor_*.dat mają tę samą siatkę bez nagłówka.
FREQUENCY_UNITS = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6}


# Wczytuje plik .dat z dysku. Zwraca (frequency [Hz], amplitude, phase [deg]).
# frequency_unit: jednostka w pliku. Model liczy omega = 2*pi*f, więc f MUSI trafić do niego w Hz
def read_ptr_dat(file_path: str | Path, frequency_unit: str = "kHz") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return parse_ptr_dat(Path(file_path).read_bytes(), frequency_unit, source_name=str(file_path))


# Parsuje zawartość pliku .dat (np. przesłanego w requeście API). Zwraca (frequency [Hz], amplitude, phase [deg]).
# content: bajty albo tekst. source_name służy tylko do komunikatów o błędach
def parse_ptr_dat(content: bytes | str, frequency_unit: str = "kHz",
                  source_name: str = "plik") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if frequency_unit not in FREQUENCY_UNITS:
        raise ValueError(f"Nieznana jednostka częstotliwości {frequency_unit!r}, obsługiwane: {sorted(FREQUENCY_UNITS)}")

    # 1. Dekodowanie (BOM z Windows też) i przecinek dziesiętny -> kropka
    text = content.decode("utf-8-sig") if isinstance(content, bytes) else content
    text = text.replace(",", ".")

    # 2. Zostawiamy tylko linie złożone z samych liczb (pomija nagłówek, komentarze i puste linie)
    rows = []
    for line in text.splitlines():
        try:
            row = [float(value) for value in line.split()]
        except ValueError:
            continue
        if row:
            rows.append(row)

    if not rows:
        raise ValueError(f"Brak danych liczbowych w pliku {source_name}")

    # 3. Format rozpoznajemy po liczbie kolumn. Inne długości wierszy odrzucamy
    width = len(rows[0])
    if width not in COLUMNS_BY_WIDTH:
        raise ValueError(f"{source_name}: {width} kolumn, obsługiwane: {sorted(COLUMNS_BY_WIDTH)}")
    data = np.array([row for row in rows if len(row) == width])

    frequency_column, amplitude_column, phase_column = COLUMNS_BY_WIDTH[width]
    frequency = data[:, frequency_column] * FREQUENCY_UNITS[frequency_unit]
    return frequency, data[:, amplitude_column], data[:, phase_column]

# Dzieli sygnał próbki przez sygnał próbki referencyjnej (półnieskończone ciało, faza -45 stopni).
# Dzielenie jest zespolone, bo wtedy odpowiedź układu pomiarowego (łącznie z fazą, która
# powyżej kilkuset Hz mocno odpływa) skraca się w liczniku i mianowniku.
# Wynik: amplituda = A_próbki / A_ref, faza = faza_próbki - faza_ref (zawinięta do ±180)
def normalize_by_reference(
        sample: tuple[np.ndarray, np.ndarray, np.ndarray],
        reference: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frequency, amplitude, phase_deg = sample
    reference_frequency, reference_amplitude, reference_phase_deg = reference

    if not np.allclose(frequency, reference_frequency, rtol=1e-6):
        raise ValueError("Próbka i referencja mają różne częstotliwości")

    ratio = (amplitude * np.exp(1j * np.deg2rad(phase_deg))) / (
            reference_amplitude * np.exp(1j * np.deg2rad(reference_phase_deg)))
    return frequency, np.abs(ratio), np.rad2deg(np.angle(ratio))