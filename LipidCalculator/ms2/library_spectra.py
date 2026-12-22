"""MS2 spectra of a reference library (msIO sqlite database, e.g. ArchLips, MS-DIAL, MP1, MSMS-Public entries)."""
import random
import sqlite3
from dataclasses import dataclass
from typing import Iterator

from LipidCalculator.databases.reference_library import library_source

# sources whose spectra were measured (all others are in silico: rule-based templates or literature-informed rules)
MEASURED_SOURCE_PREFIXES: tuple[str, ...] = ('MSMS-Public',)

_ENTRIES_QUERY = (
    'SELECT c.feature_id, c.name_sirius, m.annotation_type, m.annotation_source, m.adduct_metaboscape, '
    'm.formula_metaboscape, s.peaks_id '
    'FROM compound_candidate c '
    'JOIN metaboscape_features m ON m.feature_id = c.feature_id '
    'JOIN mgf_features g ON g.feature_id = c.feature_id '
    'JOIN ms_spec s ON s.feature_mgf_id = g.id'
)


@dataclass
class LibrarySpectrum:
    feature_id: int
    name: str
    adduct: str | None
    formula: str | None  # neutral formula given by the library
    source: str
    is_measured: bool
    peaks: list[tuple[float, float]]  # (m/z, intensity), m/z > 0
    annotations: list[str | None]  # labels of the peaks given by the library


def is_measured_source(source: str) -> bool:
    return source.startswith(MEASURED_SOURCE_PREFIXES)


def _connect(path: str) -> sqlite3.Connection:
    return sqlite3.connect(f'file:{path}?mode=ro', uri=True)


def library_entries(path: str, sample: int | None = None, seed: int = 0, name_filter=None
                    ) -> list[tuple[int, str, str | None, str | None, str, int]]:
    """(feature id, name, adduct, formula, source, peak list id) of the entries with a spectrum,
    name_filter(name) -> bool selects entries before sampling"""
    with _connect(path) as con:
        rows = []
        for fid, name, a_type, a_source, adduct, formula, peaks_id in con.execute(_ENTRIES_QUERY):
            if peaks_id is None or not name or (name_filter is not None and not name_filter(name)):
                continue
            rows.append((fid, name, adduct, formula, library_source(a_type, a_source), peaks_id))
    if sample is not None and sample < len(rows):
        rows = random.Random(seed).sample(rows, sample)
    return rows


def read_peaks(path: str, peak_list_ids: list[int], chunk: int = 900
               ) -> dict[int, tuple[list[tuple[float, float]], list[str | None]]]:
    """peak list id -> ([(m/z, intensity)], [annotation]) sorted by m/z; rows with m/z <= 0 (neutral losses) and
    without intensity are dropped"""
    out: dict[int, tuple[list, list]] = {}
    ids = sorted(set(peak_list_ids))
    with _connect(path) as con:
        for k in range(0, len(ids), chunk):
            part = ids[k:k + chunk]
            query = (f'SELECT peak_list_id, mz, intensity, annotation FROM peak '
                     f'WHERE peak_list_id IN ({",".join("?" * len(part))})')
            for pid, mz, intensity, annotation in con.execute(query, part):
                if mz is None or mz <= 0 or not intensity:
                    continue
                peaks, annotations = out.setdefault(pid, ([], []))
                peaks.append((float(mz), float(intensity)))
                annotations.append(annotation)
    for pid, (peaks, annotations) in out.items():
        order = sorted(range(len(peaks)), key=lambda i: peaks[i][0])
        out[pid] = ([peaks[i] for i in order], [annotations[i] for i in order])
    return out


def iter_spectra(path: str, sample: int | None = None, seed: int = 0, name_filter=None, batch: int = 20_000
                 ) -> Iterator[LibrarySpectrum]:
    """Spectra of the library (optionally a random sample of the entries), read in batches"""
    entries = library_entries(path, sample=sample, seed=seed, name_filter=name_filter)
    for k in range(0, len(entries), batch):
        part = entries[k:k + batch]
        peaks = read_peaks(path, [e[5] for e in part])
        for fid, name, adduct, formula, source, pid in part:
            if pid not in peaks:
                continue
            p, a = peaks[pid]
            yield LibrarySpectrum(fid, name, adduct, formula, source, is_measured_source(source), p, a)
