"""
Silencing of RDKit, log messages and warnings (also in worker processes) and the default number of worker processes
"""
import logging
import os
import warnings


def quiet(logs: bool = True, python_warnings: bool = True) -> None:
    """Silence RDKit, the log messages up to WARNING (logs) and the warnings (python_warnings), e.g. of the IPL
    generation (also as initializer of worker processes)"""
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    if logs:
        logging.disable(logging.WARNING)
    if python_warnings:
        warnings.simplefilter('ignore')


def default_workers() -> int:
    """Worker processes: all CPUs but one, at least one"""
    return max(1, (os.cpu_count() or 2) - 1)
