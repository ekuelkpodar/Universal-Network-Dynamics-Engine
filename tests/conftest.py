import shutil
from pathlib import Path

import openpyxl
import pytest

from unde.registry import default_registry, find_workbook


@pytest.fixture(scope="session")
def registry():
    return default_registry()


@pytest.fixture(scope="session")
def workbook_path() -> Path:
    return find_workbook()


@pytest.fixture
def workbook_copy(tmp_path, workbook_path):
    """Return a function that writes an edited *copy* of the workbook.

    The copy is opened with ``data_only=True`` so cached formula values are
    written out as plain values; the original file is never touched.
    """

    def make(edit) -> Path:
        dst = tmp_path / "copy.xlsx"
        shutil.copy(workbook_path, dst)
        wb = openpyxl.load_workbook(dst, data_only=True)
        edit(wb)
        wb.save(dst)
        return dst

    return make
