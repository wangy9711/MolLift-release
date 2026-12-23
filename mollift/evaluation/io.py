"""Read data packages in place, either as ZIP archives or as extracted directories."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np


class Archive:
    def __init__(self, root):
        self.root = Path(root)
        self.zip = zipfile.ZipFile(root) if self.root.is_file() else None
        if not self.zip and not self.root.is_dir():
            raise FileNotFoundError(root)

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        if self.zip is not None:
            self.zip.close()

    def exists(self, name):
        if self.zip is not None:
            return name in self.zip.NameToInfo
        return (self.root / name).is_file()

    def read(self, name):
        if self.zip is not None:
            return self.zip.read(name)
        path = self.root / name
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("File outside the data directory")
        return path.read_bytes()

    def rows(self, name):
        return csv.DictReader(io.StringIO(self.read(name).decode("utf-8-sig")))

    def json(self, name):
        return json.loads(self.read(name))

    @contextmanager
    def arrays(self, name):
        with np.load(io.BytesIO(self.read(name)), allow_pickle=False) as arrays:
            yield arrays
