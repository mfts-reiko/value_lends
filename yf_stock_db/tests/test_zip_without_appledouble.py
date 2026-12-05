from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from scripts import zip_without_appledouble


class ZipWithoutAppleDoubleTests(unittest.TestCase):
    def test_archive_excludes_appledouble_files_and_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            parent = Path(temporary_directory)
            source = parent / "by_ticker"
            (source / "nested").mkdir(parents=True)
            (source / "._metadata").mkdir()
            (source / "nested" / "._folder").mkdir()
            (source / "1301.T_極洋.md").write_text("report", encoding="utf-8")
            (source / "._1301.T_極洋.md").write_text("sidecar", encoding="utf-8")
            (source / "nested" / "company.md").write_text("nested", encoding="utf-8")
            (source / "._metadata" / "details").write_text("metadata", encoding="utf-8")
            (source / "nested" / "._folder" / "details").write_text(
                "metadata", encoding="utf-8"
            )
            destination = parent / "by_ticker.zip"

            count = zip_without_appledouble.create_archive(source, destination)

            with ZipFile(destination) as archive:
                names = set(archive.namelist())

        self.assertEqual(count, 2)
        self.assertEqual(
            names,
            {
                "by_ticker/1301.T_極洋.md",
                "by_ticker/nested/company.md",
            },
        )

    def test_archive_must_be_outside_source_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "by_ticker"
            source.mkdir()

            with self.assertRaisesRegex(ValueError, "outside the source"):
                zip_without_appledouble.create_archive(
                    source, source / "by_ticker.zip"
                )


if __name__ == "__main__":
    unittest.main()
