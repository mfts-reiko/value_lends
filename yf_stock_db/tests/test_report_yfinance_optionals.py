from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import report_all_assets, report_yfinance, report_yfinance_optionals


class OptionalYfinanceReportTests(unittest.TestCase):
    def test_select_optional_tasks_excludes_standard_datasets(self) -> None:
        rows = [
            (1, "succeeded", None, "info", "succeeded", "info.json.gz", None, 1, None),
            (
                1,
                "succeeded",
                None,
                "earnings_estimate",
                "succeeded",
                "earnings_estimate.json.gz",
                None,
                1,
                None,
            ),
        ]

        selected = report_yfinance_optionals.select_optional_tasks(rows)

        self.assertEqual([row[3] for row in selected], ["earnings_estimate"])

    def test_report_contains_only_optional_artifact_with_readable_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            artifact = root / "estimate.json.gz"
            with gzip.open(artifact, "wt", encoding="utf-8") as target:
                json.dump({"period": "2027", "numberOfAnalysts": 4}, target)
            rows = [
                (
                    5,
                    "succeeded",
                    "2026-10-28T00:00:00Z",
                    "earnings_estimate",
                    "succeeded",
                    artifact.name,
                    None,
                    1,
                    None,
                )
            ]

            with patch.object(report_yfinance, "PROJECT_ROOT", root.resolve()):
                result = report_yfinance_optionals.build_report(
                    "1878.T", "テスト株式会社", rows
                )

        self.assertIn("# 1878.T テスト株式会社 任意データ（Yahoo Finance取得値）", result)
        self.assertIn("- 対象run: 5", result)
        self.assertIn("- 数値はYahoo Financeの取得値をそのまま表示します。", result)
        self.assertIn("アナリスト決算予想", result)
        self.assertIn("numberOfAnalysts", result)

    def test_optional_report_is_in_all_assets_report_set(self) -> None:
        self.assertIn(
            ("optionals", "report_yfinance_optionals.py"),
            report_all_assets.REPORTS,
        )


if __name__ == "__main__":
    unittest.main()
