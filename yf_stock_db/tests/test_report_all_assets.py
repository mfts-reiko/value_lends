from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import (
    report_all_assets,
    report_balance_sheet,
    report_cashflow,
    report_income_statement,
)


class ReportAllAssetsTests(unittest.TestCase):
    def test_timed_out_report_does_not_prevent_later_reports(self) -> None:
        completed = subprocess.CompletedProcess(
            args=["report"], returncode=0, stdout="", stderr=""
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.object(
                report_all_assets.subprocess,
                "run",
                side_effect=[
                    subprocess.TimeoutExpired(cmd=["report"], timeout=120),
                    completed,
                    completed,
                    completed,
                    completed,
                ],
            ) as run:
                errors = report_all_assets.create_reports(
                    "4599.T", "テスト会社", 3, Path(temporary_directory)
                )

        self.assertEqual(run.call_count, len(report_all_assets.REPORTS))
        self.assertEqual(len(errors), 1)
        self.assertIn("balance_sheet: timed out", errors[0])

    def test_empty_financial_data_still_builds_reports(self) -> None:
        cashflow_data = {
            dataset: {} for dataset in report_cashflow.DATASETS
        }
        cashflow_periods = {
            dataset: {} for dataset in report_cashflow.DATASETS
        }
        cashflow_items = {
            dataset: [] for dataset in report_cashflow.DATASETS
        }
        cashflow_report = report_cashflow.build_report(
            "4599.T",
            None,
            [],
            cashflow_data,
            cashflow_periods,
            cashflow_items,
            ["run 3 / cashflow: no rows"],
        )

        income_data = {
            dataset: {} for dataset in report_income_statement.DATASETS
        }
        income_periods = {
            dataset: {} for dataset in report_income_statement.DATASETS
        }
        income_items = {
            dataset: [] for dataset in report_income_statement.DATASETS
        }
        income_report = report_income_statement.build_report(
            "4599.T",
            None,
            [],
            income_data,
            income_periods,
            income_items,
            ["run 3 / income_stmt: no rows"],
        )

        balance_report = report_balance_sheet.build_report(
            "4599.T", None, [], {}, {}, [], ["run 3: no rows"]
        )

        self.assertIn("保存済みのデータはありません。", cashflow_report)
        self.assertIn("run 3 / cashflow: no rows", cashflow_report)
        self.assertIn("保存済みのデータはありません。", income_report)
        self.assertIn("run 3 / income_stmt: no rows", income_report)
        self.assertIn("保存済みの貸借対照表データはありません。", balance_report)
        self.assertIn("# 4599.T 貸借対照表", balance_report)
        self.assertIn("run 3: no rows", balance_report)


if __name__ == "__main__":
    unittest.main()
