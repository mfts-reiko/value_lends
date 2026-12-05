from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psycopg

if __package__:
    from .fetch_yfinance import OPTIONAL_DATASETS
    from . import report_yfinance
else:
    from fetch_yfinance import OPTIONAL_DATASETS
    import report_yfinance


def select_optional_tasks(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    return [row for row in rows if row[3] in OPTIONAL_DATASETS]


def fetch_company_name(
    conn: psycopg.Connection[Any], ticker: str, run_id: int | None
) -> str | None:
    row = conn.execute(
        """SELECT NULLIF(btrim(company_name), '')
           FROM yf_asset_universe_member
           WHERE ticker = %s AND (%s::bigint IS NULL OR run_id = %s)
           ORDER BY run_id DESC
           LIMIT 1""",
        (ticker, run_id, run_id),
    ).fetchone()
    return row[0] if row else None


def build_report(
    ticker: str, company_name: str | None, rows: list[tuple[Any, ...]]
) -> str:
    detail_report = report_yfinance.build_report(ticker, rows)
    _, _, detail = detail_report.partition("## 取得状況")
    runs = sorted({row[0] for row in rows})
    title = f"{ticker} {company_name}" if company_name else ticker
    header = [
        f"# {title} 任意データ（Yahoo Finance取得値）",
        "",
        f"- レポート作成日時 (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"- 対象run: {', '.join(map(str, runs))}",
        "- 同じ銘柄の取得済みデータをrunごとに掲載しています。",
        "- 数値はYahoo Financeの取得値をそのまま表示します。通貨・単位は自動換算していません。",
        "- Yahoo Financeが返していない項目や情報は補完せず、そのまま表示します。",
    ]
    if not rows:
        header.append("- 任意データの取得履歴はありません。")
    header.append("")
    return "\n".join([*header, "## 取得状況", detail])


def default_output_path(ticker: str, run_id: int | None) -> Path:
    safe_ticker = re.sub(r"[^A-Za-z0-9_.-]", "_", ticker)
    suffix = f"-optionals-run-{run_id:06d}" if run_id is not None else "-optionals-all-runs"
    return report_yfinance.PROJECT_ROOT / "data" / "reports" / "yfinance" / f"{safe_ticker}{suffix}.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a readable Markdown report of optional yfinance datasets."
    )
    parser.add_argument("ticker", help="Yahoo Finance ticker, e.g. 1878.T")
    parser.add_argument("--run-id", type=int, help="Include only one fetch run; default is all runs")
    parser.add_argument("--output", help="Output Markdown path; default is under data/reports/yfinance")
    args = parser.parse_args()
    if args.run_id is not None and args.run_id < 1:
        parser.error("run-id must be positive")
    return args


def main() -> int:
    args = parse_args()
    try:
        with psycopg.connect(report_yfinance.database_url(), connect_timeout=10) as conn:
            conn.execute("SET TRANSACTION READ ONLY")
            rows = report_yfinance.fetch_tasks(conn, args.ticker, args.run_id)
            company_name = fetch_company_name(conn, args.ticker, args.run_id)
        optional_rows = select_optional_tasks(rows)

        report = build_report(args.ticker, company_name, optional_rows)
        output = Path(args.output).expanduser() if args.output else default_output_path(
            args.ticker, args.run_id
        )
        if not output.is_absolute():
            output = Path.cwd() / output
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(report, encoding="utf-8")
        temporary.replace(output)

        saved = sum(1 for row in optional_rows if row[4] == "succeeded" and row[5])
        print(f"レポートを作成しました: {output}")
        print(
            f"任意データセット: {len(optional_rows)}; "
            f"保存済みデータ: {saved}; 取得中・失敗・保存先なし: {len(optional_rows) - saved}"
        )
        if not optional_rows:
            print(
                f"任意データの取得履歴がありません: ticker={args.ticker}",
                file=sys.stderr,
            )
        return 0
    except (OSError, RuntimeError, psycopg.Error, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
