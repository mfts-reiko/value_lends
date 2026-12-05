from __future__ import annotations

import argparse
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def create_archive(source: Path, destination: Path) -> int:
    source = source.resolve()
    destination = destination.resolve()
    if not source.is_dir():
        raise NotADirectoryError(f"Source directory not found: {source}")
    if destination.is_relative_to(source):
        raise ValueError("The ZIP file must be created outside the source directory")

    file_count = 0
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for path in sorted(source.rglob("*")):
            relative_path = path.relative_to(source)
            if any(part.startswith("._") for part in relative_path.parts):
                continue
            if path.is_file():
                archive.write(
                    path,
                    (Path(source.name) / relative_path).as_posix(),
                )
                file_count += 1
    return file_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a ZIP archive while excluding macOS AppleDouble files and directories."
    )
    parser.add_argument("source", type=Path, help="Directory to compress")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="ZIP file path (default: <source-name>.zip beside the source directory)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = args.source.resolve()
    destination = args.output or source.with_name(f"{source.name}.zip")
    try:
        file_count = create_archive(source, destination)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    print(f"Created {destination.resolve()} ({file_count} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
