#!/usr/bin/env python3
"""Find JSON files by filename and optionally by content.

Examples:
    python scripts/find_filter_json.py \
        --input /root/OHM/dataset/OMOMO/omomo_text_anno_json_data \
        --obj smallbox \
        --key "Lift the smallbox, move the smallbox, and put down the smallbox." \
        --output smallbox_files.json

The output is a JSON list containing paths relative to ``--input``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="按文件名和 JSON 内容筛选目录下的 JSON 文件。"
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="查询目录；会递归查找该目录下的 JSON 文件。",
    )
    parser.add_argument(
        "--obj",
        required=True,
        help="第一轮筛选关键词：文件名中必须包含该字符串。",
    )
    parser.add_argument(
        "--key",
        default=None,
        help="第二轮筛选关键词：JSON 内容中必须包含该字符串；不提供则跳过第二轮筛选。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("matched_files.json"),
        help="输出 JSON 文件路径；默认：./matched_files.json。",
    )
    return parser.parse_args()


def contains_keyword(value: Any, keyword: str) -> bool:
    """Return whether keyword occurs anywhere in a JSON value.

    Serializing the parsed JSON makes the search cover both object keys and
    values, including nested dictionaries and lists.
    """

    return keyword in json.dumps(value, ensure_ascii=False)


def find_matching_files(
    input_dir: Path,
    obj: str,
    key: str | None,
    output_path: Path,
) -> list[str]:
    output_resolved = output_path.resolve()
    matched_files: list[str] = []

    # rglob is case-sensitive on some platforms, so check the suffix manually.
    for json_path in sorted(input_dir.rglob("*")):
        if not json_path.is_file() or json_path.suffix.lower() != ".json":
            continue
        if json_path.resolve() == output_resolved:
            continue
        if obj not in json_path.name:
            continue

        if key is not None:
            try:
                with json_path.open("r", encoding="utf-8") as file:
                    data = json.load(file)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                print(f"跳过无法读取的文件 {json_path}: {exc}", file=sys.stderr)
                continue

            if not contains_keyword(data, key):
                continue

        # Relative paths avoid ambiguity when matching files in subdirectories.
        matched_files.append(str(json_path.relative_to(input_dir)))

    return matched_files


def main() -> int:
    args = parse_args()
    input_dir = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()

    if not input_dir.is_dir():
        print(f"错误：查询目录不存在或不是目录：{input_dir}", file=sys.stderr)
        return 1

    matched_files = find_matching_files(
        input_dir=input_dir,
        obj=args.obj,
        key=args.key,
        output_path=output_path,
    )

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(matched_files, file, ensure_ascii=False, indent=2)
            file.write("\n")
    except OSError as exc:
        print(f"错误：无法写入输出文件 {output_path}: {exc}", file=sys.stderr)
        return 1

    print(f"找到 {len(matched_files)} 个文件，结果已写入：{output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
