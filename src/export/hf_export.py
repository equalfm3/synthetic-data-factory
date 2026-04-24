"""Export datasets to HuggingFace-compatible formats.

Supports JSON, JSONL, and Parquet output with configurable metadata
columns. Produces files compatible with the HuggingFace datasets library.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class ExportConfig:
    """Configuration for dataset export.

    Attributes:
        formats: List of output formats (jsonl, json, parquet).
        output_dir: Directory for output files.
        metadata_columns: Columns to include beyond instruction/response.
        dataset_name: Name for the exported dataset.
    """

    formats: list[str] = field(default_factory=lambda: ["jsonl"])
    output_dir: str = "outputs"
    metadata_columns: list[str] = field(
        default_factory=lambda: ["category", "difficulty", "quality_score", "instruction_type"]
    )
    dataset_name: str = "synthetic_dataset"


def _select_columns(
    record: dict,
    metadata_columns: list[str],
) -> dict:
    """Select core and metadata columns from a record.

    Args:
        record: Full record dict.
        metadata_columns: List of metadata column names to include.

    Returns:
        Filtered record with only selected columns.
    """
    output: dict = {}

    for key in ["instruction", "response"]:
        if key in record:
            output[key] = record[key]

    for col in metadata_columns:
        if col in record:
            output[col] = record[col]

    return output


def export_jsonl(
    records: list[dict],
    output_path: Path,
    metadata_columns: list[str],
) -> int:
    """Export records to JSONL format.

    Args:
        records: List of record dicts.
        output_path: Path for the output file.
        metadata_columns: Metadata columns to include.

    Returns:
        Number of records written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(output_path, "w") as f:
        for record in records:
            filtered = _select_columns(record, metadata_columns)
            f.write(json.dumps(filtered, ensure_ascii=False) + "\n")
            count += 1
    return count


def export_json(
    records: list[dict],
    output_path: Path,
    metadata_columns: list[str],
) -> int:
    """Export records to JSON format (array of objects).

    Args:
        records: List of record dicts.
        output_path: Path for the output file.
        metadata_columns: Metadata columns to include.

    Returns:
        Number of records written.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    filtered = [_select_columns(r, metadata_columns) for r in records]
    with open(output_path, "w") as f:
        json.dump(filtered, f, indent=2, ensure_ascii=False)
    return len(filtered)


def export_parquet(
    records: list[dict],
    output_path: Path,
    metadata_columns: list[str],
) -> int:
    """Export records to Parquet format using pandas.

    Falls back to JSONL if pandas/pyarrow are not available.

    Args:
        records: List of record dicts.
        output_path: Path for the output file.
        metadata_columns: Metadata columns to include.

    Returns:
        Number of records written.
    """
    filtered = [_select_columns(r, metadata_columns) for r in records]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import pandas as pd
        df = pd.DataFrame(filtered)
        df.to_parquet(output_path, index=False)
        return len(df)
    except ImportError:
        fallback = output_path.with_suffix(".jsonl")
        print(f"pandas not available, falling back to JSONL: {fallback}")
        return export_jsonl(records, fallback, metadata_columns)


@dataclass
class HFExporter:
    """Exports datasets in HuggingFace-compatible formats.

    Attributes:
        config: Export configuration.
    """

    config: ExportConfig = field(default_factory=ExportConfig)

    def export(
        self,
        records: list[dict],
        split_name: str = "train",
    ) -> dict[str, int]:
        """Export records to all configured formats.

        Args:
            records: List of record dicts to export.
            split_name: Dataset split name (train, validation, test).

        Returns:
            Dict mapping format -> number of records written.
        """
        output_dir = Path(self.config.output_dir) / self.config.dataset_name
        results: dict[str, int] = {}

        format_handlers = {
            "jsonl": (export_jsonl, ".jsonl"),
            "json": (export_json, ".json"),
            "parquet": (export_parquet, ".parquet"),
        }

        for fmt in self.config.formats:
            handler, ext = format_handlers.get(fmt, (export_jsonl, ".jsonl"))
            output_path = output_dir / f"{split_name}{ext}"
            count = handler(records, output_path, self.config.metadata_columns)
            results[fmt] = count
            print(f"Exported {count} records to {output_path} ({fmt})")

        self._write_dataset_card(output_dir, records)
        return results

    def _write_dataset_card(
        self,
        output_dir: Path,
        records: list[dict],
    ) -> None:
        """Write a HuggingFace dataset card (README.md).

        Args:
            output_dir: Dataset output directory.
            records: Records for computing stats.
        """
        categories = set()
        for r in records:
            cat = r.get("category", "unknown")
            categories.add(cat)

        card = f"""---
dataset_info:
  features:
    - name: instruction
      dtype: string
    - name: response
      dtype: string
    - name: category
      dtype: string
    - name: difficulty
      dtype: string
    - name: quality_score
      dtype: float64
  splits:
    - name: train
      num_examples: {len(records)}
---

# {self.config.dataset_name}

Synthetic instruction-response dataset generated by Synthetic Data Factory.

## Dataset Summary

- **Total examples**: {len(records)}
- **Categories**: {', '.join(sorted(categories))}
- **Metadata columns**: {', '.join(self.config.metadata_columns)}

## Usage

```python
from datasets import load_dataset
dataset = load_dataset("json", data_files="train.jsonl")
```
"""
        card_path = output_dir / "README.md"
        card_path.parent.mkdir(parents=True, exist_ok=True)
        with open(card_path, "w") as f:
            f.write(card)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export dataset to HF formats")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--formats", nargs="+", default=["jsonl"])
    parser.add_argument("--name", type=str, default="synthetic_dataset")
    args = parser.parse_args()

    records = []
    with open(args.input, "r") as f:
        for line in f:
            records.append(json.loads(line.strip()))

    config = ExportConfig(
        formats=args.formats,
        output_dir=args.output_dir,
        dataset_name=args.name,
    )
    exporter = HFExporter(config=config)
    results = exporter.export(records)

    print(f"Export complete: {results}")
