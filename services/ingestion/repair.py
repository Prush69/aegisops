from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class QuarantinedRow:
    row_number: int
    raw_row: list[str]
    reason: str


@dataclass
class CSVRepairResult:
    valid_rows: list[dict[str, Any]] = field(default_factory=list)
    quarantined_rows: list[QuarantinedRow] = field(default_factory=list)
    repaired_count: int = 0


class CSVRepairEngine:
    """Repairs messy CSVs (BOM, smart quotes, ragged rows, currency/numbers) and quarantines bad rows."""

    _CURRENCY_RE = re.compile(r"^\s*[\$\€\£]?\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*$")

    def __init__(
        self,
        expected_columns: list[str],
        numeric_columns: set[str] | None = None,
        required_columns: set[str] | None = None,
    ) -> None:
        self.expected_columns = expected_columns
        self.numeric_columns = numeric_columns or set()
        self.required_columns = required_columns or set()

    @staticmethod
    def _clean_text(raw: str) -> str:
        # Strip UTF-8 BOM and normalize smart quotes
        cleaned = raw.lstrip("\ufeff")
        cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
        return cleaned

    def repair_and_validate(self, raw_bytes: bytes) -> CSVRepairResult:
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw_bytes.decode("latin-1")
        text = self._clean_text(text)

        reader = csv.reader(io.StringIO(text))
        rows = list(reader)
        if not rows:
            return CSVRepairResult()

        header = [h.strip() for h in rows[0]]
        if header != self.expected_columns:
            # Attempt case-insensitive alignment if column count matches
            if [h.lower() for h in header] == [c.lower() for c in self.expected_columns]:
                header = list(self.expected_columns)
            else:
                return CSVRepairResult(
                    quarantined_rows=[QuarantinedRow(row_number=1, raw_row=header, reason=f"Header mismatch: {header}")]
                )

        result = CSVRepairResult()
        n_cols = len(self.expected_columns)

        for idx, raw_row in enumerate(rows[1:], start=2):
            if not any(cell.strip() for cell in raw_row):
                continue

            repaired = False
            row = [c.strip() for c in raw_row]

            # Repair ragged trailing empty cells or missing optional trailing cells
            if len(row) > n_cols and all(c == "" for c in row[n_cols:]):
                row = row[:n_cols]
                repaired = True
            elif len(row) < n_cols:
                # Pad missing trailing optional cells; quarantine if required columns end up empty
                row = row + [""] * (n_cols - len(row))
                repaired = True
            elif len(row) > n_cols:
                result.quarantined_rows.append(
                    QuarantinedRow(row_number=idx, raw_row=raw_row, reason=f"Expected {n_cols} cols, got {len(raw_row)}")
                )
                continue

            record: dict[str, Any] = dict(zip(self.expected_columns, row))
            missing_req = [c for c in self.required_columns if not record.get(c)]
            if missing_req:
                result.quarantined_rows.append(
                    QuarantinedRow(row_number=idx, raw_row=raw_row, reason=f"Missing required columns: {missing_req}")
                )
                continue

            bad_numeric = False
            for col in self.numeric_columns:
                val = record.get(col, "")
                m = self._CURRENCY_RE.match(val)
                if not m:
                    result.quarantined_rows.append(
                        QuarantinedRow(row_number=idx, raw_row=raw_row, reason=f"Invalid numeric value for {col}: {val!r}")
                    )
                    bad_numeric = True
                    break
                normalized = float(m.group(1).replace(",", ""))
                if val != str(normalized):
                    repaired = True
                record[col] = normalized

            if bad_numeric:
                continue

            if repaired:
                result.repaired_count += 1
            result.valid_rows.append(record)

        return result
