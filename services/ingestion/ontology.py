from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TableDef:
    name: str
    rls_column: str
    columns: set[str] = field(default_factory=set)


@dataclass
class JoinDef:
    left: str
    right: str
    on: str
    cardinality: str  # many_to_one | one_to_many | one_to_one


class OntologyRegistry:
    """Git-versioned YAML semantic ontology & join-graph registry."""

    def __init__(self, yaml_path: str | Path | None = None) -> None:
        path = Path(yaml_path) if yaml_path else Path(__file__).with_name("ontology.yaml")
        raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.version: str = str(raw.get("version", "1.0"))
        self.tables: dict[str, TableDef] = {}
        for tname, tdata in raw.get("tables", {}).items():
            self.tables[tname.lower()] = TableDef(
                name=tname.lower(),
                rls_column=str(tdata.get("rls_column", "tenant_id")).lower(),
                columns={str(c).lower() for c in tdata.get("columns", [])},
            )
        self.joins: list[JoinDef] = [
            JoinDef(
                left=str(j["left"]).lower(),
                right=str(j["right"]).lower(),
                on=str(j.get("on") or j.get(True, "")),
                cardinality=str(j["cardinality"]).lower(),
            )
            for j in raw.get("joins", [])
        ]

    def get_join(self, left: str, right: str) -> JoinDef | None:
        l_name, r_name = left.lower(), right.lower()
        for j in self.joins:
            if j.left == l_name and j.right == r_name:
                return j
            if j.left == r_name and j.right == l_name:
                # Reverse cardinality
                rev = "many_to_one" if j.cardinality == "one_to_many" else (
                    "one_to_many" if j.cardinality == "many_to_one" else j.cardinality
                )
                return JoinDef(left=l_name, right=r_name, on=j.on, cardinality=rev)
        return None
