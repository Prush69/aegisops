from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

from services.ingestion.ontology import OntologyRegistry


class SQLPolicyError(ValueError):
    """Raised when a candidate SQL query violates AST, allowlist, fan-out, or RLS policy."""


class SQLPolicyCompiler:
    """AST-level SQL policy compiler using sqlglot for tenant RLS and fan-out safety."""

    def __init__(
        self,
        ontology: OntologyRegistry | None = None,
        max_limit: int = 200,
        dialect: str = "sqlite",
    ) -> None:
        self.ontology = ontology or OntologyRegistry()
        self.max_limit = max_limit
        self.dialect = dialect

    def compile(self, raw_sql: str, *, tenant_id: str) -> str:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", tenant_id):
            raise SQLPolicyError(f"Invalid tenant_id format: {tenant_id!r}")

        try:
            statements = sqlglot.parse(raw_sql, read=self.dialect)
        except Exception as exc:
            raise SQLPolicyError(f"SQL parse error: {exc}") from exc

        if len(statements) != 1 or statements[0] is None:
            raise SQLPolicyError("Exactly one SQL statement is permitted")

        tree = statements[0]
        if not isinstance(tree, exp.Select):
            raise SQLPolicyError(f"Only SELECT statements are permitted, got {type(tree).__name__}")

        if tree.find(exp.Union) is not None:
            raise SQLPolicyError("UNION queries are blocked by policy")

        # Validate tables & build alias map
        alias_to_table: dict[str, str] = {}
        referenced_tables: list[str] = []
        for tbl in tree.find_all(exp.Table):
            tname = tbl.name.lower()
            if tname not in self.ontology.tables:
                raise SQLPolicyError(f"Table {tname!r} is not in ontology allowlist")
            alias = (tbl.alias or tname).lower()
            alias_to_table[alias] = tname
            referenced_tables.append(tname)

        if not referenced_tables:
            raise SQLPolicyError("Query must reference at least one allowlisted table")

        # Validate columns
        for col in tree.find_all(exp.Column):
            cname = col.name.lower()
            if cname == "*":
                continue
            tbl_ref = col.table.lower() if col.table else None
            if tbl_ref:
                actual_table = alias_to_table.get(tbl_ref)
                if not actual_table:
                    raise SQLPolicyError(f"Unknown table/alias {tbl_ref!r} for column {cname!r}")
                if cname not in self.ontology.tables[actual_table].columns:
                    raise SQLPolicyError(f"Column {actual_table}.{cname} is not in ontology allowlist")
            else:
                if not any(cname in self.ontology.tables[t].columns for t in referenced_tables):
                    raise SQLPolicyError(f"Column {cname!r} is not in any referenced table allowlist")

        # Fan-out protection: check joins and aggregates
        base_table = referenced_tables[0]
        has_agg = any(tree.find(agg) is not None for agg in (exp.Sum, exp.Avg, exp.Count))
        for join in tree.find_all(exp.Join):
            joined_tbl_node = join.this
            if not isinstance(joined_tbl_node, exp.Table):
                raise SQLPolicyError("Subquery joins are not permitted")
            joined_name = joined_tbl_node.name.lower()
            join_def = self.ontology.get_join(base_table, joined_name)
            if not join_def:
                raise SQLPolicyError(f"Unregistered join between {base_table} and {joined_name}")
            if join_def.cardinality == "one_to_many" and has_agg:
                raise SQLPolicyError(
                    f"Fan-out join risk: aggregating across one_to_many join {base_table} -> {joined_name}"
                )

        # Inject tenant RLS WHERE predicate for the primary table/alias
        primary_tbl_node = tree.find(exp.Table)
        assert primary_tbl_node is not None
        primary_alias = (primary_tbl_node.alias or primary_tbl_node.name).lower()
        rls_col = self.ontology.tables[base_table].rls_column
        rls_predicate = exp.EQ(
            this=exp.Column(this=exp.to_identifier(rls_col), table=exp.to_identifier(primary_alias)),
            expression=exp.Literal.string(tenant_id),
        )
        existing_where = tree.args.get("where")
        if existing_where is not None:
            tree.set("where", exp.Where(this=exp.And(this=existing_where.this, expression=rls_predicate)))
        else:
            tree.set("where", exp.Where(this=rls_predicate))

        # Clamp or inject LIMIT
        limit_node = tree.args.get("limit")
        if limit_node is None:
            tree.set("limit", exp.Limit(expression=exp.Literal.number(self.max_limit)))
        else:
            try:
                requested = int(limit_node.expression.name)
                if requested > self.max_limit:
                    limit_node.set("expression", exp.Literal.number(self.max_limit))
            except Exception:
                limit_node.set("expression", exp.Literal.number(self.max_limit))

        return tree.sql(dialect=self.dialect)
