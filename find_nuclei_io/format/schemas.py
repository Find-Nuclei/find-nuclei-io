"""Addresses of the published schemas each file points at with `$schema`."""

BASE = "https://find-nuclei.github.io/schemas"
RUN_SCHEMA = f"{BASE}/analytics-run/v1.json"
BUNDLE_SCHEMA = f"{BASE}/analytics-bundle/v1.json"
EXPRESSION_SCHEMA = f"{BASE}/expression/v1.json"

RUN_FOLDER = "find_nuclei"
MEASUREMENTS_FILE = "measurements.parquet"
EXPRESSION_FILE = "expression.parquet"
EXPRESSION_DESCRIPTOR = "expression.json"
LABELS_FOLDER = "labels"
LABEL_VALUE_COLUMN = "label_value"

# Reason: a row group holds whole genes and closes once it reaches this many values,
# so one gene is one small read (found by the row group's gene statistics) and the
# footer stays short (three columns per row group).
EXPRESSION_ROW_GROUP_VALUES = 131_072
