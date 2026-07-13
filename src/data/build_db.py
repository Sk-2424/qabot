import sqlite3
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, "static_data", "structured_data")
DB_PATH = os.path.join(BASE_DIR, "data", "abinbev.db")

CSV_TABLE_MAP = {
    "sales_data.csv": "sales",
    "product_master.csv": "product_master",
    "inventory.csv": "inventory",
    "marketing_campaign.csv": "marketing_campaign",
    "distributor_master.csv": "distributor_master",
}

DATE_COLUMNS = {
    "sales": ["sale_date"],
    "product_master": ["launch_date"],
    "inventory": ["last_restock_date"],
    "marketing_campaign": ["start_date", "end_date"],
}


def build_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Enable WAL mode for better concurrent read performance
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.fetchone()

    for csv_file, table_name in CSV_TABLE_MAP.items():
        csv_path = os.path.join(DATA_DIR, csv_file)
        if not os.path.exists(csv_path):
            print(f"  [SKIP] {csv_file} not found at {csv_path}")
            continue

        df = pd.read_csv(csv_path, encoding="utf-8-sig")  # utf-8-sig strips BOM from sales_data.csv

        # Normalise column names: lowercase + strip whitespace
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

        # Parse date columns as strings in ISO format so SQLite stores them consistently
        for col in DATE_COLUMNS.get(table_name, []):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce").dt.strftime("%Y-%m-%d")

        df.to_sql(table_name, conn, if_exists="replace", index=False)
        print(f"  [OK] {table_name:<25} {len(df):>5} rows  |  cols: {', '.join(df.columns)}")

    _create_indexes(cursor)
    conn.commit()
    conn.close()

    print(f"\nDatabase written to: {DB_PATH}")
    _verify_db()


def _create_indexes(cursor):
    indexes = [
        ("idx_sales_date",        "sales",              "sale_date"),
        ("idx_sales_product",     "sales",              "product_id"),
        ("idx_sales_distributor", "sales",              "distributor_id"),
        ("idx_sales_campaign",    "sales",              "campaign_id"),
        ("idx_sales_region",      "sales",              "region"),
        ("idx_sales_city",        "sales",              "city"),
        ("idx_inv_product",       "inventory",          "product_id"),
        ("idx_inv_warehouse",     "inventory",          "warehouse"),
        ("idx_campaign_product",  "marketing_campaign", "product_id"),
    ]
    for idx_name, table, col in indexes:
        cursor.execute(
            f"CREATE INDEX IF NOT EXISTS {idx_name} ON {table}({col});"
        )


def _verify_db():
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
    tables = [r[0] for r in cursor.fetchall()]

    print("\nVerification:")
    for table in tables:
        cursor.execute(f"SELECT COUNT(*) FROM {table};")
        count = cursor.fetchone()[0]
        cursor.execute(f"PRAGMA table_info({table});")
        cols = [r[1] for r in cursor.fetchall()]
        print(f"  {table:<25} {count:>5} rows  |  {len(cols)} columns")

    conn.close()


def get_schema_description() -> str:
    """Returns a human-readable schema string for use in LLM system prompts."""
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
    tables = [r[0] for r in cursor.fetchall()]

    lines = ["SQLite database: abinbev.db", ""]
    for table in tables:
        cursor.execute(f"PRAGMA table_info({table});")
        cols = cursor.fetchall()
        cursor.execute(f"SELECT COUNT(*) FROM {table};")
        count = cursor.fetchone()[0]
        col_defs = ", ".join(f"{c[1]} ({c[2] or 'TEXT'})" for c in cols)
        lines.append(f"Table: {table}  ({count} rows)")
        lines.append(f"  Columns: {col_defs}")
        lines.append("")

    conn.close()
    return "\n".join(lines)


if __name__ == "__main__":
    print(f"Loading CSVs from: {DATA_DIR}")
    print(f"Target database  : {DB_PATH}\n")
    build_db()
    print("\n--- Schema ---")
    print(get_schema_description())
