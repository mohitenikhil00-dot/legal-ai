import csv
import re
import sqlite3

DB_PATH = "judgments.db"
CSV_PATH = "precedent_judgments.csv"


def clean_column(name: str) -> str:
    return re.sub(r"\W+", "_", name.strip().lower()).strip("_")


def load_csv_into_sqlite(csv_path: str = CSV_PATH, db_path: str = DB_PATH) -> int:
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError("CSV file must contain a header row.")

        cleaned_cols = [clean_column(col) for col in reader.fieldnames]
        rows = [
            [row.get(raw_col, "").strip() for raw_col in reader.fieldnames]
            for row in reader
        ]

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("DROP TABLE IF EXISTS judgments")
    col_defs = ", ".join(f'"{col}" TEXT' for col in cleaned_cols)
    cursor.execute(f"CREATE TABLE judgments ({col_defs})")

    placeholders = ", ".join("?" for _ in cleaned_cols)
    quoted_cols = ", ".join(f'"{col}"' for col in cleaned_cols)
    cursor.executemany(
        f"INSERT INTO judgments ({quoted_cols}) VALUES ({placeholders})",
        rows,
    )

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            message TEXT NOT NULL,
            matched_cases TEXT,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()
    return len(rows)


if __name__ == "__main__":
    total = load_csv_into_sqlite()
    print(f"Successfully loaded {total} judgment records into '{DB_PATH}'.")