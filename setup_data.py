import sys
import time

from src.data.build_db import build_db
from src.data.build_vector_store import build_vector_store


def main():
    print("=" * 60)
    print(" AB InBev QnA Agent — Data Setup")
    print("=" * 60)

    # ── Step 1: Structured data ──────────────────────────────────
    print("\n[1/2] Building SQLite database from CSVs...")
    t0 = time.time()
    try:
        build_db()
        print(f"      Done in {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"      ERROR: {e}")
        sys.exit(1)

    # ── Step 2: Unstructured data ────────────────────────────────
    print("\n[2/2] Building ChromaDB vector store from PDFs...")
    t0 = time.time()
    try:
        build_vector_store()
        print(f"      Done in {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"      ERROR: {e}")
        sys.exit(1)

    print("\n" + "=" * 60)
    print(" Setup complete. You can now run:  streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
