"""
setup.py — One-time setup: download Kaggle dataset + build vector index.

Run this ONCE before starting the app.

Usage:
  python setup.py                          # auto-detect or use sample data
  python setup.py --download               # download Kaggle dataset first
  python setup.py --category "Electronics" --limit 300
  python setup.py --force                  # rebuild index even if it exists
"""

import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))


def download_kaggle_dataset():
    """Download the Amazon Products Dataset from Kaggle."""
    try:
        import kaggle  # noqa — triggers kaggle auth check
    except ImportError:
        print("  kaggle package not found. Install with: pip install kaggle")
        print("  Then get your API key from: https://www.kaggle.com/settings → API → Create New Token")
        print("  Save it to: ~/.kaggle/kaggle.json")
        sys.exit(1)

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        print(f"  Kaggle API key not found at {kaggle_json}")
        print("  Get it from: https://www.kaggle.com/settings → API → Create New Token")
        sys.exit(1)

    out_dir = Path("./data_csv")
    out_dir.mkdir(exist_ok=True)

    print("  Downloading: asaniczka/amazon-products-dataset-2023-1-4m-products")
    print("  (This is ~700MB — takes a few minutes on first download)")

    os.system(
        f"kaggle datasets download asaniczka/amazon-products-dataset-2023-1-4m-products "
        f"--path {out_dir} --unzip"
    )

    csvs = list(out_dir.glob("*.csv"))
    if csvs:
        print(f"  Downloaded: {[f.name for f in csvs]}")
    else:
        print("  Warning: no CSV found after download — check kaggle output above")


def build_index(category: str, limit: int, force: bool):
    """Build the ChromaDB vector index."""
    from data import load_products
    from search.vector import VectorRetriever

    # Reload PRODUCTS with the user-specified settings
    print(f"\nLoading products (category='{category}', limit={limit})...")
    products = load_products(category=category, limit=limit)

    if not products:
        print("No products loaded — check your CSV path or category filter.")
        sys.exit(1)

    # Patch the module-level PRODUCTS so VectorRetriever uses these
    import data as data_module
    data_module.PRODUCTS = products

    # Also patch search modules that import PRODUCTS at module level
    import search.bm25 as bm25_module
    import importlib
    importlib.reload(bm25_module)

    print(f"\nBuilding vector index for {len(products)} products...")
    print(f"Estimated embedding cost: ~${len(products) * 0.00002:.4f} (OpenAI text-embedding-3-small)")

    v = VectorRetriever()
    v.build_index(force=force)

    print(f"\n✅ Setup complete!")
    print(f"   Products indexed: {len(products)}")
    print(f"   Category filter:  '{category}'")
    print(f"\nNext steps:")
    print("   Test pipeline:  python pipeline.py \"lightweight running shoe\"")
    print("   Launch UI:      streamlit run app.py")
    print("   Run eval:       python eval/ndcg.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SearchRAG setup")
    parser.add_argument("--download", action="store_true",
                        help="Download Kaggle dataset before building index")
    parser.add_argument("--category", default="Sports",
                        help="Category filter for products (default: Sports)")
    parser.add_argument("--limit",    type=int, default=500,
                        help="Max products to index (default: 500, ~$0.01 to embed)")
    parser.add_argument("--force",    action="store_true",
                        help="Rebuild vector index even if it already exists")
    parser.add_argument("--csv",      default=None,
                        help="Explicit path to CSV file")
    args = parser.parse_args()

    # Step 1: download if requested
    if args.download:
        print("Step 1: Downloading Kaggle dataset...")
        download_kaggle_dataset()
    else:
        print("Tip: run with --download to fetch the Kaggle dataset first.")
        print("     Continuing with auto-detected CSV or sample data...\n")

    # Step 2: build index
    build_index(category=args.category, limit=args.limit, force=args.force)
