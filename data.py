"""
data.py — Product loader supporting both Kaggle CSV and hardcoded fallback.

Kaggle dataset (recommended):
  asaniczka/amazon-products-dataset-2023-1-4m-products

Download:
  pip install kaggle
  kaggle datasets download asaniczka/amazon-products-dataset-2023-1-4m-products
  unzip amazon-products-dataset-2023-1-4m-products.zip -d ./data_csv/

Usage in code:
  from data import load_products
  PRODUCTS = load_products()                                    # auto-detect CSV
  PRODUCTS = load_products(category="Sports & Outdoors", limit=500)
  PRODUCTS = load_products(csv_path="./data_csv/amazon.csv")   # explicit path
"""

import os
import glob
from pathlib import Path

# ── Kaggle CSV field mappings ─────────────────────────────────────────────────
# Maps Amazon Products Dataset 2023 columns → our internal schema.
# Adjust if you use a different Kaggle dataset with different column names.

FIELD_MAP = {
    "id":          ["asin", "product_id", "id"],
    "title":       ["title", "product_title", "name"],
    "category":    ["category_name", "category", "main_category"],
    "price":       ["price", "selling_price", "discounted_price"],
    "rating":      ["stars", "rating", "product_star_rating", "average_rating"],
    "description": ["product_description", "description", "about_product", "product_details"],
}

# ── Hardcoded fallback (used when no CSV is found) ────────────────────────────
SAMPLE_PRODUCTS = [
    {"id": "p001", "title": "Nike ZoomX Vaporfly NEXT% 2", "category": "Running Shoes",
     "price": 250, "rating": 4.8,
     "text": "Nike's fastest marathon racing shoe. Full-length carbon fiber plate and ZoomX foam. Weighs 6.6oz. Drop: 8mm. Best for road racing, tempo runs, marathons."},
    {"id": "p002", "title": "Brooks Ghost 15", "category": "Running Shoes",
     "price": 140, "rating": 4.7,
     "text": "Versatile everyday trainer with DNA Loft v3 cushioning. Wide toe box. Available in wide widths. Great for high mileage and beginners. Drop: 12mm."},
    {"id": "p003", "title": "Hoka Clifton 9", "category": "Running Shoes",
     "price": 145, "rating": 4.6,
     "text": "Maximum cushioning everyday trainer. Lightweight yet super plush. Wide platform for stability. Available in wide and extra-wide. Drop: 5mm."},
    {"id": "p004", "title": "Asics Gel-Kayano 30", "category": "Running Shoes",
     "price": 160, "rating": 4.5,
     "text": "Premium stability trainer for overpronators. Gel cushioning heel and forefoot. Structured support for flat feet. Available in wide widths."},
    {"id": "p005", "title": "Salomon X Ultra 4 GTX", "category": "Hiking Boots",
     "price": 180, "rating": 4.7,
     "text": "Waterproof hiking boot with Gore-Tex. Low to mid cut for agility. Contagrip outsole. Available in wide width. Great for day hikes and backpacking."},
    {"id": "p006", "title": "Merrell Moab 3 Waterproof Wide", "category": "Hiking Boots",
     "price": 120, "rating": 4.6,
     "text": "Best-selling waterproof hiking boot in wide and extra-wide. Vibram outsole. Comfortable from first wear. Great for wide feet and plantar fasciitis."},
    {"id": "p007", "title": "Manduka PRO Yoga Mat 6mm", "category": "Yoga Mats",
     "price": 120, "rating": 4.8,
     "text": "Professional yoga mat 6mm thick. Dense cushioning, lifetime guarantee. Superior non-slip grip. Closed-cell surface prevents bacteria. 71x24 inches."},
    {"id": "p008", "title": "Liforme Original Yoga Mat", "category": "Yoga Mats",
     "price": 150, "rating": 4.7,
     "text": "Alignment-marker yoga mat. Non-slip even when wet. 4.2mm thick eco-friendly natural rubber. Great for hot yoga and Bikram."},
    {"id": "p009", "title": "Optimum Nutrition Gold Standard Whey", "category": "Protein Powder",
     "price": 32, "rating": 4.8,
     "text": "Best-selling whey protein. 24g protein per serving, 5.5g BCAAs. Low fat and sugar. Mixes easily. 71 flavors. Great for muscle building, post-workout recovery."},
    {"id": "p010", "title": "Garden of Life Sport Organic Plant Protein", "category": "Protein Powder",
     "price": 38, "rating": 4.5,
     "text": "Certified organic vegan plant protein. 30g protein per serving. NSF certified for sport. No artificial sweeteners. Great for vegans and lactose intolerant athletes."},
    {"id": "p011", "title": "CEP Compression Socks Run Socks 3.0", "category": "Compression Socks",
     "price": 45, "rating": 4.7,
     "text": "Medical-grade graduated compression 20-30 mmHg. Reduces muscle fatigue on long runs and flights. Merino wool blend. Great for marathons and travel."},
    {"id": "p012", "title": "Garmin Forerunner 265 GPS Watch", "category": "GPS Watches",
     "price": 450, "rating": 4.7,
     "text": "Advanced GPS running watch. AMOLED display, Training Readiness, race predictor. Heart rate, SpO2, sleep. 13 day battery, 20 hours GPS. For serious runners."},
    {"id": "p013", "title": "Coros Pace 3 GPS Sport Watch", "category": "GPS Watches",
     "price": 229, "rating": 4.6,
     "text": "Lightweight 30g GPS running watch. 17 days smartwatch, 38 hours GPS battery. Training load, VO2 max. Best value GPS watch for serious runners."},
    {"id": "p014", "title": "TriggerPoint GRID Foam Roller", "category": "Recovery",
     "price": 35, "rating": 4.6,
     "text": "Multi-density foam roller for myofascial release. 3 surface zones mimic therapist hands. 13 inches. Great for IT band, quads, back recovery."},
    {"id": "p015", "title": "Theragun Prime Massage Gun", "category": "Recovery",
     "price": 299, "rating": 4.7,
     "text": "Professional percussion massage gun. 5 speeds, 16mm amplitude. 40dB quiet. 4 attachments, 2.5 hour battery. For muscle recovery and warm-up."},
]


def _find_csv() -> str | None:
    """Auto-detect the Kaggle CSV in common locations."""
    search_paths = [
        "./data_csv/*.csv",
        "./data/*.csv",
        "./*.csv",
        "./amazon*.csv",
        "./data_csv/amazon*.csv",
    ]
    for pattern in search_paths:
        matches = glob.glob(pattern)
        if matches:
            # Prefer files with 'amazon' or 'product' in the name
            for m in matches:
                name = Path(m).name.lower()
                if any(kw in name for kw in ("amazon", "product")):
                    return m
            return matches[0]
    return None


def _get_col(row, candidates: list[str], default=""):
    """Get first matching column from a row, with fallback."""
    for col in candidates:
        if col in row.index and row[col] is not None and str(row[col]).strip() not in ("", "nan", "None"):
            return row[col]
    return default


def _parse_price(val) -> float:
    """Parse price from various formats: '$29.99', '29.99', '₹299'."""
    if val is None:
        return 0.0
    s = str(val).replace(",", "").strip()
    # Remove currency symbols
    for sym in ("$", "£", "€", "₹", "¥"):
        s = s.replace(sym, "")
    s = s.strip()
    try:
        return round(float(s), 2)
    except (ValueError, TypeError):
        return 0.0


def load_products(
    csv_path: str = None,
    category: str = "110",
    limit: int = 500,
    min_description_length: int = 30,
) -> list[dict]:
    """
    Load products from a Kaggle CSV or fall back to hardcoded samples.

    Args:
        csv_path:   Explicit path to CSV. Auto-detected if None.
        category:   Filter rows where category contains this string (case-insensitive).
                    Pass None or "" to skip filtering (loads all categories).
        limit:      Max products to load. Keep ≤500 for manageable embedding costs.
        min_description_length: Skip products with very short descriptions.

    Returns:
        List of product dicts with keys: id, title, category, price, rating, text
    """
    try:
        import pandas as pd
    except ImportError:
        print("  pandas not installed — using sample products. Run: pip install pandas")
        return SAMPLE_PRODUCTS

    # Auto-detect CSV path
    resolved_path = csv_path or _find_csv()
    if not resolved_path or not Path(resolved_path).exists():
        print(f"  No Kaggle CSV found — using {len(SAMPLE_PRODUCTS)} sample products.")
        print("  To use real data:")
        print("    pip install kaggle pandas")
        print("    kaggle datasets download asaniczka/amazon-products-dataset-2023-1-4m-products")
        print("    unzip *.zip -d ./data_csv/")
        return SAMPLE_PRODUCTS

    print(f"  Loading products from: {resolved_path}")
    try:
        df = pd.read_csv(resolved_path, on_bad_lines="skip", low_memory=False)
    except Exception as e:
        print(f"  CSV read error: {e} — using sample products")
        return SAMPLE_PRODUCTS

    print(f"  Loaded {len(df)} rows, columns: {list(df.columns[:8])}")

    # Filter by category
    cat_col = next((c for c in FIELD_MAP["category"] if c in df.columns), None)
    if category and cat_col:
        mask = df[cat_col].astype(str).str.contains(category, case=False, na=False)
        df = df[mask]
        print(f"  After category filter '{category}': {len(df)} rows")

    # Drop rows missing title or description
    title_col = next((c for c in FIELD_MAP["title"] if c in df.columns), None)
    desc_col  = next((c for c in FIELD_MAP["description"] if c in df.columns), None)
    if title_col:
        df = df.dropna(subset=[title_col])
    if desc_col:
        df = df[df[desc_col].astype(str).str.len() >= min_description_length]

    df = df.head(limit).reset_index(drop=True)
    print(f"  Processing {len(df)} products...")

    products = []
    for i, row in df.iterrows():
        title    = str(_get_col(row, FIELD_MAP["title"]))[:200]
        category_val = str(_get_col(row, FIELD_MAP["category"]))[:100]
        desc     = str(_get_col(row, FIELD_MAP["description"]))[:600]
        price    = _parse_price(_get_col(row, FIELD_MAP["price"]))
        rating   = float(_get_col(row, FIELD_MAP["rating"], 0) or 0)

        # Build ID: prefer ASIN, fall back to index
        raw_id = _get_col(row, FIELD_MAP["id"])
        prod_id = str(raw_id) if raw_id else f"p{i:04d}"

        # Build searchable text blob
        text = f"{title}. Category: {category_val}. {desc}"

        products.append({
            "id":       prod_id,
            "title":    title,
            "category": category_val,
            "price":    price,
            "rating":   round(rating, 1),
            "text":     text,
        })

    print(f"  Ready: {len(products)} products loaded.")
    return products


# Module-level PRODUCTS — imported by BM25, vector, eval modules
# Uses Kaggle CSV if available, sample data otherwise
PRODUCTS = load_products()
