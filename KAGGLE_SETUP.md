# Kaggle Dataset Setup

## Recommended dataset
**Amazon Products Dataset 2023 (1.4M Products)**
- Kaggle: `asaniczka/amazon-products-dataset-2023-1-4m-products`
- Fields: `title`, `category_name`, `product_description`, `price`, `stars`
- Size: ~700MB download, use 500 rows for SearchRAG (~$0.01 to embed)

## Step-by-step

### 1. Get your Kaggle API key
1. Go to https://www.kaggle.com/settings
2. Scroll to **API** → **Create New Token**
3. Download `kaggle.json`
4. Move it to `~/.kaggle/kaggle.json`
5. Run: `chmod 600 ~/.kaggle/kaggle.json`

### 2. Download and index

```bash
# Full setup: download + build index
python setup.py --download --category "Sports" --limit 500

# Or: manually download then build index
kaggle datasets download asaniczka/amazon-products-dataset-2023-1-4m-products
unzip amazon-products-dataset-2023-1-4m-products.zip -d ./data_csv/
python setup.py --category "Sports" --limit 500
```

### 3. Try other categories

```bash
python setup.py --category "Electronics" --limit 500 --force
python setup.py --category "Clothing" --limit 300 --force
python setup.py --category "" --limit 500 --force   # all categories
```

## Alternative Kaggle datasets

| Dataset | Slug | Notes |
|---------|------|-------|
| Amazon Products 2023 (recommended) | `asaniczka/amazon-products-dataset-2023-1-4m-products` | Best for this project |
| Amazon Products 100K | `joyshil0599/a-comprehensive-dataset-of-100k-amazon-products` | Smaller download |
| Amazon Product Data | `piyushjain16/amazon-product-data` | ~10K rows, quick testing |

## No Kaggle account?

No problem — SearchRAG works out of the box with 15 hardcoded sample products.
Just run `python setup.py` without `--download` and it uses the built-in data.
