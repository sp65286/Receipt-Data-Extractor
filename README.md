# Receipt Data Extractor

A local AI pipeline that extracts itemized data from grocery receipt images using a vision language model and exports the results to a structured CSV file. Runs fully offline with no API costs.

## Features

- Batch processes receipt images from a folder or accepts specific files
- Extracts store name, date, line items, and totals using a local vision model
- Detects and sums circled/marked prices on handwritten or annotated receipts
- Exports per-item rows and store-level spending summaries to CSV
- Skips already-processed images with `--only-new` flag for incremental runs
- Automatically resizes and compresses images to fit model context limits

## Tech Stack

- **Python 3** — application logic and CLI
- **Ollama (Qwen2.5VL)** — local vision language model for receipt parsing
- **Pillow** — image preprocessing and resizing
- **CSV** — structured output with per-item and summary rows

## Requirements

```bash
pip install ollama pillow
```

[Ollama](https://ollama.com) must be installed and running locally with the Qwen2.5VL model pulled:

```bash
ollama pull qwen2.5vl
```

## How to Run

**Process all receipts in the `receipts/` folder:**
```bash
python extractReceipts.py
```

**Process specific images:**
```bash
python extractReceipts.py receipts/receipt1.jpg receipts/receipt2.png
```

**Custom output file:**
```bash
python extractReceipts.py -o my_output.csv
```

**Skip already-processed images:**
```bash
python extractReceipts.py --only-new
```

## Output Format

The CSV contains three row types:

| Row Type | Description |
|---|---|
| `ITEM` | One row per extracted line item with name and price |
| `RECEIPT` | Receipt-level total for receipts with no extractable items |
| `STORE_SUMMARY` | Aggregated totals grouped by store |
| `OVERALL_SUMMARY` | Grand total across all processed receipts |

## Project Structure

```
receipt-data-extractor/
├── extractReceipts.py    # Vision model pipeline, CSV export, and CLI
├── receipts/             # Drop receipt images here
└── README.md
```
