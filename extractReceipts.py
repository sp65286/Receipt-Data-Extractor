"""
Receipt Total Extractor
-----------------------
Uses Ollama (qwen2.5vl) to extract totals from receipt images
and writes results to a CSV file.

Usage:
    python extractReceipts.py                        # scans ./receipts/ folder
    python extractReceipts.py img1.jpg img2.png      # specific files
    python extractReceipts.py -o my_output.csv       # custom output file
"""

import ollama
import csv
import sys
import os
import argparse
import re
import json
import tempfile
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    Image = None

MODEL = "qwen2.5vl"
MAX_IMAGE_EDGE = 1400
JPEG_QUALITY = 82

TOTAL_PROMPT = """You are reading a receipt photo.

Return ONLY valid JSON (no markdown, no extra text) using exactly this schema:
{
  "store": "string",
  "date": "YYYY-MM-DD or Unknown",
  "used_circled_prices": true/false,
  "circled_prices": [number, ...],
    "closed_loop_prices": [number, ...],
  "total": number
}

Rules:
1) Identify marked prices only when the PRICE NUMBER is enclosed by a CLOSED pen/marker loop (oval/circle around the amount or whole line item).
2) Do NOT count numbers that are only crossed out, underlined, connected by arrows, or touched by open scribbles/lines without a closed loop.
3) If any closed-loop prices exist, set used_circled_prices=true and include those values in closed_loop_prices (and also in circled_prices for compatibility).
4) If no closed-loop prices exist, set used_circled_prices=false, closed_loop_prices=[], circled_prices=[] and total=the printed receipt grand total.
5) When used_circled_prices=true, total must be the sum of closed_loop_prices.
6) Prefer the line-item price amount (usually right side of the item row), not weight, quantity, tax %, or subtotal.
7) If store/date is not readable, use "Unknown".
8) If no usable amount is found, use total=0.00.
"""

ITEMS_PROMPT = """You are reading a receipt photo.

Return ONLY valid JSON (no markdown, no extra text) using exactly this schema:
{
    "store": "string",
    "date": "YYYY-MM-DD or Unknown",
    "items": [{"name": "string", "price": number}]
}

Rules:
1) Extract visible purchased line items into "items" as name+price pairs.
2) Exclude subtotal, tax, discounts, tender, and total rows.
3) Use the line-item price amount (usually right side), not quantity/weight.
4) If store/date is unreadable, use "Unknown".
5) If no line items are readable, return "items": [].
"""

VERIFY_PROMPT_TEMPLATE = """You are verifying marked prices on a receipt image.

Candidate prices found earlier: {candidates}

Return ONLY valid JSON:
{{
    "<candidate_price>": true/false,
    "<candidate_price>": true/false
}}

Rules:
1) Keep a candidate only if the PRICE DIGITS themselves are enclosed by a CLOSED pen/marker loop (oval/circle).
2) Exclude candidates that are only crossed by lines, touched by scribbles, underlined, or near marks that do not close around the number.
3) Include all candidate keys in the response.
"""


def prepare_image_for_model(image_path: str) -> tuple[str, str | None]:
    """Resize/compress image for vision context limits; returns (path_to_send, temp_file_to_cleanup)."""
    if Image is None:
        return image_path, None

    src = Path(image_path)
    tmp = tempfile.NamedTemporaryFile(prefix="receipt_", suffix=".jpg", delete=False)
    tmp_path = tmp.name
    tmp.close()

    with Image.open(src) as im:
        if im.mode in ("RGBA", "P"):
            im = im.convert("RGB")

        w, h = im.size
        max_edge = max(w, h)
        if max_edge > MAX_IMAGE_EDGE:
            scale = MAX_IMAGE_EDGE / max_edge
            new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
            im = im.resize(new_size, Image.Resampling.LANCZOS)

        im.save(tmp_path, format="JPEG", quality=JPEG_QUALITY, optimize=True)

    return tmp_path, tmp_path


def parse_total_response(text: str) -> dict:
    """Parse total-focused JSON response into normalized receipt fields."""
    payload = None

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        # Fallback: extract first JSON object from mixed model output.
        json_match = re.search(r"\{[\s\S]*\}", text)
        if json_match:
            try:
                payload = json.loads(json_match.group(0))
            except json.JSONDecodeError:
                payload = None

    if isinstance(payload, dict):
        store = str(payload.get("store", "Unknown")).strip() or "Unknown"
        date = str(payload.get("date", "Unknown")).strip() or "Unknown"

        used_circled = bool(payload.get("used_circled_prices", False))
        circled_prices = payload.get("circled_prices", [])
        closed_loop_prices = payload.get("closed_loop_prices", [])
        chosen_prices = closed_loop_prices if isinstance(closed_loop_prices, list) and closed_loop_prices else circled_prices

        marked_prices = []
        if isinstance(chosen_prices, list):
            for value in chosen_prices:
                try:
                    marked_prices.append(round(float(value), 2))
                except (TypeError, ValueError):
                    continue

        total_value = payload.get("total", 0)
        try:
            model_total = float(total_value)
        except (TypeError, ValueError):
            model_total = 0.0

        if used_circled and marked_prices:
            total = round(sum(marked_prices), 2)
        else:
            total = round(model_total, 2)

        raw_items = payload.get("items", payload.get("line_items", []))
        items = []
        if isinstance(raw_items, list):
            for entry in raw_items:
                if not isinstance(entry, dict):
                    continue
                name = str(entry.get("name", "")).strip()
                if not name:
                    name = str(entry.get("item", "")).strip()

                price_val = entry.get("price", entry.get("amount"))
                try:
                    price = round(float(price_val), 2)
                except (TypeError, ValueError):
                    continue

                if name:
                    items.append({"name": name, "price": price})

        if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
            date = "Unknown" if date.lower() != "unknown" else "Unknown"

        return {
            "total": total,
            "store": store,
            "date": date,
            "used_circled_prices": used_circled,
            "candidate_marked_prices": marked_prices,
            "items": items,
        }

    # Legacy fallback for non-JSON responses.
    total_match = re.search(r"TOTAL:\s*\$?([\d,]+\.?\d*)", text, re.IGNORECASE)
    store_match = re.search(r"STORE:\s*(.+)", text, re.IGNORECASE)
    date_match = re.search(r"DATE:\s*(.+)", text, re.IGNORECASE)

    total = float(total_match.group(1).replace(",", "")) if total_match else 0.0
    store = store_match.group(1).strip() if store_match else "Unknown"
    date = date_match.group(1).strip() if date_match else "Unknown"
    return {
        "total": round(total, 2),
        "store": store,
        "date": date,
        "used_circled_prices": False,
        "candidate_marked_prices": [],
    }


def parse_items_response(text: str) -> dict:
    """Parse item-focused JSON response for store/date/items."""
    payload = extract_payload(text)
    if not isinstance(payload, dict):
        return {"store": "Unknown", "date": "Unknown", "items": []}

    store = str(payload.get("store", "Unknown")).strip() or "Unknown"
    date = str(payload.get("date", "Unknown")).strip() or "Unknown"

    if not re.match(r"^\d{4}-\d{2}-\d{2}$", date):
        date = "Unknown" if date.lower() != "unknown" else "Unknown"

    raw_items = payload.get("items", payload.get("line_items", []))
    items = []
    if isinstance(raw_items, list):
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", "")).strip() or str(entry.get("item", "")).strip()
            price_val = entry.get("price", entry.get("amount"))
            try:
                price = round(float(price_val), 2)
            except (TypeError, ValueError):
                continue
            if name:
                items.append({"name": name, "price": price})

    return {
        "store": store,
        "date": date,
        "items": items,
    }


def extract_payload(text: str) -> dict | None:
    """Best-effort JSON object extraction from model output."""
    try:
        payload = json.loads(text)
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        json_match = re.search(r"\{[\s\S]*\}", text)
        if not json_match:
            return None
        try:
            payload = json.loads(json_match.group(0))
            return payload if isinstance(payload, dict) else None
        except json.JSONDecodeError:
            return None


def verify_closed_loop_prices(image_path: str, candidate_prices: list[float]) -> list[float]:
    """Run a focused verification pass to reduce false positives in marked prices."""
    if not candidate_prices:
        return []

    verify_prompt = VERIFY_PROMPT_TEMPLATE.format(candidates=", ".join(f"{p:.2f}" for p in candidate_prices))
    try:
        response = ollama.chat(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": verify_prompt,
                    "images": [image_path],
                }
            ],
        )
        payload = extract_payload(response["message"]["content"].strip())
        if not payload:
            return []

        rounded_candidates = [round(c, 2) for c in candidate_prices]

        verified = []
        if isinstance(payload, dict):
            for candidate in rounded_candidates:
                key = f"{candidate:.2f}"
                raw_val = payload.get(key)
                if raw_val is None:
                    raw_val = payload.get(str(candidate))

                is_marked = False
                if isinstance(raw_val, bool):
                    is_marked = raw_val
                elif isinstance(raw_val, str):
                    is_marked = raw_val.strip().lower() in {"true", "yes", "1"}
                elif isinstance(raw_val, (int, float)):
                    is_marked = bool(raw_val)

                if is_marked:
                    verified.append(candidate)

        # Preserve order and remove duplicates.
        deduped = []
        for v in verified:
            if v not in deduped:
                deduped.append(v)
        return deduped
    except Exception:
        return []


def extract_from_image(image_path: str) -> dict:
    """Send image to Ollama and parse the response."""
    filename = Path(image_path).name
    prepared_image = image_path
    temp_file = None

    try:
        prepared_image, temp_file = prepare_image_for_model(image_path)

        total_response = ollama.chat(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": TOTAL_PROMPT,
                    "images": [prepared_image],
                }
            ],
        )

        total_text = total_response["message"]["content"].strip()
        parsed = parse_total_response(total_text)

        total = parsed["total"]
        store = parsed["store"]
        date = parsed["date"]
        items = parsed["items"]

        # Optional second-pass verification for circled-price receipts.
        verified = []
        if parsed["used_circled_prices"]:
            verified = verify_closed_loop_prices(prepared_image, parsed["candidate_marked_prices"])
            if verified:
                total = round(sum(verified), 2)

        items_response = ollama.chat(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": ITEMS_PROMPT,
                    "images": [prepared_image],
                }
            ],
        )
        items_text = items_response["message"]["content"].strip()
        item_data = parse_items_response(items_text)
        items = item_data["items"]

        if store == "Unknown" and item_data["store"] != "Unknown":
            store = item_data["store"]
        if date == "Unknown" and item_data["date"] != "Unknown":
            date = item_data["date"]

        # If this receipt uses circled prices, filter items to include only verified circled items.
        if parsed["used_circled_prices"]:
            if verified:
                allowed = {round(v, 2) for v in verified}
            else:
                # Fallback: use candidate_marked_prices if verification returned nothing
                allowed = {round(v, 2) for v in parsed.get("candidate_marked_prices", [])}

            filtered = []
            for it in items:
                try:
                    p = round(float(it.get("price", 0.0)), 2)
                except (TypeError, ValueError):
                    continue
                if p in allowed:
                    filtered.append(it)

            items = filtered

        return {
            "file": filename,
            "store": store,
            "date": date,
            "total": total,
            "items": items,
            "status": "ok",
            "raw_response": f"[TOTAL]\n{total_text}\n\n[ITEMS]\n{items_text}",
        }

    except ollama.ResponseError as e:
        print(f"  [!] Ollama error for {filename}: {e}")
        return {"file": filename, "store": "", "date": "", "total": 0.0, "items": [], "status": f"error: {e}", "raw_response": ""}
    except Exception as e:
        print(f"  [!] Unexpected error for {filename}: {e}")
        return {"file": filename, "store": "", "date": "", "total": 0.0, "items": [], "status": f"error: {e}", "raw_response": ""}
    finally:
        if temp_file and os.path.exists(temp_file):
            os.remove(temp_file)


def find_images(folder: str) -> list[str]:
    """Find all jpg/png images in a folder."""
    exts = {".jpg", ".jpeg", ".png"}
    folder_path = Path(folder)
    return sorted([str(p) for p in folder_path.iterdir() if p.suffix.lower() in exts])


def write_csv(results: list[dict], output_path: str):
    """Write item-level detail rows plus store and overall summary rows."""
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "row_type",
                "file",
                "store",
                "date",
                "item",
                "item_price",
                "receipt_total",
                "status",
                "summary_metric",
                "summary_value",
                "notes",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()

        # Detail rows: one row per extracted item; errors as receipt rows.
        for result in results:
            if result["status"] != "ok":
                writer.writerow({
                    "row_type": "RECEIPT",
                    "file": result["file"],
                    "store": result.get("store", ""),
                    "date": result.get("date", ""),
                    "receipt_total": round(result.get("total", 0.0), 2),
                    "status": result["status"],
                    "notes": "Extraction failed",
                })
                continue

            items = result.get("items", [])
            if not items:
                writer.writerow({
                    "row_type": "RECEIPT",
                    "file": result["file"],
                    "store": result["store"],
                    "date": result["date"],
                    "receipt_total": round(result["total"], 2),
                    "status": "ok",
                    "notes": "No line items extracted",
                })
                continue

            for item in items:
                writer.writerow({
                    "row_type": "ITEM",
                    "file": result["file"],
                    "store": result["store"],
                    "date": result["date"],
                    "item": item.get("name", ""),
                    "item_price": round(item.get("price", 0.0), 2),
                    "receipt_total": round(result["total"], 2),
                    "status": "ok",
                })

        writer.writerow({})

        # Summary rows.
        ok_results = [r for r in results if r["status"] == "ok"]
        grand_total = round(sum(r["total"] for r in ok_results), 2)
        grand_item_count = sum(len(r.get("items", [])) for r in ok_results)
        grand_item_sum = round(sum(item.get("price", 0.0) for r in ok_results for item in r.get("items", [])), 2)

        store_rollup = {}
        for r in ok_results:
            key = r.get("store", "Unknown") or "Unknown"
            if key not in store_rollup:
                store_rollup[key] = {
                    "receipt_count": 0,
                    "item_count": 0,
                    "item_price_sum": 0.0,
                    "receipt_total_sum": 0.0,
                }
            store_rollup[key]["receipt_count"] += 1
            store_rollup[key]["item_count"] += len(r.get("items", []))
            store_rollup[key]["item_price_sum"] += sum(item.get("price", 0.0) for item in r.get("items", []))
            store_rollup[key]["receipt_total_sum"] += r["total"]

        writer.writerow({"row_type": "SUMMARY", "notes": "By store"})
        for store_name in sorted(store_rollup):
            values = store_rollup[store_name]
            writer.writerow({"row_type": "STORE_SUMMARY", "store": store_name, "summary_metric": "receipt_count", "summary_value": values["receipt_count"]})
            writer.writerow({"row_type": "STORE_SUMMARY", "store": store_name, "summary_metric": "item_count", "summary_value": values["item_count"]})
            writer.writerow({"row_type": "STORE_SUMMARY", "store": store_name, "summary_metric": "item_price_sum", "summary_value": round(values["item_price_sum"], 2)})
            writer.writerow({"row_type": "STORE_SUMMARY", "store": store_name, "summary_metric": "receipt_total_sum", "summary_value": round(values["receipt_total_sum"], 2)})

        writer.writerow({"row_type": "SUMMARY", "notes": "Overall"})
        writer.writerow({"row_type": "OVERALL_SUMMARY", "summary_metric": "receipt_count", "summary_value": len(ok_results)})
        writer.writerow({"row_type": "OVERALL_SUMMARY", "summary_metric": "item_count", "summary_value": grand_item_count})
        writer.writerow({"row_type": "OVERALL_SUMMARY", "summary_metric": "item_price_sum", "summary_value": grand_item_sum})
        writer.writerow({"row_type": "OVERALL_SUMMARY", "summary_metric": "receipt_total_sum", "summary_value": grand_total})

    return grand_total


def load_existing_results(csv_path: str) -> list[dict]:
    """Load previously written CSV and reconstruct receipt-level results.

    Returns a list of result dicts matching the in-memory format used by write_csv.
    """
    path = Path(csv_path)
    if not path.exists():
        return []

    grouped: dict[str, dict] = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rtype = (row.get("row_type") or "").strip()
            file = (row.get("file") or "").strip()
            if not file:
                continue

            if file not in grouped:
                grouped[file] = {
                    "file": file,
                    "store": row.get("store", "").strip(),
                    "date": row.get("date", "").strip(),
                    "total": 0.0,
                    "items": [],
                    "status": "ok",
                }

            if rtype == "ITEM":
                try:
                    price = float(row.get("item_price") or 0.0)
                except (TypeError, ValueError):
                    price = 0.0
                grouped[file]["items"].append({"name": row.get("item", "").strip(), "price": price})

            if rtype == "RECEIPT":
                try:
                    grouped[file]["total"] = float(row.get("receipt_total") or 0.0)
                except (TypeError, ValueError):
                    grouped[file]["total"] = 0.0

    # Post-process: ensure totals for item-only receipts are preserved
    results = []
    for file, data in grouped.items():
        if not data["total"] and data["items"]:
            data["total"] = round(sum(item.get("price", 0.0) for item in data["items"]), 2)
        results.append(data)

    return results


def main():
    global MODEL
    parser = argparse.ArgumentParser(description="Extract receipt totals using Ollama qwen")
    parser.add_argument("images", nargs="*", help="Image files to process (default: ./receipts/ folder)")
    parser.add_argument("-o", "--output", default="receipt_totals.csv", help="Output CSV filename")
    parser.add_argument("--only-new", action="store_true", help="If set, skip images already present in the output CSV and append only new results")
    parser.add_argument("-f", "--folder", default="receipts", help="Folder to scan if no images specified")
    parser.add_argument("--model", default=MODEL, help=f"Ollama model to use (default: {MODEL})")
    args = parser.parse_args()

    MODEL = args.model

    # Determine images to process
    if args.images:
        images = args.images
    else:
        images = find_images(args.folder)
        if not images:
            print(f"No .jpg/.png images found in './{args.folder}/'")
            print("Either create a 'receipts/' folder with images, or pass image paths directly.")
            sys.exit(1)

    # If only-new requested, load existing CSV and skip those files
    existing_results = []
    if args.only_new and Path(args.output).exists():
        existing_results = load_existing_results(args.output)
        processed = {r["file"] for r in existing_results}
        images = [i for i in images if Path(i).name not in processed]
        if not images:
            print("No new images to process. Exiting.")
            sys.exit(0)

    print(f"Using model: {MODEL}")
    print(f"Processing {len(images)} receipt(s)...\n")

    results = []
    for i, img_path in enumerate(images, 1):
        print(f"[{i}/{len(images)}] {Path(img_path).name} ...", end=" ", flush=True)
        result = extract_from_image(img_path)
        results.append(result)

        if result["status"] == "ok":
            item_count = len(result.get("items", []))
            print(f"${result['total']:.2f}  ({result['store']}, {item_count} item(s))")
        else:
            print(f"FAILED — {result['status']}")

    # Combine with existing results if any and write CSV
    all_results = existing_results + results if existing_results else results
    grand_total = write_csv(all_results, args.output)

    ok_count = sum(1 for r in results if r["status"] == "ok")
    print(f"\n{'─'*40}")
    print(f"Processed:   {ok_count}/{len(results)} receipts successfully")
    print(f"Grand total: ${grand_total:.2f}")
    print(f"Saved to:    {args.output}")


if __name__ == "__main__":
    main()