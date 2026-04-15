"""
Demo script: Run the full pipeline on a synthetic test invoice
(No API key required — uses regex fallback + math reconstruction)
 
Usage:
  python demo.py
  python demo.py --image path/to/your/invoice.jpg
  python demo.py --simulate_damage fold_horizontal
"""
 
import sys
import json
import argparse
import logging
from pathlib import Path
 
# Ensure project root is importable
sys.path.insert(0, str(Path(__file__).parent))
 
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
 
from src.pipeline import InvoiceExtractionPipeline
from src.damage_detector import DamageDetector
 
 
def create_demo_invoice() -> str:
    """Create a synthetic invoice image for demo purposes."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        import tempfile
        import os
 
        # Create blank white invoice
        img = Image.new("RGB", (800, 1100), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
 
        # Try to use a font, fall back to default
        try:
            font_header = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
            font_body   = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
            font_small  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
        except Exception:
            font_header = ImageFont.load_default()
            font_body   = font_header
            font_small  = font_header
 
        # Header
        draw.rectangle([0, 0, 800, 80], fill=(26, 26, 46))
        draw.text((30, 20), "TAX INVOICE", font=font_header, fill=(124, 131, 253))
        draw.text((500, 25), "Infosys Technologies Ltd.", font=font_body, fill=(255, 255, 255))
 
        # Vendor info
        y = 100
        lines = [
            ("VENDOR:", "Infosys Technologies Ltd."),
            ("Address:", "Electronics City, Bangalore - 560100"),
            ("GSTIN:", "29AABCI1681G1ZW"),
            ("Email:", "billing@infosys.com"),
        ]
        for label, value in lines:
            draw.text((30, y), label, font=font_small, fill=(100, 100, 100))
            draw.text((160, y), value, font=font_body, fill=(20, 20, 20))
            y += 28
 
        # Invoice details
        y += 10
        draw.line([(30, y), (770, y)], fill=(200, 200, 200), width=1)
        y += 15
 
        details = [
            ("Invoice No:", "INV-2024-0847"),
            ("Invoice Date:", "15/03/2024"),
            ("Due Date:", "14/04/2024"),
            ("Payment Terms:", "Net 30"),
        ]
        for label, value in details:
            draw.text((30, y), label, font=font_small, fill=(100, 100, 100))
            draw.text((200, y), value, font=font_body, fill=(20, 20, 20))
            y += 28
 
        # Bill To
        y += 10
        draw.line([(30, y), (770, y)], fill=(200, 200, 200), width=1)
        y += 15
        draw.text((30, y), "BILL TO:", font=font_header, fill=(26, 26, 46))
        y += 30
        draw.text((30, y), "Wipro Limited", font=font_body, fill=(20, 20, 20))
        y += 24
        draw.text((30, y), "Sarjapur Road, Bangalore - 560035", font=font_small, fill=(60, 60, 60))
        y += 24
        draw.text((30, y), "GSTIN: 29AAACW5300G1Z9", font=font_small, fill=(60, 60, 60))
 
        # Line items table
        y += 40
        draw.rectangle([30, y, 770, y + 30], fill=(240, 240, 250))
        headers = ["Description", "Qty", "Unit Price", "Amount"]
        x_pos = [35, 450, 540, 660]
        for h, x in zip(headers, x_pos):
            draw.text((x, y + 7), h, font=font_small, fill=(50, 50, 100))
        y += 30
 
        items = [
            ("Software Development Services", "1", "₹35,000.00", "₹35,000.00"),
            ("Cloud Infrastructure Setup", "1", "₹12,500.00", "₹12,500.00"),
            ("Technical Consulting (20 hrs)", "20", "₹1,500.00", "₹30,000.00"),
        ]
        for desc, qty, up, amt in items:
            draw.line([(30, y), (770, y)], fill=(220, 220, 220), width=1)
            draw.text((35, y + 7), desc, font=font_small, fill=(30, 30, 30))
            draw.text((450, y + 7), qty, font=font_small, fill=(30, 30, 30))
            draw.text((540, y + 7), up, font=font_small, fill=(30, 30, 30))
            draw.text((660, y + 7), amt, font=font_small, fill=(30, 30, 30))
            y += 30
 
        # Totals
        y += 20
        draw.line([(400, y), (770, y)], fill=(180, 180, 180), width=1)
        y += 10
        totals = [
            ("Subtotal:", "₹77,500.00"),
            ("GST @ 18%:", "₹13,950.00"),
            ("Discount:", "₹0.00"),
        ]
        for label, val in totals:
            draw.text((480, y), label, font=font_small, fill=(80, 80, 80))
            draw.text((660, y), val, font=font_small, fill=(20, 20, 20))
            y += 28
 
        # Grand total
        draw.rectangle([400, y, 770, y + 40], fill=(26, 26, 46))
        draw.text((480, y + 10), "TOTAL DUE:", font=font_body, fill=(255, 255, 255))
        draw.text((620, y + 10), "₹91,450.00", font=font_body, fill=(124, 131, 253))
        y += 60
 
        # Bank details
        draw.text((30, y), "Bank: HDFC Bank  |  A/C: 50200012345678  |  IFSC: HDFC0001234", font=font_small, fill=(80, 80, 80))
 
        # Footer
        draw.rectangle([0, 1060, 800, 1100], fill=(26, 26, 46))
        draw.text((30, 1075), "Thank you for your business!", font=font_small, fill=(180, 180, 220))
 
        tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        img.save(tmp.name, quality=95)
        return tmp.name
 
    except Exception as e:
        logging.warning(f"Could not create demo invoice image: {e}")
        return None
 
 
def simulate_damage(image_path: str, damage_type: str) -> str:
    """Apply simulated damage to an invoice for demo purposes."""
    from PIL import Image
    import numpy as np
 
    img = Image.open(image_path).convert("RGB")
    arr = np.array(img)
    h, w = arr.shape[:2]
 
    if damage_type == "fold_horizontal":
        mid = h // 2

        arr[mid - 3:mid + 3, :] = 80
        arr[mid - 20:mid - 3, :] = 210
        arr[mid + 3:mid + 25, :] = 240

        print(f"  Applied: horizontal fold at y={mid}")
 
    elif damage_type == "fold_vertical":
        mid = w // 2
        arr[:, mid - 4:mid + 4] = 245
        arr[h // 3: h * 2 // 3, mid: mid + 80] = 252
        print(f"  Applied: vertical fold at x={mid}")
 
    elif damage_type == "missing_corner":
        arr[:h // 5, w * 3 // 4:] = 255
        print("  Applied: missing top-right corner")
 
    elif damage_type == "occlusion":
        arr[h // 3: h // 3 + 80, w // 4: w * 3 // 4] = 5
        print("  Applied: dark occlusion block")
 
    out_path = image_path.replace(".jpg", f"_damaged_{damage_type}.jpg")
    Image.fromarray(arr).save(out_path, quality=95)
    return out_path
 
def main():
    parser = argparse.ArgumentParser(description="Invoice Extractor Demo")
    parser.add_argument("--image", help="Path to invoice image (default: create synthetic)", default=None)
    parser.add_argument("--simulate_damage", help="Simulate damage: fold_horizontal | fold_vertical | missing_corner | occlusion", default=None)
    parser.add_argument("--api_key", help="OpenAI or Google API key (optional)", default=None)
    parser.add_argument("--model", help="LLM model: gpt-4o | gemini-2.0-flash", default="gpt-4o")
    parser.add_argument("--use_finetuned", action="store_true", help="Use local fine-tuned model (no API key needed)")
    parser.add_argument("--finetuned_path", help="Path to fine-tuned model", default="./models/invoice-extractor-lora")
    args = parser.parse_args()
 
    print("\n" + "=" * 60)
    print("  END-TO-END MULTI-LANGUAGE INVOICE EXTRACTOR")
    print("  GenAI Mini Project — Full Pipeline Demo")
    print("=" * 60 + "\n")
 
    # Get image
    if args.image:
        image_path = args.image
        print(f"Using provided image: {image_path}")
    else:
        print("Creating synthetic demo invoice...")
        image_path = create_demo_invoice()
        if not image_path:
            print("ERROR: Could not create demo invoice. Install Pillow: pip install Pillow")
            sys.exit(1)
        print(f"  Created: {image_path}")
 
    # Apply damage
    if args.simulate_damage:
        print(f"\nSimulating damage: {args.simulate_damage}")
        image_path = simulate_damage(image_path, args.simulate_damage)
        print(f"  Damaged image: {image_path}")
 
    # Build pipeline
    config = {
        "llm_model": args.model,
        "openai_api_key": args.api_key if args.api_key and "gpt" in args.model else None,
        "google_api_key": args.api_key if args.api_key and "gemini" in args.model else None,
        "ocr_backend": "easyocr",
        "use_finetuned_model": args.use_finetuned,
        "finetuned_model_path": args.finetuned_path if args.use_finetuned else None,
        "vector_store_path": "./data/vendor_db",
        "output_dir": "./outputs",
    }
 
    if args.use_finetuned:
        print(f"\n🔧 Using fine-tuned local model from: {args.finetuned_path}")
        print("   No API key required!\n")
    elif not args.api_key:
        print("\n⚠️  No API key provided — using regex fallback + math reconstruction")
        print("   For Gemini: python demo.py --api_key YOUR_KEY --model gemini-2.0-flash")
        print("   For local model: python demo.py --use_finetuned\n")
 
    # Run
    print("\n🚀 Starting Pipeline...\n")
    pipeline = InvoiceExtractionPipeline(config)
    result = pipeline.run(image_path)
 
    # Print results
    print("\n" + "=" * 60)
    print("  EXTRACTION RESULTS")
    print("=" * 60)
    print(f"  Language:         {result.language_detected.upper()}")
    print(f"  Processing Time:  {result.processing_time_seconds}s")
    print(f"  Damaged Regions:  {len(result.damaged_regions)}")
    print()
 
    source_symbols = {"EXTRACTED": "✓", "INFERRED": "~", "RECONSTRUCTED": "!", "LOW_CONFIDENCE": "?"}
 
    print(f"  {'Field':<30} {'Value':<30} {'Source':<18} {'Conf'}")
    print("  " + "-" * 85)
    for field_name, value in result.fields.items():
        if value is not None:
            source = result.field_sources.get(field_name, "EXTRACTED")
            conf = result.confidence_scores.get(field_name, 0.0)
            sym = source_symbols.get(source, "✓")
            val_str = str(value)[:28]
            print(f"  [{sym}] {field_name:<28} {val_str:<30} {source:<18} {conf:.0%}")
 
    print()
    print("  VALIDATION:")
    for check, res in result.validation_report.get("math_checks", {}).items():
        icon = "✅" if "PASS" in str(res) else "⚠️"
        print(f"    {icon} {check}: {res}")
 
    if result.validation_report.get("warnings"):
        print("\n  WARNINGS:")
        for w in result.validation_report["warnings"]:
            print(f"    ⚠️  {w}")
 
    print("\n  OUTPUT FILES:")
    print(f"    JSON:    ./outputs/{result.invoice_id}_*.json")
    print(f"    Excel:   ./outputs/{result.invoice_id}_*.xlsx")
    print(f"    Report:  ./outputs/{result.invoice_id}_*_report.txt")
 
    print("\n" + "=" * 60)
    print("  Legend: [✓] Extracted  [~] Inferred  [!] Reconstructed  [?] Low Confidence")
    print("=" * 60 + "\n")
 
 
if __name__ == "__main__":
    main()