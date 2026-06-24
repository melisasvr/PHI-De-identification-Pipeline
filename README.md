# PHI De-identification Pipeline

A production-grade, HIPAA Safe Harbor compliant pipeline for scrubbing Protected Health Information (PHI) from clinical notes, PDFs, and audio transcripts built for AI research dataset preparation.

---

## Current Evaluation Results

- Tested against a 4-document labeled dataset (i2b2/n2c2 annotation format):

| Metric | Score |
|---|---|
| **Precision** | 100.0% |
| **Recall** | 90.9% |
| **F1 Score** | 95.2% |

Per-category breakdown:

| Category | F1 | Status |
|---|---|---|
| DATE_OF_BIRTH | 1.000 | ✓ |
| SSN | 1.000 | ✓ |
| PHONE | 1.000 | ✓ |
| FAX | 1.000 | ✓ |
| MRN | 1.000 | ✓ |
| HOSPITAL | 1.000 | ✓ |
| PROVIDER | 1.000 | ✓ |
| DATE | 1.000 | ✓ |
| EMAIL | 1.000 | ✓ |
| LOCATION | 1.000 | ✓ |
| ZIP_CODE | 1.000 | ✓ |
| IP_ADDRESS | 1.000 | ✓ |
| AGE | 1.000 | ✓ |
| ACCOUNT | 1.000 | ✓ |
| NAME | 0.667 | ~ (recall gap — see Roadmap) |
| LICENSE | 0.667 | ~ (recall gap — see Roadmap) |

---

## Project Structure

```
PHI De-identification Pipeline/
├── phi_detector.py          # Tier 1 (regex) + Tier 2 (NER) + Tier 3 (context boost)
├── surrogate_generator.py   # Smart surrogate replacement engine
├── pipeline.py              # Main orchestrator
├── api.py                   # FastAPI REST gateway
├── evaluator.py             # Precision / Recall / F1 evaluation
├── test_pipeline.py         # Full test suite (85 tests)
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full test suite

```bash
python test_pipeline.py
```

Expected output:
```
══ [1] Import Check
  ✓ phi_detector imports successfully
  ✓ surrogate_generator imports successfully
  ✓ pipeline imports successfully
  ✓ evaluator imports successfully

══ [2] PHI Detector — all 18 HIPAA identifier categories
  ✓ Patient name with middle initial (Sarah J. Thompson)
  ✓ FAX number detected as FAX
  ✓ FAX number NOT mis-tagged as PHONE
  ... (42 detector tests)

══ [3] Surrogate Generator — format & consistency
  ✓ Same name → same surrogate (consistency cache)
  ✓ Same doc_seed → same date shift (reproducibility)
  ... (9 surrogate tests)

══ [4] Pipeline Integration — surrogate / redact / tag modes
  ✓ Surrogate mode: 14 PHI items detected
  ✓ Redact mode: [SSN] tag present
  ✓ Tag mode: SSN wrapped in PHI tag
  ... (19 integration tests)

══ [5] Evaluation — Precision / Recall / F1
  OVERALL    P=1.000   R=0.909   F1=0.952

  ALL 85 TESTS PASSED ✓
```

With optional flags:

```bash
python test_pipeline.py --verbose    # show every detected PHI span
python test_pipeline.py --api        # also test the live API (start uvicorn first)
```

### 3. Use the pipeline directly

```python
from pipeline import PHIPipeline

pipeline = PHIPipeline(mode="surrogate", confidence_threshold=0.75)

report = pipeline.process("""
Patient: Sarah J. Thompson
DOB: 03/22/1978
SSN: 284-56-9012
Phone: (617) 555-0192
Attending: Dr. Marcus R. Collins, MD
Admitted to Boston Medical Center on October 24, 2023.
""")

print(report.deidentified_text)
print(report.summary())
```

Output:
```
Patient: Linda Vasquez
DOB: 09/10/1978
248-24-8825
(348) 286-3832
Attending: Dr. Patel, MD
Admitted to Regional Medical Center on April 13, 2024.

── De-identification Report ──────────────────────
  PHI items found   : 7
  Date shift        : 172 days
  HIPAA Safe Harbor : ✓ Compliant
```

### 4. Run the evaluation

```bash
python evaluator.py
```

### 5. Start the API server

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

Open **http://127.0.0.1:8000/docs** for the interactive Swagger UI.

### 6. Test the API (open a second terminal)

```bash
python test_pipeline.py --api
```

Or with a quick manual test:

```bash
python test_api.py
```

---

## Detection Engine

### Three-Tier Architecture

**Tier 1 — Regex** (structured PHI, confidence 0.90–0.99)
Covers: SSN, Phone, Fax, Email, Dates, DOB, MRN, NPI/DEA, Account numbers, ZIP codes, IP addresses, URLs, Device IDs.
28 pre-compiled patterns. FAX is evaluated before PHONE to prevent mis-tagging.

**Tier 2 — NER Patterns** (unstructured PHI, confidence 0.85–0.97)
Covers: Patient names (including middle initials), provider names with titles (Dr./MD/NP), hospital and clinic names, street addresses, emergency contact names.

**Tier 3 — Context Boost**
Detects clinical vocabulary (`admitted`, `diagnosis`, `medication`, `prescription`, etc.) and adds +0.05 confidence to NAME, DATE, LOCATION spans when clinical context is confirmed.

### Key Pattern Fixes Applied

| Issue | Fix |
|---|---|
| `Fax: 800-555-9999` mis-tagged as PHONE | FAX defined before PHONE in patterns dict; FAX confidence raised to 0.99 |
| `MRN: MRN-99234` (double prefix) missed | Pattern now matches optional `MRN-` prefix in the value field |
| `Account No: ACC-77744` missed | Added `Account\s+No\.?[:\s]+` and `Insurance Account #:` formats |
| `IL 60601` ZIP missed | Added `[A-Z]{2}\s+\d{5}` state+ZIP pattern at 0.92 confidence |
| `Sarah J. Thompson` middle initial missed | NAME_PATTERN updated to `[A-Z][a-z]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][a-z]+)+` |
| Date shift not reproducible | `date_shift_days` now uses seeded `random.Random(doc_seed)` instead of global `random` |

---

## Surrogate Generation

Same original → same surrogate within a document (hash-seeded cache).
Same `doc_seed` → same date shift (seeded RNG, reproducible).

| PHI Type | Strategy | Example |
|---|---|---|
| Patient Name | Faker name, hash-seeded | Sarah Thompson → Linda Vasquez |
| Provider | Preserves title + suffix | Dr. Collins, MD → Dr. Patel, MD |
| Dates | Shifted ±30–365 days (consistent per doc) | Oct 24, 2023 → Apr 13, 2024 |
| DOB | Same shift, preserves label | DOB: 03/22/1978 → DOB: 09/10/1978 |
| SSN | Valid-format fake SSN | 284-56-9012 → 807-37-4078 |
| Phone / Fax | Format-matched, no extension | (617) 555-0192 → (348) 286-3832 |
| Email | Fake research domain | s.t@gmail.com → patient3821@medical-research.org |
| MRN | Same-length digit replacement | MRN-7823451 → MRN-2947631 |
| ZIP | Keeps first 3 digits (region) | 02118 → 02194 |
| Hospital | Generic anonymized name | Boston Medical → Regional Medical Center |
| Age | Shifted ±2 years | 45-year-old → 46-year-old |

### Redaction Modes

| Mode | Output | Use case |
|---|---|---|
| `surrogate` | Realistic fake values | AI downstream tools — preserves semantic context |
| `redact` | `[CATEGORY]` tags | Strict removal, audit trails |
| `tag` | `<PHI type="SSN">...</PHI>` | Annotation, review workflows |

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service health + uptime |
| GET | `/metrics` | Request counts, PHI detected totals |
| POST | `/deidentify` | Single note de-identification |
| POST | `/deidentify/batch` | Batch (max 100 docs) |
| POST | `/deidentify/file` | Upload .txt file |
| POST | `/evaluate` | Evaluate against labeled gold spans |
| GET | `/evaluate/demo` | Run built-in evaluation dataset |

### Chain into Your AI Assistant

```python
import urllib.request, json

def process_clinical_note(raw_note: str) -> str:
    # Step 1: De-identify
    payload = json.dumps({"text": raw_note, "mode": "surrogate"}).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8000/deidentify",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())

    safe_text = result["deidentified_text"]
    print(f"Scrubbed {result['phi_count']} PHI items before sending to AI.")

    # Step 2: Send safe text to your AI assistant
    return your_ai_assistant.analyze(safe_text)
```

---

## HIPAA Safe Harbor Compliance

Targets 45 CFR §164.514(b) — all 18 PHI identifier types:

| # | Identifier | Covered By |
|---|---|---|
| 1 | Names | NAME, PROVIDER |
| 2 | Geographic subdivisions | LOCATION, ZIP_CODE |
| 3 | Dates (except year) | DATE, DATE_OF_BIRTH |
| 4 | Phone numbers | PHONE |
| 5 | Fax numbers | FAX |
| 6 | Email addresses | EMAIL |
| 7 | SSNs | SSN |
| 8 | Medical record numbers | MRN |
| 9 | Health plan beneficiary numbers | ACCOUNT |
| 10 | Account numbers | ACCOUNT |
| 11 | Certificate/license numbers | LICENSE |
| 12 | Vehicle identifiers | (regex-extensible) |
| 13 | Device identifiers | DEVICE_ID |
| 14 | Web URLs | URL |
| 15 | IP addresses | IP_ADDRESS |
| 16 | Biometric identifiers | (audio/image pipeline needed) |
| 17 | Full-face photographs | (image pipeline needed) |
| 18 | Any other unique identifying number | MRN, ACCOUNT, LICENSE |

> ⚠️ Always have a HIPAA Privacy Officer review de-identified datasets before research use.

---

## Roadmap

- [ ] Upgrade Tier 2 NER to `obi/deid_roberta_i2b2` (HuggingFace) → pushes NAME and LICENSE recall above 95%
- [ ] Add PDF text extraction (pdfplumber)
- [ ] Add audio transcript support (Whisper → text → pipeline)
- [ ] Redis-backed surrogate cache for cross-session consistency
- [ ] Docker image with models pre-loaded
- [ ] Bulk JSONL processing endpoint

---

## Troubleshooting

| Error | Fix |
|---|---|
| `ModuleNotFoundError: faker` | `pip install faker` |
| `ModuleNotFoundError: fastapi` | `pip install fastapi uvicorn` |
| `ConnectionRefusedError` on test_api.py | Start uvicorn first, wait for `Application startup complete.`, then run the test in a **second terminal** |
| Uvicorn restarts mid-test | WatchFiles detected a file save — wait for `Application startup complete.` before re-running |
| Phone surrogate has extension (`x1234`) | See the fixed `_surrogate_phone` method in `surrogate_generator.py` |


## Contributing
- Contributions are welcome. Feel free to improve detection methods, orbit estimation, visualization, or dashboard UX.

## License
- MIT License
```
Copyright (c) 2026 Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including, without limitation, the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT, OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
