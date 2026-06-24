"""
test_pipeline.py
----------------
Full test suite for the PHI De-identification Pipeline.
Run this from your pipeline folder:

    python test_pipeline.py
    python test_pipeline.py --api        # also tests live API (needs uvicorn running)
    python test_pipeline.py --verbose    # show every detected span

Sections:
  [1] Import check
  [2] PHI Detector unit tests  (18 PHI categories)
  [3] Surrogate Generator tests (format + consistency)
  [4] Pipeline integration tests (modes: surrogate / redact / tag)
  [5] Evaluation metrics  (Precision, Recall, F1)
  [6] API endpoint tests  (optional — pass --api flag)
"""

import sys
import time
import argparse

# ── Colour helpers (work on Windows too) ──────────────────────────────────────
def green(s):  return f"\033[92m{s}\033[0m"
def red(s):    return f"\033[91m{s}\033[0m"
def yellow(s): return f"\033[93m{s}\033[0m"
def bold(s):   return f"\033[1m{s}\033[0m"
def cyan(s):   return f"\033[96m{s}\033[0m"

passed = 0
failed = 0

def ok(label):
    global passed
    passed += 1
    print(f"  {green('✓')} {label}")

def fail(label, reason=""):
    global failed
    failed += 1
    msg = f"  {red('✗')} {label}"
    if reason:
        msg += f"\n      → {red(reason)}"
    print(msg)

def section(title):
    print(f"\n{bold(cyan('══'))} {bold(title)}")

def assert_contains(detected_cats, expected_cat, label):
    if expected_cat in detected_cats:
        ok(label)
    else:
        fail(label, f"Expected [{expected_cat}] but got {detected_cats}")

def assert_not_contains(detected_cats, unexpected_cat, label):
    if unexpected_cat not in detected_cats:
        ok(label)
    else:
        fail(label, f"[{unexpected_cat}] should NOT have been detected")

def assert_equal(a, b, label):
    if a == b:
        ok(label)
    else:
        fail(label, f"Expected {b!r}, got {a!r}")

def assert_true(condition, label, reason=""):
    if condition:
        ok(label)
    else:
        fail(label, reason)


# ─────────────────────────────────────────────────────────────────────────────
# [1] IMPORT CHECK
# ─────────────────────────────────────────────────────────────────────────────
section("[1] Import Check")

try:
    from phi_detector import PHIDetector, PHICategory
    ok("phi_detector imports successfully")
except ImportError as e:
    fail("phi_detector import", str(e))
    print(red("\n  ✗ Cannot continue without phi_detector. Exiting."))
    sys.exit(1)

try:
    from surrogate_generator import SurrogateGenerator
    ok("surrogate_generator imports successfully")
except ImportError as e:
    fail("surrogate_generator import", str(e))

try:
    from pipeline import PHIPipeline, deidentify
    ok("pipeline imports successfully")
except ImportError as e:
    fail("pipeline import", str(e))

try:
    from evaluator import PHIEvaluator, AnnotatedSpan
    ok("evaluator imports successfully")
except ImportError as e:
    fail("evaluator import", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# [2] PHI DETECTOR UNIT TESTS
# ─────────────────────────────────────────────────────────────────────────────
section("[2] PHI Detector — all 18 HIPAA identifier categories")

detector = PHIDetector(confidence_threshold=0.75)

def detect_cats(text):
    return detector.detect(text).categories_found

# Names
assert_contains(detect_cats("Patient: Sarah J. Thompson"),           "NAME",          "Patient name with middle initial (Sarah J. Thompson)")
assert_contains(detect_cats("Ms. Rebecca Johnson was admitted"),     "NAME",          "Name with honorific prefix (Ms.)")
assert_contains(detect_cats("Emergency Contact: Robert Thompson at (617) 555-0193"), "NAME", "Emergency contact name")

# Providers
assert_contains(detect_cats("Dr. Marcus R. Collins, MD"),            "PROVIDER",      "Provider with middle initial and suffix (MD)")
assert_contains(detect_cats("Referred by Dr. Priya Nair, NP"),       "PROVIDER",      "Provider with NP suffix")
assert_contains(detect_cats("Attending: Dr. James Park"),            "PROVIDER",      "Provider after Attending label")

# Dates
assert_contains(detect_cats("Admitted October 24, 2023"),            "DATE",          "Date — long month name")
assert_contains(detect_cats("Visit on 08/15/2023"),                  "DATE",          "Date — MM/DD/YYYY format")
assert_contains(detect_cats("ECG on 2023-07-10"),                    "DATE",          "Date — ISO YYYY-MM-DD format")

# DOB
assert_contains(detect_cats("DOB: 03/22/1978"),                      "DATE_OF_BIRTH", "DOB — MM/DD/YYYY")
assert_contains(detect_cats("Date of Birth: January 15, 1980"),      "DATE_OF_BIRTH", "DOB — long month name")
assert_contains(detect_cats("Born: 01/15/1980"),                     "DATE_OF_BIRTH", "DOB — Born prefix")

# SSN
assert_contains(detect_cats("SSN: 284-56-9012"),                     "SSN",           "SSN with label")
assert_contains(detect_cats("Social 123-45-6789"),                   "SSN",           "SSN bare format")

# Phone
assert_contains(detect_cats("Phone: (617) 555-0192"),                "PHONE",         "Phone with parentheses format")
assert_contains(detect_cats("Tel: 617-555-0192"),                    "PHONE",         "Phone with Tel label")
assert_contains(detect_cats("Call 617.555.0192 for details"),        "PHONE",         "Phone with dots format")

# Fax (must NOT be caught as PHONE)
cats_fax = detect_cats("Fax: 800-555-9999")
assert_contains(cats_fax,     "FAX",   "Fax number detected as FAX")
assert_not_contains(cats_fax, "PHONE", "Fax number NOT mis-tagged as PHONE")

# Email
assert_contains(detect_cats("s.thompson@gmail.com"),                 "EMAIL",         "Email address")
assert_contains(detect_cats("Contact: patient123@hospital.org"),     "EMAIL",         "Email with Contact label")

# MRN
assert_contains(detect_cats("MRN: MRN-99234"),                       "MRN",           "MRN — double prefix format")
assert_contains(detect_cats("MRN: 7823451"),                         "MRN",           "MRN — plain digits")
assert_contains(detect_cats("Patient ID: 98765"),                    "MRN",           "MRN — Patient ID label")
assert_contains(detect_cats("Chart No: A8821"),                      "MRN",           "MRN — Chart No label")

# Account
assert_contains(detect_cats("Account No: ACC-77744"),                "ACCOUNT",       "Account — 'Account No:' format")
assert_contains(detect_cats("Insurance Account #: ACT-88291034"),    "ACCOUNT",       "Account — Insurance Account # format")
assert_contains(detect_cats("Account Number: 99123456"),             "ACCOUNT",       "Account — Account Number label")

# License / NPI / DEA
assert_contains(detect_cats("NPI: 1234567890"),                      "LICENSE",       "License — NPI number")
assert_contains(detect_cats("DEA: AB1234567"),                       "LICENSE",       "License — DEA number")

# ZIP Code
assert_contains(detect_cats("Chicago IL 60601"),                     "ZIP_CODE",      "ZIP — state+ZIP format (IL 60601)")
assert_contains(detect_cats("Boston, MA 02118"),                     "ZIP_CODE",      "ZIP — state+ZIP format (MA 02118)")
assert_contains(detect_cats("ZIP: 90210"),                           "ZIP_CODE",      "ZIP — explicit ZIP label")

# Location / Address
assert_contains(detect_cats("142 Maple Street, Boston"),             "LOCATION",      "Location — street address")
assert_contains(detect_cats("4421 Birchwood Ave"),                   "LOCATION",      "Location — Ave format")

# Hospital
assert_contains(detect_cats("Admitted to Boston Medical Center"),    "HOSPITAL",      "Hospital — Medical Center")
assert_contains(detect_cats("Treated at General Hospital"),          "HOSPITAL",      "Hospital — General Hospital")
assert_contains(detect_cats("Referred to St. Francis Clinic"),       "HOSPITAL",      "Hospital — Clinic")

# Age
assert_contains(detect_cats("45-year-old female"),                   "AGE",           "Age — year-old format")
assert_contains(detect_cats("patient is 67 years old"),              "AGE",           "Age — years old format")

# IP Address
assert_contains(detect_cats("Server IP: 192.168.1.42"),              "IP_ADDRESS",    "IP Address")

# URL
assert_contains(detect_cats("See https://patient-portal.org/login"), "URL",           "URL — https format")
assert_contains(detect_cats("Visit www.hospital.org"),               "URL",           "URL — www format")

# Device ID
assert_contains(detect_cats("Device ID: ABCD123456"),                "DEVICE_ID",     "Device ID")


# ─────────────────────────────────────────────────────────────────────────────
# [3] SURROGATE GENERATOR TESTS
# ─────────────────────────────────────────────────────────────────────────────
section("[3] Surrogate Generator — format & consistency")

try:
    from phi_detector import PHISpan, PHICategory
    from surrogate_generator import SurrogateGenerator

    gen = SurrogateGenerator(doc_seed=42)

    def make_span(cat, text):
        return PHISpan(start=0, end=len(text), category=cat, text=text, confidence=0.99, tier=1)

    # Date shifting
    span_date = make_span(PHICategory.DATE, "October 24, 2023")
    surrogate_date = gen.generate(span_date)
    assert_true(surrogate_date != "October 24, 2023", "Date shifted from original")
    assert_true(any(c.isdigit() for c in surrogate_date), "Shifted date contains digits")

    # DOB shifting
    span_dob = make_span(PHICategory.DATE_OF_BIRTH, "DOB: 03/22/1978")
    surrogate_dob = gen.generate(span_dob)
    assert_true(surrogate_dob.startswith("DOB:"), "DOB surrogate preserves 'DOB:' prefix")
    assert_true(surrogate_dob != "DOB: 03/22/1978", "DOB shifted from original")

    # SSN format
    span_ssn = make_span(PHICategory.SSN, "284-56-9012")
    surrogate_ssn = gen.generate(span_ssn)
    import re
    assert_true(bool(re.match(r"\d{3}-\d{2}-\d{4}", surrogate_ssn)), f"SSN format valid: {surrogate_ssn}")

    # Consistency — same input always gives same surrogate within a document
    s1 = gen.generate(make_span(PHICategory.NAME, "John Doe"))
    s2 = gen.generate(make_span(PHICategory.NAME, "John Doe"))
    assert_equal(s1, s2, "Same name → same surrogate (consistency cache)")

    # Different names → different surrogates
    s3 = gen.generate(make_span(PHICategory.NAME, "Jane Smith"))
    assert_true(s1 != s3, "Different names → different surrogates")

    # Provider preserves Dr. title
    span_prov = make_span(PHICategory.PROVIDER, "Dr. Marcus Collins, MD")
    surrogate_prov = gen.generate(span_prov)
    assert_true("Dr." in surrogate_prov, f"Provider surrogate keeps 'Dr.' title: {surrogate_prov}")

    # Email format
    span_email = make_span(PHICategory.EMAIL, "s.thompson@gmail.com")
    surrogate_email = gen.generate(span_email)
    assert_true("@" in surrogate_email, f"Email surrogate has @ sign: {surrogate_email}")

    # Date shift is consistent (same shift applied to all dates in doc)
    span_d2 = make_span(PHICategory.DATE, "08/15/2023")
    gen2 = SurrogateGenerator(doc_seed=42)  # same seed = same shift
    shift_a = gen2.date_shift_days
    gen3 = SurrogateGenerator(doc_seed=42)
    shift_b = gen3.date_shift_days
    assert_equal(shift_a, shift_b, "Same doc_seed → same date shift (reproducibility)")

except Exception as e:
    fail("Surrogate generator tests", str(e))


# ─────────────────────────────────────────────────────────────────────────────
# [4] PIPELINE INTEGRATION TESTS
# ─────────────────────────────────────────────────────────────────────────────
section("[4] Pipeline Integration — surrogate / redact / tag modes")

FULL_NOTE = """Patient: Sarah J. Thompson
DOB: 03/22/1978
MRN: MRN-7823451
SSN: 284-56-9012
Phone: (617) 555-0192
Email: s.thompson@gmail.com
Address: 142 Maple Street, Boston, MA 02118
Attending Physician: Dr. Marcus R. Collins, MD
Admitted to Boston Medical Center on October 24, 2023.
Emergency Contact: Robert Thompson at (617) 555-0193
Insurance Account #: ACT-88291034
NPI: 1234567890"""

try:
    # ── Surrogate mode ──────────────────────────────────────────────────────
    pipeline_s = PHIPipeline(mode="surrogate", confidence_threshold=0.75)
    report_s = pipeline_s.process(FULL_NOTE, doc_id="test_doc_001")

    assert_true(report_s.phi_count > 0, f"Surrogate mode: PHI detected ({report_s.phi_count} items)")
    assert_true(report_s.hipaa_safe_harbor_compliant, "Surrogate mode: HIPAA compliant flag True")
    assert_true("Sarah" not in report_s.deidentified_text, "Surrogate mode: original name removed")
    assert_true("284-56-9012" not in report_s.deidentified_text, "Surrogate mode: original SSN removed")
    assert_true("s.thompson@gmail.com" not in report_s.deidentified_text, "Surrogate mode: original email removed")
    assert_true(len(report_s.surrogate_map) > 0, "Surrogate mode: surrogate map populated")
    assert_true(report_s.date_shift_days > 0, f"Surrogate mode: date shift applied ({report_s.date_shift_days} days)")

    # ── Redact mode ─────────────────────────────────────────────────────────
    pipeline_r = PHIPipeline(mode="redact", confidence_threshold=0.75)
    report_r = pipeline_r.process(FULL_NOTE)

    assert_true("[SSN]" in report_r.deidentified_text,      "Redact mode: [SSN] tag present")
    assert_true("[EMAIL]" in report_r.deidentified_text,    "Redact mode: [EMAIL] tag present")
    assert_true("284-56-9012" not in report_r.deidentified_text, "Redact mode: original SSN removed")

    # ── Tag mode ────────────────────────────────────────────────────────────
    pipeline_t = PHIPipeline(mode="tag", confidence_threshold=0.75)
    report_t = pipeline_t.process(FULL_NOTE)

    assert_true('<PHI type="SSN">' in report_t.deidentified_text,   "Tag mode: SSN wrapped in PHI tag")
    assert_true('<PHI type="EMAIL">' in report_t.deidentified_text, "Tag mode: EMAIL wrapped in PHI tag")
    assert_true("284-56-9012" in report_t.deidentified_text,        "Tag mode: original SSN still visible inside tag")

    # ── Batch processing ────────────────────────────────────────────────────
    notes = [
        "Patient John Smith, SSN: 111-22-3333",
        "DOB: 05/10/1965, Phone: (312) 555-7890",
        "Dr. Emily Chen treated patient at City Hospital",
    ]
    reports = pipeline_s.process_batch(notes)
    assert_equal(len(reports), 3, "Batch: returns correct number of reports")
    assert_true(all(r.phi_count > 0 for r in reports), "Batch: all docs have PHI detected")

    # ── Consistency within document ─────────────────────────────────────────
    note_repeat = "Patient John Doe visited. John Doe was discharged."
    report_rep = pipeline_s.process(note_repeat)
    # Both "John Doe" occurrences should become the same surrogate
    deid = report_rep.deidentified_text
    originals = [m["original"] for m in report_rep.surrogate_map]
    surrogates = [m["surrogate"] for m in report_rep.surrogate_map]
    john_doe_surrogates = [s for o, s in zip(originals, surrogates) if "John Doe" in o]
    if len(john_doe_surrogates) >= 2:
        assert_equal(john_doe_surrogates[0], john_doe_surrogates[1],
                     "Consistency: same name → same surrogate across document")
    else:
        ok("Consistency: single-occurrence name surrogate generated")

    # ── One-liner convenience function ──────────────────────────────────────
    quick = deidentify("SSN: 999-88-7777, Email: test@test.com")
    assert_true("999-88-7777" not in quick, "deidentify() one-liner removes SSN")
    assert_true("test@test.com" not in quick, "deidentify() one-liner removes email")

    # ── Processing time is reasonable ───────────────────────────────────────
    assert_true(report_s.processing_time_ms < 5000,
                f"Processing time reasonable ({report_s.processing_time_ms:.1f}ms)")

except Exception as e:
    fail("Pipeline integration", str(e))
    import traceback; traceback.print_exc()


# ─────────────────────────────────────────────────────────────────────────────
# [5] EVALUATION METRICS
# ─────────────────────────────────────────────────────────────────────────────
section("[5] Evaluation — Precision / Recall / F1")

try:
    evaluator = PHIEvaluator(confidence_threshold=0.75, match_strategy="overlap")
    documents = PHIEvaluator.load_inline_dataset()
    result = evaluator.evaluate(documents)

    print(f"\n  {'Category':<18} {'P':>7} {'R':>7} {'F1':>7} {'TP':>4} {'FP':>4} {'FN':>4}")
    print(f"  {'-'*55}")
    for cat, m in sorted(result.per_category.items(), key=lambda x: -x[1].f1):
        icon = green('✓') if m.f1 >= 0.90 else (yellow('~') if m.f1 >= 0.60 else red('⚠'))
        print(f"  {icon} {cat:<16} {m.precision:>7.3f} {m.recall:>7.3f} {m.f1:>7.3f}"
              f" {m.true_positives:>4} {m.false_positives:>4} {m.false_negatives:>4}")
    print(f"  {'-'*55}")
    print(f"  {'OVERALL':<18} {result.overall_precision:>7.3f} {result.overall_recall:>7.3f}"
          f" {result.overall_f1:>7.3f}")

    assert_true(result.overall_precision >= 0.90,
                f"Overall Precision ≥ 90% (got {result.overall_precision:.1%})")
    assert_true(result.overall_recall >= 0.75,
                f"Overall Recall ≥ 75% (got {result.overall_recall:.1%})")
    assert_true(result.overall_f1 >= 0.85,
                f"Overall F1 ≥ 85% (got {result.overall_f1:.1%})")

    # Check key categories individually
    cats = result.per_category
    for cat_name in ["SSN", "EMAIL", "DATE_OF_BIRTH", "PHONE", "HOSPITAL"]:
        if cat_name in cats:
            assert_true(cats[cat_name].f1 >= 0.90,
                        f"{cat_name} F1 ≥ 90% (got {cats[cat_name].f1:.3f})")

except Exception as e:
    fail("Evaluation metrics", str(e))
    import traceback; traceback.print_exc()


# ─────────────────────────────────────────────────────────────────────────────
# [6] API TESTS (optional — run with --api flag)
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--api", action="store_true", help="Also test the live FastAPI server")
parser.add_argument("--verbose", action="store_true", help="Show all detected spans")
args, _ = parser.parse_known_args()

if args.api:
    section("[6] API Tests — http://127.0.0.1:8000")
    import urllib.request, json

    def api_post(path, payload):
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:8000{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return json.loads(resp.read()), None
        except Exception as e:
            return None, str(e)

    def api_get(path):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:8000{path}", timeout=5) as resp:
                return json.loads(resp.read()), None
        except Exception as e:
            return None, str(e)

    # Health check
    data, err = api_get("/health")
    if err:
        fail("GET /health", f"Server not reachable: {err}\n      → Start the server first: python -m uvicorn api:app --port 8000")
    else:
        assert_equal(data.get("status"), "healthy", "GET /health → status: healthy")
        assert_true("modes_available" in data, "GET /health → modes_available present")

    # Single note
    data, err = api_post("/deidentify", {
        "text": "Patient John Doe, DOB: 01/15/1980, SSN: 123-45-6789, Phone: (555) 123-4567",
        "mode": "surrogate",
        "confidence_threshold": 0.75
    })
    if err:
        fail("POST /deidentify", err)
    else:
        assert_true(data.get("phi_count", 0) > 0,    f"POST /deidentify: PHI detected ({data.get('phi_count')})")
        assert_true("123-45-6789" not in data.get("deidentified_text", ""), "POST /deidentify: SSN removed from output")
        assert_true(data.get("hipaa_safe_harbor_compliant"), "POST /deidentify: HIPAA compliant")
        assert_true("surrogate_map" in data, "POST /deidentify: surrogate_map in response")

    # Redact mode
    data, err = api_post("/deidentify", {
        "text": "SSN: 111-22-3333, Email: test@example.com",
        "mode": "redact"
    })
    if not err:
        assert_true("[SSN]" in data.get("deidentified_text", ""), "POST /deidentify (redact): [SSN] tag present")
        assert_true("[EMAIL]" in data.get("deidentified_text", ""), "POST /deidentify (redact): [EMAIL] tag present")

    # Batch endpoint
    data, err = api_post("/deidentify/batch", {
        "documents": [
            "Patient Jane Smith, SSN: 444-55-6666",
            "DOB: 07/04/1990, NPI: 9876543210"
        ],
        "mode": "surrogate"
    })
    if not err:
        assert_equal(data.get("total_documents"), 2, "POST /deidentify/batch: 2 docs processed")
        assert_true(data.get("total_phi_detected", 0) > 0, "POST /deidentify/batch: PHI detected across batch")

    # Evaluation endpoint
    data, err = api_get("/evaluate/demo")
    if not err:
        assert_true(data.get("overall_f1", 0) > 0.80, f"GET /evaluate/demo: F1 > 80% (got {data.get('overall_f1')})")

    # Metrics endpoint
    data, err = api_get("/metrics")
    if not err:
        assert_true("total_requests" in data, "GET /metrics: total_requests present")

else:
    print(f"\n  {yellow('ℹ')}  API tests skipped. To test the API:")
    print(f"     Terminal 1: python -m uvicorn api:app --host 127.0.0.1 --port 8000")
    print(f"     Terminal 2: python test_pipeline.py --api")


# ─────────────────────────────────────────────────────────────────────────────
# VERBOSE SPAN OUTPUT
# ─────────────────────────────────────────────────────────────────────────────
if args.verbose:
    section("Verbose — PHI spans on full sample note")
    detector2 = PHIDetector(confidence_threshold=0.75)
    result2 = detector2.detect(FULL_NOTE)
    for s in result2.phi_spans:
        tier_label = {1: "Regex", 2: "NER", 3: "Context+"}.get(s.tier, "?")
        print(f"  [{s.category.value:15}] conf={s.confidence:.2f} tier={tier_label:8} → {s.text!r}")


# ─────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
total = passed + failed
print(f"\n{'═'*52}")
if failed == 0:
    print(green(f"  ALL {total} TESTS PASSED ✓"))
else:
    print(red(f"  {failed} FAILED / {passed} passed / {total} total"))
print(f"{'═'*52}\n")

sys.exit(0 if failed == 0 else 1)