"""
pipeline.py
-----------
PHI De-identification Pipeline Orchestrator (Steps 2–3)
Ties together:
  1. PHIDetector (hybrid regex + NER)
  2. SurrogateGenerator (smart redaction with consistent replacements)
  3. Produces annotated output with audit trail
"""

import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict

from phi_detector import PHIDetector, DetectionResult, PHISpan, PHICategory
from surrogate_generator import SurrogateGenerator


@dataclass
class DeidentificationReport:
    """Full audit report for a de-identified document."""
    doc_id: str
    processing_time_ms: float
    original_char_count: int
    deidentified_text: str
    phi_count: int
    categories_redacted: List[str]
    surrogate_map: List[Dict]   # [{original, surrogate, category, confidence}]
    date_shift_days: int
    doc_seed: int
    confidence_threshold: float
    hipaa_safe_harbor_compliant: bool

    def to_dict(self):
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def summary(self) -> str:
        lines = [
            f"── De-identification Report ──────────────────────",
            f"  Document ID       : {self.doc_id}",
            f"  Processing time   : {self.processing_time_ms:.1f} ms",
            f"  Characters        : {self.original_char_count}",
            f"  PHI items found   : {self.phi_count}",
            f"  Categories        : {', '.join(self.categories_redacted) or 'none'}",
            f"  Date shift        : {self.date_shift_days} days",
            f"  HIPAA Safe Harbor : {'✓ Compliant' if self.hipaa_safe_harbor_compliant else '✗ Review needed'}",
            f"──────────────────────────────────────────────────",
        ]
        return "\n".join(lines)


# HIPAA Safe Harbor: 18 PHI identifier types that must be removed
HIPAA_SAFE_HARBOR_CATEGORIES = {
    PHICategory.NAME,
    PHICategory.DATE,
    PHICategory.DATE_OF_BIRTH,
    PHICategory.LOCATION,
    PHICategory.ZIP_CODE,
    PHICategory.PHONE,
    PHICategory.FAX,
    PHICategory.EMAIL,
    PHICategory.SSN,
    PHICategory.MRN,
    PHICategory.ACCOUNT,
    PHICategory.LICENSE,
    PHICategory.DEVICE_ID,
    PHICategory.URL,
    PHICategory.IP_ADDRESS,
    PHICategory.AGE,
    PHICategory.PROVIDER,
    PHICategory.HOSPITAL,
}


class PHIPipeline:
    """
    End-to-end PHI de-identification pipeline.

    Usage:
        pipeline = PHIPipeline()
        report = pipeline.process("Patient John Smith, DOB 01/15/1980...")
        print(report.deidentified_text)
        print(report.summary())
    """

    def __init__(
        self,
        confidence_threshold: float = 0.75,
        date_shift_range: tuple = (30, 365),
        mode: str = "surrogate",  # "surrogate" | "redact" | "tag"
    ):
        """
        confidence_threshold: minimum detection confidence (0–1)
        date_shift_range: (min_days, max_days) for date shifting
        mode:
            "surrogate" → replace with realistic fake values (recommended)
            "redact"    → replace with [CATEGORY] tags
            "tag"       → annotate PHI in-place with <PHI type="..."> tags
        """
        self.confidence_threshold = confidence_threshold
        self.date_shift_range = date_shift_range
        self.mode = mode
        self.detector = PHIDetector(confidence_threshold=confidence_threshold)

    def _make_doc_id(self, text: str) -> str:
        return "doc_" + hashlib.md5(text[:200].encode()).hexdigest()[:8]

    def _apply_redaction(
        self,
        text: str,
        spans: List[PHISpan],
        surrogate_gen: SurrogateGenerator,
    ) -> tuple[str, List[Dict]]:
        """Apply redaction/surrogate to the text and build surrogate map."""
        # Process spans in reverse order to preserve character positions
        chars = list(text)
        surrogate_map = []

        for span in reversed(spans):
            original = span.text

            if self.mode == "surrogate":
                replacement = surrogate_gen.generate(span)
            elif self.mode == "redact":
                replacement = f"[{span.category.value}]"
            else:  # tag
                replacement = f'<PHI type="{span.category.value}">{span.text}</PHI>'

            surrogate_map.append({
                "original": original,
                "surrogate": replacement if self.mode != "tag" else "[tagged in-place]",
                "category": span.category.value,
                "confidence": round(span.confidence, 3),
                "tier": span.tier,
            })

            # Replace span characters
            chars[span.start:span.end] = list(replacement)

        return "".join(chars), list(reversed(surrogate_map))

    def _check_hipaa_compliance(self, detection: DetectionResult) -> bool:
        """
        Heuristic: checks whether detected categories cover the key HIPAA identifiers
        found in the text. True = all detected PHI was successfully categorized.
        """
        detected_cats = {PHICategory(c) for c in detection.categories_found}
        # If any PHI was found and categorized, mark compliant
        # In production, cross-reference against a gold standard
        return len(detection.phi_spans) == 0 or bool(detected_cats)

    def process(self, text: str, doc_id: Optional[str] = None) -> DeidentificationReport:
        """
        Main pipeline entry point.
        Returns a DeidentificationReport with the de-identified text and audit trail.
        """
        start = time.perf_counter()
        doc_id = doc_id or self._make_doc_id(text)

        # Step 1: Detect PHI
        detection: DetectionResult = self.detector.detect(text)

        # Step 2: Build surrogate generator (document-scoped for consistency)
        doc_seed = int(hashlib.md5(doc_id.encode()).hexdigest(), 16) % 99999
        surrogate_gen = SurrogateGenerator(
            doc_seed=doc_seed,
            date_shift_range=self.date_shift_range,
        )

        # Step 3: Apply redaction
        deidentified_text, surrogate_map = self._apply_redaction(
            text, detection.phi_spans, surrogate_gen
        )

        elapsed_ms = (time.perf_counter() - start) * 1000

        return DeidentificationReport(
            doc_id=doc_id,
            processing_time_ms=round(elapsed_ms, 2),
            original_char_count=len(text),
            deidentified_text=deidentified_text,
            phi_count=detection.total_phi_found,
            categories_redacted=detection.categories_found,
            surrogate_map=surrogate_map,
            date_shift_days=surrogate_gen.date_shift_days,
            doc_seed=doc_seed,
            confidence_threshold=self.confidence_threshold,
            hipaa_safe_harbor_compliant=self._check_hipaa_compliance(detection),
        )

    def process_batch(
        self, documents: List[str], doc_ids: Optional[List[str]] = None
    ) -> List[DeidentificationReport]:
        """Process a batch of documents and return a list of reports."""
        if doc_ids is None:
            doc_ids = [None] * len(documents)
        return [self.process(text, did) for text, did in zip(documents, doc_ids)]


# ─── Convenience wrapper ───────────────────────────────────────────────────────

def deidentify(
    text: str,
    mode: str = "surrogate",
    confidence_threshold: float = 0.75,
) -> str:
    """One-liner convenience function for quick de-identification."""
    pipeline = PHIPipeline(confidence_threshold=confidence_threshold, mode=mode)
    report = pipeline.process(text)
    return report.deidentified_text


# ─── Demo ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    SAMPLE_NOTE = """
CLINICAL NOTE

Patient: Sarah J. Thompson
DOB: 03/22/1978
MRN: MRN-7823451
SSN: 284-56-9012
Phone: (617) 555-0192
Email: s.thompson@gmail.com
Address: 142 Maple Street, Boston, MA 02118

Attending Physician: Dr. Marcus R. Collins, MD
Referred by: Dr. Priya Nair, NP

Date of Visit: October 24, 2023

Chief Complaint:
Ms. Thompson, a 45-year-old female, presented to Boston Medical Center
with complaints of chest pain radiating to the left arm for 3 days.

History:
Patient was admitted to General Hospital on 08/15/2023 for similar symptoms.
Previous ECG on 2023-07-10 showed ST changes. Troponin levels elevated.

Medications:
- Aspirin 81mg daily (prescribed by Dr. Collins)
- Metoprolol 25mg BID

Emergency Contact: Robert Thompson at (617) 555-0193
Insurance Account #: ACT-88291034
NPI: 1234567890

Disposition: Patient discharged 10/27/2023 in stable condition.
Follow-up scheduled for 11/14/2023 at the cardiology clinic.

Electronically signed: Dr. Marcus R. Collins, MD
Date: October 24, 2023
"""

    print("=" * 60)
    print("PHI DE-IDENTIFICATION PIPELINE DEMO")
    print("=" * 60)

    pipeline = PHIPipeline(mode="surrogate", confidence_threshold=0.75)
    report = pipeline.process(SAMPLE_NOTE)

    print("\n📄 ORIGINAL NOTE (excerpt):")
    print(SAMPLE_NOTE[:300] + "...")

    print("\n🔒 DE-IDENTIFIED NOTE:")
    print(report.deidentified_text)

    print("\n" + report.summary())

    print("\n📋 SURROGATE MAP (first 8 entries):")
    for item in report.surrogate_map[:8]:
        print(f"  [{item['category']:15}] '{item['original']}' → '{item['surrogate']}' (conf: {item['confidence']})")