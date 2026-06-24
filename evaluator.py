"""
evaluator.py
------------
Gold Standard Evaluation Framework (Step 1)
Measures Precision, Recall, and F1 per PHI category against labeled data.

Compatible with i2b2/n2c2 annotation format and a simple inline format
for testing without the full dataset download.
"""

import json
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Optional
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))
from phi_detector import PHIDetector, PHICategory, PHISpan


@dataclass
class AnnotatedSpan:
    """Ground-truth labeled PHI span."""
    start: int
    end: int
    category: str
    text: str


@dataclass
class CategoryMetrics:
    category: str
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0

    def compute(self):
        """Calculate precision, recall, F1 from TP/FP/FN counts."""
        p_denom = self.true_positives + self.false_positives
        r_denom = self.true_positives + self.false_negatives

        self.precision = self.true_positives / p_denom if p_denom else 0.0
        self.recall = self.true_positives / r_denom if r_denom else 0.0
        f1_denom = self.precision + self.recall
        self.f1 = 2 * self.precision * self.recall / f1_denom if f1_denom else 0.0

    def to_dict(self):
        return asdict(self)


@dataclass
class EvaluationResult:
    total_documents: int = 0
    total_gold_spans: int = 0
    total_predicted_spans: int = 0
    overall_tp: int = 0
    overall_fp: int = 0
    overall_fn: int = 0
    overall_precision: float = 0.0
    overall_recall: float = 0.0
    overall_f1: float = 0.0
    per_category: Dict[str, CategoryMetrics] = field(default_factory=dict)
    errors: List[Dict] = field(default_factory=list)   # FP/FN details

    def compute_overall(self):
        p_denom = self.overall_tp + self.overall_fp
        r_denom = self.overall_tp + self.overall_fn
        self.overall_precision = self.overall_tp / p_denom if p_denom else 0.0
        self.overall_recall = self.overall_tp / r_denom if r_denom else 0.0
        f1_denom = self.overall_precision + self.overall_recall
        self.overall_f1 = (
            2 * self.overall_precision * self.overall_recall / f1_denom
            if f1_denom else 0.0
        )

    def print_report(self):
        print("\n" + "=" * 65)
        print("  PHI DE-IDENTIFICATION EVALUATION REPORT")
        print("=" * 65)
        print(f"  Documents evaluated : {self.total_documents}")
        print(f"  Gold PHI spans      : {self.total_gold_spans}")
        print(f"  Predicted spans     : {self.total_predicted_spans}")
        print()
        print(f"  {'OVERALL':20} P={self.overall_precision:.3f}  R={self.overall_recall:.3f}  F1={self.overall_f1:.3f}")
        print("-" * 65)
        print(f"  {'Category':<20} {'Precision':>9} {'Recall':>8} {'F1':>8} {'TP':>5} {'FP':>5} {'FN':>5}")
        print("-" * 65)

        for cat, m in sorted(self.per_category.items(), key=lambda x: -x[1].f1):
            flag = "⚠" if m.f1 < 0.70 else ("✓" if m.f1 >= 0.90 else "~")
            print(f"  {flag} {cat:<18} {m.precision:>9.3f} {m.recall:>8.3f} {m.f1:>8.3f}"
                  f" {m.true_positives:>5} {m.false_positives:>5} {m.false_negatives:>5}")

        print("=" * 65)

        if self.errors:
            print(f"\n  ERRORS (first 5 of {len(self.errors)}):")
            for e in self.errors[:5]:
                kind = "FP" if e["type"] == "fp" else "FN"
                print(f"    [{kind}] [{e['category']}] '{e['text']}'")
        print()

    def to_dict(self):
        return {
            "total_documents": self.total_documents,
            "total_gold_spans": self.total_gold_spans,
            "total_predicted_spans": self.total_predicted_spans,
            "overall_precision": round(self.overall_precision, 4),
            "overall_recall": round(self.overall_recall, 4),
            "overall_f1": round(self.overall_f1, 4),
            "per_category": {k: v.to_dict() for k, v in self.per_category.items()},
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class PHIEvaluator:
    """
    Evaluates a PHIDetector against labeled gold-standard data.

    Supports two matching strategies:
      - "exact"  : predicted span must exactly match gold span (strict)
      - "overlap": any overlap counts as a match (lenient)
    """

    def __init__(
        self,
        confidence_threshold: float = 0.75,
        match_strategy: str = "overlap",  # "exact" | "overlap"
    ):
        self.detector = PHIDetector(confidence_threshold=confidence_threshold)
        self.match_strategy = match_strategy

    def _spans_match(self, pred: PHISpan, gold: AnnotatedSpan) -> bool:
        if self.match_strategy == "exact":
            return pred.start == gold.start and pred.end == gold.end
        # overlap strategy: any character-level overlap
        return pred.start < gold.end and pred.end > gold.start

    def _match_spans(
        self,
        predicted: List[PHISpan],
        gold: List[AnnotatedSpan],
    ) -> Tuple[List, List, List]:
        """
        Returns: (true_positives, false_positives, false_negatives)
        Each entry is (pred_span, gold_span) for TPs, pred_span for FPs, gold_span for FNs.
        """
        matched_gold = set()
        matched_pred = set()
        tps = []

        for i, pred in enumerate(predicted):
            for j, gold_span in enumerate(gold):
                if j in matched_gold:
                    continue
                # Category must match (normalize)
                pred_cat = pred.category.value.upper()
                gold_cat = gold_span.category.upper()

                # Allow some cross-category flexibility for NAME/PROVIDER
                cat_match = (
                    pred_cat == gold_cat
                    or (pred_cat in ("NAME", "PROVIDER") and gold_cat in ("NAME", "PROVIDER"))
                    or (pred_cat in ("DATE", "DATE_OF_BIRTH") and gold_cat in ("DATE", "DATE_OF_BIRTH"))
                )

                if cat_match and self._spans_match(pred, gold_span):
                    tps.append((pred, gold_span))
                    matched_gold.add(j)
                    matched_pred.add(i)
                    break

        fps = [pred for i, pred in enumerate(predicted) if i not in matched_pred]
        fns = [g for j, g in enumerate(gold) if j not in matched_gold]

        return tps, fps, fns

    def evaluate_document(
        self,
        text: str,
        gold_spans: List[AnnotatedSpan],
        result: EvaluationResult,
    ):
        """Evaluate a single document and accumulate results."""
        detection = self.detector.detect(text)
        predicted = detection.phi_spans

        tps, fps, fns = self._match_spans(predicted, gold_spans)

        # Accumulate overall counts
        result.overall_tp += len(tps)
        result.overall_fp += len(fps)
        result.overall_fn += len(fns)
        result.total_gold_spans += len(gold_spans)
        result.total_predicted_spans += len(predicted)

        # Per-category breakdown
        for pred, gold in tps:
            cat = gold.category.upper()
            if cat not in result.per_category:
                result.per_category[cat] = CategoryMetrics(category=cat)
            result.per_category[cat].true_positives += 1

        for pred in fps:
            cat = pred.category.value.upper()
            if cat not in result.per_category:
                result.per_category[cat] = CategoryMetrics(category=cat)
            result.per_category[cat].false_positives += 1
            result.errors.append({"type": "fp", "category": cat, "text": pred.text})

        for gold in fns:
            cat = gold.category.upper()
            if cat not in result.per_category:
                result.per_category[cat] = CategoryMetrics(category=cat)
            result.per_category[cat].false_negatives += 1
            result.errors.append({"type": "fn", "category": cat, "text": gold.text})

    def evaluate(
        self,
        documents: List[Tuple[str, List[AnnotatedSpan]]],
    ) -> EvaluationResult:
        """
        Evaluate across a list of (text, gold_spans) tuples.
        Returns a complete EvaluationResult.
        """
        result = EvaluationResult(total_documents=len(documents))

        for text, gold_spans in documents:
            self.evaluate_document(text, gold_spans, result)

        result.compute_overall()
        for m in result.per_category.values():
            m.compute()

        return result

    @staticmethod
    def load_inline_dataset() -> List[Tuple[str, List[AnnotatedSpan]]]:
        """
        Built-in labeled test dataset simulating i2b2/n2c2 style annotations.
        Replace with real dataset loading (see load_i2b2_dataset below).
        """
        return [
            (
                "Patient John Smith, DOB: 01/15/1980, SSN: 123-45-6789, "
                "Phone: (555) 123-4567, MRN: MRN-99234, visited Boston Medical Center.",
                [
                    AnnotatedSpan(8, 18, "NAME", "John Smith"),
                    AnnotatedSpan(20, 34, "DATE_OF_BIRTH", "DOB: 01/15/1980"),
                    AnnotatedSpan(36, 50, "SSN", "SSN: 123-45-6789"),
                    AnnotatedSpan(52, 72, "PHONE", "Phone: (555) 123-4567"),
                    AnnotatedSpan(74, 87, "MRN", "MRN: MRN-99234"),
                    AnnotatedSpan(97, 118, "HOSPITAL", "Boston Medical Center"),
                ],
            ),
            (
                "Dr. Emily Chen, MD ordered labs on October 15, 2023 for patient "
                "Robert Johnson (DOB 03/22/1975). Contact: r.johnson@email.com",
                [
                    AnnotatedSpan(0, 15, "PROVIDER", "Dr. Emily Chen"),
                    AnnotatedSpan(34, 50, "DATE", "October 15, 2023"),
                    AnnotatedSpan(64, 78, "NAME", "Robert Johnson"),
                    AnnotatedSpan(80, 95, "DATE_OF_BIRTH", "DOB 03/22/1975"),
                    AnnotatedSpan(107, 127, "EMAIL", "r.johnson@email.com"),
                ],
            ),
            (
                "Admitted to General Hospital at 142 Oak Avenue, Chicago IL 60601. "
                "Patient ID: 98765. IP: 192.168.1.42. Age: 67 years old.",
                [
                    AnnotatedSpan(12, 28, "HOSPITAL", "General Hospital"),
                    AnnotatedSpan(32, 47, "LOCATION", "142 Oak Avenue"),
                    AnnotatedSpan(56, 61, "ZIP_CODE", "60601"),
                    AnnotatedSpan(63, 80, "MRN", "Patient ID: 98765"),
                    AnnotatedSpan(82, 97, "IP_ADDRESS", "IP: 192.168.1.42"),
                    AnnotatedSpan(99, 113, "AGE", "Age: 67 years old"),
                ],
            ),
            (
                "SSN 987-65-4321, Fax: 800-555-9999, NPI: 1234567890, "
                "Account No: ACC-77744, License: DEA-BC123456.",
                [
                    AnnotatedSpan(0, 16, "SSN", "SSN 987-65-4321"),
                    AnnotatedSpan(18, 35, "FAX", "Fax: 800-555-9999"),
                    AnnotatedSpan(37, 52, "LICENSE", "NPI: 1234567890"),
                    AnnotatedSpan(54, 72, "ACCOUNT", "Account No: ACC-77744"),
                    AnnotatedSpan(74, 92, "LICENSE", "License: DEA-BC123456"),
                ],
            ),
        ]

    @staticmethod
    def load_i2b2_dataset(data_dir: str) -> List[Tuple[str, List[AnnotatedSpan]]]:
        """
        Load i2b2/n2c2 de-identification dataset from a local directory.
        Expected structure:
            data_dir/
              *.txt      (clinical notes)
              *.xml      (annotations with <PHI TYPE="..." ...> tags)

        Download from: https://portal.dbmi.hms.harvard.edu/projects/n2c2-nlp/
        (requires DUA registration)
        """
        import glob
        import xml.etree.ElementTree as ET

        documents = []
        txt_files = glob.glob(os.path.join(data_dir, "*.txt"))

        for txt_path in txt_files:
            xml_path = txt_path.replace(".txt", ".xml")
            if not os.path.exists(xml_path):
                continue

            with open(txt_path) as f:
                text = f.read()

            tree = ET.parse(xml_path)
            root = tree.getroot()
            spans = []

            for phi_elem in root.iter("PHI"):
                phi_type = phi_elem.get("TYPE", "UNKNOWN").upper()
                phi_text = phi_elem.get("text", "")
                start_idx = text.find(phi_text)
                if start_idx >= 0:
                    spans.append(AnnotatedSpan(
                        start=start_idx,
                        end=start_idx + len(phi_text),
                        category=phi_type,
                        text=phi_text,
                    ))

            documents.append((text, spans))

        return documents


# ─── CLI runner ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate PHI pipeline against gold standard.")
    parser.add_argument("--data-dir", help="Path to i2b2/n2c2 dataset directory")
    parser.add_argument("--threshold", type=float, default=0.75, help="Confidence threshold")
    parser.add_argument("--strategy", default="overlap", choices=["exact", "overlap"])
    parser.add_argument("--output-json", help="Save results to JSON file")
    args = parser.parse_args()

    evaluator = PHIEvaluator(
        confidence_threshold=args.threshold,
        match_strategy=args.strategy,
    )

    if args.data_dir:
        print(f"Loading i2b2/n2c2 dataset from: {args.data_dir}")
        documents = PHIEvaluator.load_i2b2_dataset(args.data_dir)
        print(f"Loaded {len(documents)} documents.")
    else:
        print("Using built-in inline test dataset...")
        documents = PHIEvaluator.load_inline_dataset()

    result = evaluator.evaluate(documents)
    result.print_report()

    if args.output_json:
        with open(args.output_json, "w") as f:
            f.write(result.to_json())
        print(f"Results saved to {args.output_json}")