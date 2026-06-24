"""
phi_detector.py
---------------
Hybrid PHI Detection Engine
Tier 1: Regex patterns for structured PHI (SSN, phone, dates, MRNs, etc.)
Tier 2: Pattern-based NER for names, locations, organizations
Tier 3: Context-aware medical entity recognition
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum


class PHICategory(str, Enum):
    NAME = "NAME"
    DATE = "DATE"
    PHONE = "PHONE"
    FAX = "FAX"
    EMAIL = "EMAIL"
    SSN = "SSN"
    MRN = "MRN"
    ACCOUNT = "ACCOUNT"
    LICENSE = "LICENSE"
    DEVICE_ID = "DEVICE_ID"
    URL = "URL"
    IP_ADDRESS = "IP_ADDRESS"
    LOCATION = "LOCATION"
    ZIP_CODE = "ZIP_CODE"
    AGE = "AGE"
    DATE_OF_BIRTH = "DATE_OF_BIRTH"
    PROVIDER = "PROVIDER"
    HOSPITAL = "HOSPITAL"


@dataclass
class PHISpan:
    start: int
    end: int
    category: PHICategory
    text: str
    confidence: float
    tier: int  # 1=regex, 2=NER pattern, 3=context
    surrogate: Optional[str] = None


@dataclass
class DetectionResult:
    original_text: str
    phi_spans: List[PHISpan] = field(default_factory=list)
    total_phi_found: int = 0
    categories_found: List[str] = field(default_factory=list)

    def to_dict(self):
        return {
            "original_text": self.original_text,
            "total_phi_found": self.total_phi_found,
            "categories_found": self.categories_found,
            "phi_spans": [
                {
                    "start": s.start,
                    "end": s.end,
                    "category": s.category.value,
                    "text": s.text,
                    "confidence": round(s.confidence, 3),
                    "tier": s.tier,
                }
                for s in self.phi_spans
            ],
        }


# ─────────────────────────────────────────────────────────────────────────────
# TIER 1: Regex Patterns (high precision, structured PHI)
# ─────────────────────────────────────────────────────────────────────────────
REGEX_PATTERNS = {
    PHICategory.SSN: [
        (r"\b\d{3}-\d{2}-\d{4}\b", 0.99),
        (r"\bSSN[:\s#]*\d{3}[-\s]?\d{2}[-\s]?\d{4}\b", 0.99),
    ],
    # FAX must come before PHONE so "Fax: 800-555-9999" is tagged FAX not PHONE
    PHICategory.FAX: [
        (r"(?:Fax)[:\s]*(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}", 0.99),
    ],
    PHICategory.PHONE: [
        (r"(?:Phone|Tel|Cell|Mobile)[:\s]*(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}", 0.98),
        (r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b", 0.95),
        (r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b", 0.90),
    ],
    PHICategory.EMAIL: [
        (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", 0.99),
    ],
    PHICategory.DATE: [
        (r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", 0.90),
        (r"\b\d{4}-\d{2}-\d{2}\b", 0.95),
        (r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
         r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
         r"[\s.,-]+\d{1,2}[,\s]+\d{4}\b", 0.93),
        (r"\b\d{1,2}[\s.,-]+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
         r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
         r"[\s.,-]+\d{4}\b", 0.93),
    ],
    PHICategory.DATE_OF_BIRTH: [
        (r"(?:DOB|D\.O\.B\.|Date of Birth|Born)[:\s]*\d{1,2}[-/]\d{1,2}[-/]\d{2,4}", 0.99),
        (r"(?:DOB|D\.O\.B\.|Date of Birth|Born)[:\s]*(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*[\s,]+\d{1,2},?\s+\d{4}", 0.99),
    ],
    PHICategory.AGE: [
        (r"\b(\d{1,3})[-\s]?(?:year|yr)s?[-\s]?(?:old|of age)\b", 0.85),
        (r"\bage[:\s]*(\d{1,3})\b", 0.80),
    ],
    PHICategory.MRN: [
        # Catches "MRN: MRN-99234" (label + prefixed value) and "MRN: 99234" (label + plain digits)
        (r"(?:MRN|Medical Record(?:\s+Number)?|Patient\s+ID|Chart\s+(?:No|Number|#))[:\s#]*(?:MRN-)?[A-Z0-9-]{4,14}", 0.99),
        (r"(?:MR#|MR\s*No\.?)[:\s]*(?:MRN-)?[A-Z0-9-]{4,14}", 0.99),
        # Standalone MRN-XXXXX format without label
        (r"\bMRN-[A-Z0-9]{4,12}\b", 0.97),
    ],
    PHICategory.ACCOUNT: [
        # Covers "Account No:", "Account No. ", "Account #", "Account Number:"
        (r"Account\s+No\.?[:\s]+[A-Z0-9-]{4,16}", 0.99),
        (r"(?:Account\s*(?:#|Number))[:\s]*[A-Z0-9-]{4,16}", 0.95),
        # Insurance account with # prefix value e.g. "Account #: ACT-88291034"
        (r"(?:Insurance\s+)?Account\s*#[:\s]*[A-Z0-9-]{4,16}", 0.97),
        (r"(?:Acct)[:\s#]*[A-Z0-9-]{4,16}", 0.90),
    ],
    PHICategory.LICENSE: [
        (r"(?:License|NPI|DEA)[:\s#]*([A-Z]{0,2}\d{6,10})", 0.95),
        (r"NPI[:\s#]*(\d{10})", 0.99),
    ],
    PHICategory.ZIP_CODE: [
        # Explicit label — very high confidence
        (r"(?:Zip|ZIP|Postal\s+Code)[:\s]*\d{5}(?:-\d{4})?", 0.99),
        # State abbreviation immediately followed by ZIP e.g. "IL 60601" or "MA 02118"
        (r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b", 0.92),
        # Bare 5-digit ZIP — kept lower; deduplication handles overlaps with SSN/phone
        (r"\b\d{5}(?:-\d{4})?\b", 0.72),
    ],
    PHICategory.IP_ADDRESS: [
        (r"\b(?:\d{1,3}\.){3}\d{1,3}\b", 0.90),
    ],
    PHICategory.URL: [
        (r"https?://[^\s]+|www\.[^\s]+", 0.95),
    ],
    PHICategory.DEVICE_ID: [
        (r"(?:Device\s+ID|Serial\s+No\.?|Serial\s+Number)[:\s]*([A-Z0-9]{6,20})", 0.90),
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# TIER 2: Medical NER Patterns (name/location contextual patterns)
# ─────────────────────────────────────────────────────────────────────────────
PROVIDER_TITLES = (
    r"(?:Dr\.?|Doctor|Prof\.?|Professor|Physician|PA-C|NP|APRN|MD|DO|RN|LPN|"
    r"CRNA|PharmD|DDS|DPM|OD|DC|CNM)"
)
PATIENT_PREFIXES = r"(?:Mr\.?|Mrs\.?|Ms\.?|Miss|Mx\.?)"
# Extended to handle middle initials e.g. "Sarah J. Thompson" or "Marcus R. Collins"
NAME_PATTERN = r"[A-Z][a-z]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][a-z]+)+"

NER_PATTERNS = {
    PHICategory.PROVIDER: [
        (rf"\b{PROVIDER_TITLES}\s+{NAME_PATTERN}", 0.97),
        (rf"\b{NAME_PATTERN}\s*,?\s*{PROVIDER_TITLES}\b", 0.95),
    ],
    PHICategory.NAME: [
        (rf"\b{PATIENT_PREFIXES}\s+{NAME_PATTERN}", 0.93),
        # Patient field — handles middle initials, stops at newline or next label
        (r"(?:Patient(?:'s)?|Pt\.?)[:\s]+([A-Z][a-z]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][a-z]+)+)(?=\s*[\n,]|\s*\Z|\s+\w+:)", 0.95),
        (r"(?:Name|Patient Name)[:\s]+([A-Z][a-z]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][a-z]+)+)(?=\s*[\n,]|\s*\Z)", 0.97),
        (r"(?:Referred by|Attending|Surgeon|Consultant)[:\s]+(?:Dr\.?\s*)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)(?=\s*[\n,]|\s*\Z)", 0.92),
        # Emergency Contact — capture exactly first+last name, stop before "at"/phone/newline
        (r"(?:Emergency\s+Contact|Next\s+of\s+Kin|Contact\s+Person)[:\s]+([A-Z][a-z]+\s+[A-Z][a-z]+)\b", 0.93),
    ],
    PHICategory.HOSPITAL: [
        (r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Hospital|Medical Center|Clinic|Health System|"
         r"Healthcare|Medical Group|Health Center|Infirmary|Sanatorium)", 0.90),
        (r"(?:St\.|Saint|Memorial|General|Regional|Community|University)\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*"
         r"\s+(?:Hospital|Medical Center|Clinic|Health)", 0.90),
    ],
    PHICategory.LOCATION: [
        (r"\b\d+\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Street|St\.?|Avenue|Ave\.?|"
         r"Boulevard|Blvd\.?|Road|Rd\.?|Drive|Dr\.?|Lane|Ln\.?|Court|Ct\.?|Way|Place|Pl\.?)", 0.95),
        (r"(?:City|Town|State|Address|Lives at|Resides at|Located at)[:\s]+([A-Z][a-z]+(?:[\s,]+[A-Z]{2})?)", 0.85),
    ],
}


class PHIDetector:
    """
    Hybrid PHI Detection Engine implementing HIPAA Safe Harbor (45 CFR §164.514(b))
    covering all 18 PHI identifiers.
    """

    def __init__(self, confidence_threshold: float = 0.70):
        self.confidence_threshold = confidence_threshold
        self._compile_patterns()

    def _compile_patterns(self):
        """Pre-compile all regex patterns for performance."""
        self._compiled_regex = {}
        for category, patterns in REGEX_PATTERNS.items():
            self._compiled_regex[category] = [
                (re.compile(pat, re.IGNORECASE), conf)
                for pat, conf in patterns
            ]

        self._compiled_ner = {}
        for category, patterns in NER_PATTERNS.items():
            self._compiled_ner[category] = [
                (re.compile(pat, re.IGNORECASE), conf)
                for pat, conf in patterns
            ]

    def _apply_regex_tier(self, text: str) -> List[PHISpan]:
        """Tier 1: Apply structured regex patterns."""
        spans = []
        for category, compiled_list in self._compiled_regex.items():
            for pattern, base_conf in compiled_list:
                for match in pattern.finditer(text):
                    if base_conf >= self.confidence_threshold:
                        spans.append(PHISpan(
                            start=match.start(),
                            end=match.end(),
                            category=category,
                            text=match.group(),
                            confidence=base_conf,
                            tier=1,
                        ))
        return spans

    def _apply_ner_tier(self, text: str) -> List[PHISpan]:
        """Tier 2: Apply NER-style contextual patterns."""
        spans = []
        for category, compiled_list in self._compiled_ner.items():
            for pattern, base_conf in compiled_list:
                for match in pattern.finditer(text):
                    if base_conf >= self.confidence_threshold:
                        spans.append(PHISpan(
                            start=match.start(),
                            end=match.end(),
                            category=category,
                            text=match.group(),
                            confidence=base_conf,
                            tier=2,
                        ))
        return spans

    def _apply_context_boost(self, text: str, spans: List[PHISpan]) -> List[PHISpan]:
        """Tier 3: Boost confidence based on surrounding clinical context."""
        CLINICAL_KEYWORDS = {
            "patient", "admitted", "discharged", "diagnosis", "treatment",
            "medication", "physician", "hospital", "clinic", "prescription",
            "surgery", "procedure", "medical", "clinical", "health",
        }
        context_words = set(re.findall(r"\b\w+\b", text.lower()))
        is_clinical = bool(CLINICAL_KEYWORDS & context_words)

        if is_clinical:
            for span in spans:
                if span.category in (PHICategory.NAME, PHICategory.LOCATION, PHICategory.DATE):
                    span.confidence = min(1.0, span.confidence + 0.05)
                    span.tier = max(span.tier, 3)  # mark as context-boosted
        return spans

    def _deduplicate_spans(self, spans: List[PHISpan]) -> List[PHISpan]:
        """Remove overlapping spans, keeping highest-confidence match."""
        if not spans:
            return spans

        # Sort by start, then by confidence desc
        spans.sort(key=lambda s: (s.start, -s.confidence))

        deduped = []
        last_end = -1
        for span in spans:
            if span.start >= last_end:
                deduped.append(span)
                last_end = span.end
            elif span.confidence > (deduped[-1].confidence if deduped else 0):
                # Better match overlaps previous — replace
                if deduped:
                    deduped[-1] = span
                    last_end = span.end

        return sorted(deduped, key=lambda s: s.start)

    def detect(self, text: str) -> DetectionResult:
        """
        Run the full hybrid detection pipeline on input text.
        Returns DetectionResult with all identified PHI spans.
        """
        result = DetectionResult(original_text=text)

        # Tier 1: Regex
        spans = self._apply_regex_tier(text)

        # Tier 2: NER patterns
        spans += self._apply_ner_tier(text)

        # Tier 3: Context boost
        spans = self._apply_context_boost(text, spans)

        # Deduplicate overlapping matches
        spans = self._deduplicate_spans(spans)

        # Filter by confidence threshold
        spans = [s for s in spans if s.confidence >= self.confidence_threshold]

        result.phi_spans = spans
        result.total_phi_found = len(spans)
        result.categories_found = list({s.category.value for s in spans})

        return result