"""
surrogate_generator.py
-----------------------
Surrogate Generation Engine (Step 3)
Replaces PHI with realistic, internally-consistent synthetic values:
  - Names  → new consistent fake names (same person = same surrogate)
  - Dates  → shifted by a fixed per-document random offset (±30–365 days)
  - SSN    → valid-format fake SSN
  - Phone  → valid-format fake phone
  - MRN    → synthetic MRN with same length
  - ZIP    → shifted to same general region
  - Addresses → plausible fake address
  - Hospitals → anonymized hospital label
"""

import re
import random
import hashlib
from datetime import datetime, timedelta
from typing import Dict, Optional

from faker import Faker

from phi_detector import PHICategory, PHISpan

fake = Faker()
Faker.seed(0)  # reproducible within a session


class SurrogateGenerator:
    """
    Generates semantically consistent surrogate values for each PHI span.
    Consistency guarantee: the same PHI text → the same surrogate within a document.
    """

    def __init__(self, doc_seed: Optional[int] = None, date_shift_range: tuple = (30, 365)):
        """
        doc_seed: deterministic seed per document (use hash of doc ID for reproducibility)
        date_shift_range: range of days to shift dates by (min, max)
        """
        self.doc_seed = doc_seed or random.randint(1, 99999)
        # Use a seeded RNG so same doc_seed always produces same date shift
        _seed_rng = random.Random(self.doc_seed)
        self.date_shift_days = _seed_rng.randint(*date_shift_range)
        self._cache: Dict[str, str] = {}  # original_text → surrogate

        # Seed faker with doc seed for document-level consistency
        self._rng = random.Random(self.doc_seed)
        self._local_fake = Faker()
        self._local_fake.seed_instance(self.doc_seed)

    def _stable_hash(self, text: str) -> int:
        """Produce a stable integer hash for a text string."""
        return int(hashlib.md5(text.lower().encode()).hexdigest(), 16) % 100000

    # ─── Per-category surrogate generators ────────────────────────────────────

    def _surrogate_name(self, text: str) -> str:
        seed = self._stable_hash(text)
        f = Faker()
        f.seed_instance(seed)
        return f.name()

    def _surrogate_provider(self, text: str) -> str:
        # Preserve the title (Dr., MD, etc.)
        title_match = re.match(
            r"^(Dr\.?|Doctor|Prof\.?|MD|DO|NP|PA|RN|CRNA|PharmD)\s+", text, re.IGNORECASE
        )
        seed = self._stable_hash(text)
        f = Faker()
        f.seed_instance(seed)
        full_name = f"Dr. {f.last_name()}"
        if title_match:
            title = title_match.group(1)
            suffix_match = re.search(r"\b(MD|DO|NP|PA|RN|CRNA|PharmD)\b", text, re.IGNORECASE)
            suffix = f", {suffix_match.group(1)}" if suffix_match else ""
            full_name = f"{title} {f.last_name()}{suffix}"
        return full_name

    def _surrogate_date(self, text: str) -> str:
        """Shift date by the document-level consistent offset."""
        formats = [
            "%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d",
            "%B %d, %Y", "%b %d, %Y", "%d %B %Y",
        ]
        for fmt in formats:
            try:
                dt = datetime.strptime(text.strip(), fmt)
                shifted = dt + timedelta(days=self.date_shift_days)
                return shifted.strftime(fmt)
            except ValueError:
                continue

        # Fallback: replace 4-digit year
        return re.sub(r"\b(19|20)\d{2}\b", lambda m: str(int(m.group()) + (self.date_shift_days // 365 or 1)), text)

    def _surrogate_dob(self, text: str) -> str:
        """Shift DOB while preserving label prefix."""
        prefix_match = re.match(r"(DOB|D\.O\.B\.|Date of Birth|Born)[:\s]*", text, re.IGNORECASE)
        if prefix_match:
            prefix = prefix_match.group()
            date_part = text[prefix_match.end():]
            return prefix + self._surrogate_date(date_part)
        return self._surrogate_date(text)

    def _surrogate_ssn(self, text: str) -> str:
        seed = self._stable_hash(text)
        f = Faker()
        f.seed_instance(seed)
        return f.ssn()

    def _surrogate_phone(self, text: str) -> str:
        seed = self._stable_hash(text)
        f = Faker()
        f.seed_instance(seed)
        ph = f.phone_number()
        # Match format of original
        if re.match(r"\(\d{3}\)", text):
            digits = re.sub(r"\D", "", ph)
            return f"({digits[:3]}) {digits[3:6]}-{digits[6:10]}"
        return ph

    def _surrogate_email(self, text: str) -> str:
        seed = self._stable_hash(text)
        f = Faker()
        f.seed_instance(seed)
        return f.email()

    def _surrogate_mrn(self, text: str) -> str:
        seed = self._stable_hash(text)
        rng = random.Random(seed)
        # Preserve prefix label if present
        prefix_match = re.match(r"(MRN|MR#|Chart\s*(?:No|#|Number)|Medical Record(?:\s*Number)?)[:\s#]*", text, re.IGNORECASE)
        if prefix_match:
            prefix = prefix_match.group()
            original_id = text[prefix_match.end():]
            new_id = "".join([str(rng.randint(0, 9)) for _ in original_id if original_id.isdigit()]
                             or [str(rng.randint(0, 9)) for _ in range(len(original_id))])
            return prefix + new_id
        return "".join([str(rng.randint(0, 9)) for _ in text])

    def _surrogate_account(self, text: str) -> str:
        return self._surrogate_mrn(text)  # same logic

    def _surrogate_zip(self, text: str) -> str:
        seed = self._stable_hash(text)
        rng = random.Random(seed)
        # Keep first 3 digits (broad region), randomize last 2
        digits = re.sub(r"\D", "", text)
        if len(digits) >= 5:
            return digits[:3] + str(rng.randint(0, 9)) + str(rng.randint(1, 9))
        return text

    def _surrogate_location(self, text: str) -> str:
        seed = self._stable_hash(text)
        f = Faker()
        f.seed_instance(seed)
        # Preserve street address format if present
        if re.match(r"\d+\s+", text):
            return f.street_address()
        return f.city()

    def _surrogate_hospital(self, text: str) -> str:
        seed = self._stable_hash(text)
        rng = random.Random(seed)
        options = [
            "Regional Medical Center", "University Hospital",
            "General Hospital", "Memorial Medical Center",
            "Community Health Center", "St. Francis Medical Center",
        ]
        return options[rng.randint(0, len(options) - 1)]

    def _surrogate_age(self, text: str) -> str:
        seed = self._stable_hash(text)
        rng = random.Random(seed)
        age_match = re.search(r"\b(\d{1,3})\b", text)
        if age_match:
            original_age = int(age_match.group(1))
            # Shift age by ±2 years
            new_age = original_age + rng.randint(-2, 2)
            new_age = max(0, min(120, new_age))
            return text.replace(age_match.group(1), str(new_age))
        return text

    def _surrogate_ip(self, text: str) -> str:
        seed = self._stable_hash(text)
        f = Faker()
        f.seed_instance(seed)
        return f.ipv4_private()

    def _surrogate_url(self, text: str) -> str:
        seed = self._stable_hash(text)
        f = Faker()
        f.seed_instance(seed)
        return f.url()

    def _surrogate_license(self, text: str) -> str:
        seed = self._stable_hash(text)
        rng = random.Random(seed)
        prefix_match = re.match(r"(License|NPI|DEA)[:\s#]*", text, re.IGNORECASE)
        if prefix_match:
            prefix = prefix_match.group()
            original_val = text[prefix_match.end():]
            new_val = "".join([str(rng.randint(0, 9)) for _ in re.sub(r"[^0-9]", "", original_val)])
            letter_match = re.match(r"([A-Z]{1,2})", original_val)
            if letter_match:
                new_val = letter_match.group() + new_val
            return prefix + new_val
        return text

    # ─── Dispatch ─────────────────────────────────────────────────────────────

    def generate(self, span: PHISpan) -> str:
        """Generate or retrieve cached surrogate for a PHI span."""
        cache_key = f"{span.category.value}:{span.text.lower()}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        dispatch = {
            PHICategory.NAME: self._surrogate_name,
            PHICategory.PROVIDER: self._surrogate_provider,
            PHICategory.DATE: self._surrogate_date,
            PHICategory.DATE_OF_BIRTH: self._surrogate_dob,
            PHICategory.SSN: self._surrogate_ssn,
            PHICategory.PHONE: self._surrogate_phone,
            PHICategory.FAX: self._surrogate_phone,
            PHICategory.EMAIL: self._surrogate_email,
            PHICategory.MRN: self._surrogate_mrn,
            PHICategory.ACCOUNT: self._surrogate_account,
            PHICategory.ZIP_CODE: self._surrogate_zip,
            PHICategory.LOCATION: self._surrogate_location,
            PHICategory.HOSPITAL: self._surrogate_hospital,
            PHICategory.AGE: self._surrogate_age,
            PHICategory.IP_ADDRESS: self._surrogate_ip,
            PHICategory.URL: self._surrogate_url,
            PHICategory.LICENSE: self._surrogate_license,
            PHICategory.DEVICE_ID: self._surrogate_mrn,  # same pattern
        }

        generator_fn = dispatch.get(span.category, lambda t: "[REDACTED]")
        surrogate = generator_fn(span.text)
        self._cache[cache_key] = surrogate
        return surrogate

    @property
    def date_shift_info(self) -> dict:
        return {
            "doc_seed": self.doc_seed,
            "date_shift_days": self.date_shift_days,
            "note": "All dates in this document were shifted by this many days to preserve temporal relationships.",
        }