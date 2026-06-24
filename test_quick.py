from pipeline import PHIPipeline

pipeline = PHIPipeline(mode="surrogate", confidence_threshold=0.75)

report = pipeline.process("""
Patient: Sarah J. Thompson
DOB: 03/22/1978
SSN: 284-56-9012
Phone: (617) 555-0192
Email: s.thompson@gmail.com
MRN: MRN-7823451
Attending: Dr. Marcus Collins, MD
Admitted to Boston Medical Center on October 24, 2023.
""")

print("✅ PHI detected:", report.phi_count)
print("📋 Categories:", report.categories_redacted)
print("📅 Date shift:", report.date_shift_days, "days")
print()
print("🔒 DE-IDENTIFIED OUTPUT:")
print(report.deidentified_text)
print()
print("🗺  SURROGATE MAP:")
for item in report.surrogate_map:
    print(f"  [{item['category']:15}] {item['original']!r:35} → {item['surrogate']!r}")