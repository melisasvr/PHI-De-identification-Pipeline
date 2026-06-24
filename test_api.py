import urllib.request
import json

payload = json.dumps({
    "text": "Patient John Doe, DOB: 01/15/1980, SSN: 123-45-6789, Phone: (555) 123-4567",
    "mode": "surrogate",
    "confidence_threshold": 0.75
}).encode("utf-8")

req = urllib.request.Request(
    "http://127.0.0.1:8000/deidentify",
    data=payload,
    headers={"Content-Type": "application/json"},
    method="POST"
)

with urllib.request.urlopen(req) as resp:
    result = json.loads(resp.read())

print("PHI found:", result["phi_count"])
print("Safe text:", result["deidentified_text"])
print("HIPAA compliant:", result["hipaa_safe_harbor_compliant"])