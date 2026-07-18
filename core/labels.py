"""AF-vs-SR label derivation from each dataset's RAW metadata (no pre-derived cohorts reused).

Label convention: 1 = atrial fibrillation, 0 = sinus rhythm (control), None = drop (ambiguous).
Atrial flutter is excluded from BOTH classes so the AF-vs-SR contrast stays clean.
"""
from __future__ import annotations
import ast

# -- PTB-XL: SCP-ECG statement codes in ptbxl_database.csv `scp_codes` --------
def ptbxl_label(scp_codes_field: str):
    """scp_codes is a stringified dict like "{'AFIB': 100.0, 'SR': 0.0}". Return 1 / 0 / None."""
    try:
        codes = ast.literal_eval(scp_codes_field) if isinstance(scp_codes_field, str) else dict(scp_codes_field)
    except (ValueError, SyntaxError):
        return None
    keys = set(codes)
    has_af = "AFIB" in keys
    has_flutter = "AFLT" in keys
    has_sr = "SR" in keys                      # SR = sinus rhythm scp code
    if has_af and not has_flutter:
        return 1
    if has_sr and not has_af and not has_flutter:
        return 0
    return None


# -- MIMIC-IV-ECG: free-text machine reads report_0..report_17 ----------------
_NEG = ("no ", "without ", "not ", "rule out ", "r/o ", "cannot ", "unlikely ")

def _mentions(text: str, term: str) -> bool:
    """True if `term` appears un-negated (light guard: no negation cue in the ~18 chars before it)."""
    i = text.find(term)
    while i != -1:
        pre = text[max(0, i - 18):i]
        if not any(neg in pre for neg in _NEG):
            return True
        i = text.find(term, i + 1)
    return False

def mimic_label(reports) -> "int | None":
    """`reports` = iterable of the report_* strings for one study. Return 1 / 0 / None."""
    text = " ".join(str(r) for r in reports if r and str(r) != "nan").lower()
    if not text:
        return None
    has_af = _mentions(text, "atrial fibrillation")
    has_flutter = _mentions(text, "atrial flutter")
    has_sr = _mentions(text, "sinus rhythm")
    if has_af and not has_flutter:
        return 1
    if has_sr and not has_af and not has_flutter:
        return 0
    return None
