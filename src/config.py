from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    ROOT: Path = Path(__file__).resolve().parents[1]
    DATA_RAW: Path = ROOT / "data" / "raw"
    DATA_PROCESSED: Path = ROOT / "data" / "processed"
    VECTOR_STORE: Path = ROOT / "vector_store"


PATHS = Paths()

# Products required by the challenge (adjust names if your raw dataset uses slightly different labels)
TARGET_PRODUCTS = {
    "Credit card",
    "Personal loan",
    "Savings account",
    "Money transfer",
    "Money transfers",  # some versions use plural
}

# Column name candidates (CFPB datasets vary)
NARRATIVE_COL_CANDIDATES = [
    "Consumer complaint narrative",
    "consumer_complaint_narrative",
    "complaint_what_happened",
    "narrative",
]

PRODUCT_COL_CANDIDATES = ["Product", "product"]
COMPLAINT_ID_CANDIDATES = ["Complaint ID", "complaint_id", "complaintId", "id"]
ISSUE_CANDIDATES = ["Issue", "issue"]
SUBISSUE_CANDIDATES = ["Sub-issue", "sub_issue", "Sub issue"]
COMPANY_CANDIDATES = ["Company", "company"]
STATE_CANDIDATES = ["State", "state"]
DATE_CANDIDATES = ["Date received", "date_received"]

