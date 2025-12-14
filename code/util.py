import os
import re
from mainstructure import DATA_DIR

def slugify(s: str) -> str:
    return re.sub(r"\\W+", "_", s).strip("_").lower()


def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)
