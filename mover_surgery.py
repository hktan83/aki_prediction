import pandas as pd
import yaml

from config import *


def load_surgery_definitions():
    """Load surgical category definitions."""

    with open(YAML_M_SURGERY, "r") as f:
        return yaml.safe_load(f)


def classify_surgical_category(primary_procedure_nm, surgery_defs):
    """Classify a primary procedure into one surgical specialty.

    Trauma is given priority because trauma procedures may also
    contain keywords associated with other surgical categories.
    """

    if pd.isna(primary_procedure_nm):
        return None

    procedure = str(primary_procedure_nm).upper().strip()

    categories = surgery_defs.get("surgical_categories", [])

    ###########################################################################
    # Trauma takes priority
    ###########################################################################

    for category in categories:

        if category.get("name") != "trauma":
            continue

        for keyword in category.get("keywords", []):

            if keyword.upper() in procedure:
                return category.get("full_name")

    ###########################################################################
    # Remaining surgical categories
    ###########################################################################

    for category in categories:

        category_name = category.get("name")

        if category_name in ("trauma", "other"):
            continue

        for keyword in category.get("keywords", []):

            if keyword.upper() in procedure:
                return category.get("full_name")

    ###########################################################################
    # Unmatched procedures
    ###########################################################################

    return "Other / Uncategorized"