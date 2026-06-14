from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
SQL_DIR = PROJECT_ROOT / "sql"
REPORTS_DIR = PROJECT_ROOT / "reports"

RAW_ZIP_FILENAME = "hospital_readmission.zip"
RAW_CSV_FILENAME = "diabetic_data.csv"
PROCESSED_FILENAME = "hospital_admissions.csv"

UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
TOP_SPECIALTY_COUNT = 15

ID_COLUMNS = ["encounter_id", "patient_nbr"]
DROP_COLUMNS = ["weight", "readmitted"]

NUMERIC_FEATURES = [
    "age_mid",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]

CATEGORICAL_FEATURES = [
    "race",
    "gender",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "payer_code",
    "medical_specialty",
    "diag_1_group",
    "diag_2_group",
    "diag_3_group",
    "max_glu_serum",
    "A1Cresult",
    "change",
    "diabetesMed",
    "metformin",
    "insulin",
    "glipizide",
    "glyburide",
    "pioglitazone",
    "rosiglitazone",
]

TARGET = "readmit_30d"

FEATURE_LABELS = {
    "age_mid": "Age (midpoint of bracket, years)",
    "time_in_hospital": "Length of stay (days)",
    "num_lab_procedures": "Lab procedures during encounter",
    "num_procedures": "Non-lab procedures during encounter",
    "num_medications": "Distinct medications during encounter",
    "number_outpatient": "Outpatient visits (prior year)",
    "number_emergency": "Emergency visits (prior year)",
    "number_inpatient": "Inpatient visits (prior year)",
    "number_diagnoses": "Diagnoses documented",
    "race": "Race",
    "gender": "Gender",
    "admission_type_id": "Admission type",
    "discharge_disposition_id": "Discharge disposition",
    "admission_source_id": "Admission source",
    "payer_code": "Primary payer",
    "medical_specialty": "Attending specialty",
    "diag_1_group": "Primary diagnosis (ICD group)",
    "diag_2_group": "Secondary diagnosis (ICD group)",
    "diag_3_group": "Tertiary diagnosis (ICD group)",
    "max_glu_serum": "Max glucose serum test",
    "A1Cresult": "A1C test result",
    "change": "Change in diabetic medications",
    "diabetesMed": "Any diabetes medication",
    "metformin": "Metformin",
    "insulin": "Insulin",
    "glipizide": "Glipizide",
    "glyburide": "Glyburide",
    "pioglitazone": "Pioglitazone",
    "rosiglitazone": "Rosiglitazone",
}


def rel_path(path: Path) -> str:
    """Return a repo-relative path string for reports and metadata."""
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)
