# Data Dictionary — Hospital Readmissions (UCI)

Source: [UCI Diabetes 130-US Hospitals (1999–2008)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)

## Target

| Variable | Definition |
|----------|------------|
| `readmit_30d` | 1 if readmitted within 30 days of discharge; 0 otherwise |
| `readmit_30d_label` | Human-readable outcome label |

Original `readmitted` values: `NO`, `<30`, `>30`.

## Engineered numeric features

| Variable | Description |
|----------|-------------|
| `age_mid` | Midpoint of age bracket (years) |
| `time_in_hospital` | Length of stay (days) |
| `num_lab_procedures` | Number of lab tests during encounter |
| `num_procedures` | Number of non-lab procedures |
| `num_medications` | Distinct medications during encounter |
| `number_outpatient` | Outpatient visits in prior year |
| `number_emergency` | Emergency visits in prior year |
| `number_inpatient` | Inpatient visits in prior year |
| `number_diagnoses` | Number of diagnoses coded |

## Categorical / grouped features

| Variable | Description |
|----------|-------------|
| `race`, `gender` | Demographics |
| `admission_type_id` | Emergency, urgent, elective, etc. |
| `discharge_disposition_id` | Discharge destination |
| `admission_source_id` | Referral source |
| `payer_code` | Primary payer |
| `medical_specialty` | Attending specialty (top 15 + Other) |
| `diag_1_group`, `diag_2_group`, `diag_3_group` | ICD diagnosis chapter (first character) |
| `max_glu_serum`, `A1Cresult` | Glucose lab results |
| `change`, `diabetesMed` | Medication change indicators |
| `metformin`, `insulin`, ... | Individual diabetes drug flags |

## Dropped from modeling

| Variable | Reason |
|----------|--------|
| `encounter_id`, `patient_nbr` | Identifiers |
| `weight` | >95% missing in source data |
| `readmitted` | Replaced by binary `readmit_30d` |

## Cohort notes

- 101,766 inpatient encounters across 130 US hospitals
- Overall 30-day readmission rate ≈ 11%
- Not for operational deployment without external validation
