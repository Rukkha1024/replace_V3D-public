# Event Workbook Schema

The pipeline reads `data/perturb_inform.xlsm`. Workbook sheet names, column names, metadata keys, and categorical values must use English.

## `platform` Sheet

The `platform` sheet must contain these columns:

| Column | Description |
|--------|-------------|
| `subject` | Subject identifier shared with the `meta` sheet and C3D filename mapping |
| `velocity` | Nominal platform velocity |
| `trial` | Trial number |
| `platform_onset` | Platform-motion onset frame |
| `platform_offset` | Platform-motion offset frame |
| `step_onset` | Optional step-onset frame |
| `step_TF` | Trial class: `step` or `nonstep` |
| `state` | Trial state used by filtering and reporting |
| `filter_pass` | Boolean trial-selection result |

## `meta` Sheet

The `meta` sheet uses a wide layout. The first column must be named `subject`; its cells contain metadata keys. Each remaining column represents one subject.

The pipeline uses these metadata keys:

| Key | Description |
|-----|-------------|
| `initial` | Optional filename alias for the subject |
| `age` | Age in years |
| `sex` | `M`, `MALE`, `MAN`, `F`, `FEMALE`, or `WOMAN` |
| `height_cm` | Standing height in centimeters |
| `body_mass_kg` | Body mass in kilograms |
| `leg_length_cm` | Leg length in centimeters for xCOM calculation |
| `dominant_side` | Dominant side: `L`, `LEFT`, `R`, or `RIGHT` |
| `sit_and_reach_cm` | Sit-and-reach result in centimeters |

The VBA report generator also reads the existing English performance-test keys referenced in `scripts/vba_report_generator.bas`.

## `transpose_meta` Sheet

The optional `transpose_meta` sheet stores one subject per row. It must contain a `subject` column and may contain an alias column named `initial`, `alias`, `code`, or `id`.

## Migration Requirement

Legacy workbooks with non-English field names are not accepted. Rename their metadata keys and categorical values to the English contract before running the pipeline or syncing the VBA modules.
