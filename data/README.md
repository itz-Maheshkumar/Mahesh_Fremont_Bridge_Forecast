# Data

`fremont_bridge_hourly.csv` is an export of the Fremont Bridge Bicycle Counter from the
City of Seattle open data portal.

| | |
|---|---|
| Dataset page | https://cos-data.seattle.gov/d/65db-xm6k |
| Data API (CSV) | https://cos-data.seattle.gov/resource/65db-xm6k.csv?$limit=200000&$order=date |
| Version used | Matches the portal on 21 December 2026: all 124,139 rows and all three counts are the same |
| Coverage | 2 October 2012 13:00 to 30 November 2026 23:00, 124,139 hourly rows |
| SHA-256 (LF line endings) | `95621aec89e669813d845801875daaa0f2918feb0dd496b0b0b8393771c7ed55` |

The file is committed so that results do not change when the portal is updated. The API returns the same counts with
different column names and date format, so the scripts read this file, not the API output.
To check the copy you have: `sha256sum data/fremont_bridge_hourly.csv` (Linux) or
`Get-FileHash data/fremont_bridge_hourly.csv` (PowerShell).
