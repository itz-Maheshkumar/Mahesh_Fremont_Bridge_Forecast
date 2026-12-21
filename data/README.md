# Data

`fremont_bridge_hourly.csv` is an export of the Fremont Bridge Bicycle Counter from the
City of Seattle open data portal.

| | |
|---|---|
| Dataset page | https://cos-data.seattle.gov/d/65db-xm6k |
| Direct CSV download | https://cos-data.seattle.gov/api/views/65db-xm6k/rows.csv?accessType=DOWNLOAD |
| Version used | Committed 21 December 2026 |
| Coverage | 2 October 2012 13:00 to 30 November 2026 23:00, 124,139 hourly rows |
| SHA-256 (LF line endings) | `95621aec89e669813d845801875daaa0f2918feb0dd496b0b0b8393771c7ed55` |

The file is committed because the portal can add or revise counts. A new download may give different results.
To check the copy you have: `sha256sum data/fremont_bridge_hourly.csv` (Linux) or
`Get-FileHash data/fremont_bridge_hourly.csv` (PowerShell).
