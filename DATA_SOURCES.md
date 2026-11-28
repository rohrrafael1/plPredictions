# Data sources and provenance

## Match archive

- Provider: OpenFootball contributors.
- Repository: https://github.com/openfootball/football.json
- Source terms: https://github.com/openfootball/football.json/blob/master/LICENSE.md
- License: CC0-1.0; the original supplied text is preserved in DATA_LICENSE.md.
- Scope of the original snapshot: Premier League season files from 2010/11 through the available portion of 2026/27.
- Snapshot report date: November 10, 2026.
- Last completed result in that snapshot: September 20, 2026.

The original package records 6,130 completed matches. Raw data, retrieval timestamps, checksums, and normalized rows will be introduced with the data stage; they are not shipped in the current documentation stage.

The England text archive was also consulted when investigating incomplete current-season coverage:
https://github.com/openfootball/england/blob/master/2026-27/1-premierleague.txt

## Reproduction boundaries

Downloading the current upstream archive and reproducing a historical snapshot are different operations. A refresh may include added or corrected results. Preserve source bytes and checksums for historical comparisons, and display the actual latest completed result rather than treating missing past scores as future fixtures.

Historical results were downloaded retrospectively. Match dates are available, but original publication timestamps and later historical corrections cannot be reconstructed. Chronological feature construction alone does not establish that the archive is a point-in-time historical feed.

CC0 attribution here concerns the source data only; it does not select a license for this project's code.
