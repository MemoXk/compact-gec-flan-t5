# Record of the BEA-2019 tokenisation correction (Section 6)

One row per blind-test system in `correction_record.tsv`; `correction_record.json` has the full record: checkpoint (archive file and SHA-256, or model revision), decoding settings, original and corrected output file with SHA-256, both CodaBench submission IDs with TP / FP / FN, the number of edits ERRANT extracts from each file, and the BEA-2019 development scores of the single development output file under the uncorrected and the corrected scoring. `submissions.json` is the input (submission IDs, official scores, submitted archives) and lists the git blob identifiers of the files that are unchanged since release v1.1.0, which predates the correction.

`python analysis/verify_correction.py --check` regenerates every corrected file from the original one with the published rule, asserts that only spaces differ, recounts the edits and compares everything with this record.
