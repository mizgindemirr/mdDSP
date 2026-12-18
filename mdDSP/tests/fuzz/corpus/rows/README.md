# Regression corpus for mddsp_fuzz_rows

Inputs that once triggered a finding, replayed by the CTest run and by
libFuzzer. File names say what they reproduce.

| File | Decodes to | Origin |
|---|---|---|
| `ci1-rows0-len2pow32-unbounded-allocation.bin` | buffer 766, rows 0, len 2^32 (an expectation row of 32 GiB in the old harness) | libFuzzer in CI run 50086836825, artifact `rows-crash-0c2cf6818b7c04f39948f2897a84b7c578a4f8ff` (SHA-1 verified, unchanged) |
