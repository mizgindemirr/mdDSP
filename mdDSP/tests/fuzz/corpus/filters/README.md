# Regression corpus for mddsp_fuzz_filters

Inputs that once triggered a finding, replayed by the CTest run and by
libFuzzer. File names say what they reproduce.

| File | Decodes to | Origin |
|---|---|---|
| `sc025-cheby1-bandpass-order39-nan.bin` | Chebyshev I band-pass, order 39, fs 61113.58 Hz, edges 596.8 / 22725.3 Hz, rp 0.687 dB | Local driver (MSVC), Phase 9.8. MSVC read the order's flag byte before its value byte. With the sequenced reads, bytes 2 and 3 were swapped so the file still decodes to this case (original SHA-1 b0b766b0bea7be99090ac2861aa11f4584f13192) |
| `sc030-cheby2-order2-397db-unstable-section.bin` | Chebyshev II low-pass, order 2, fs 21846.34 Hz, stopband edge 8468.21 Hz, rs 397.642 dB | libFuzzer in CI run 50086836825, artifact `filters-crash-0318e6ea33c24c238e63d861c8a7b1c0838f71a4` (SHA-1 verified, unchanged) |
