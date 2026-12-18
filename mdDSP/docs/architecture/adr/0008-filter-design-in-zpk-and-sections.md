# ADR-0008: Filter design in double precision, as zeros/poles/gain and sections

- Status: accepted
- Date: 2026-12-15

## Context

IIR design produces poles and zeros; the filter is run as a recursion on
coefficients. The common representations are polynomials (b, a),
zeros/poles/gain (zpk) and second-order sections (sos). Polynomial
coefficients of high-order filters are ill-conditioned: the roots move far
more than the rounding of the coefficients, and sharp filters can become
unstable when their b/a coefficients are rounded.

## Decision

- Design functions live in `mddsp::design`, return plain data (`Zpk`,
  `std::vector<Section>`), and never construct filter objects. Application
  classes (`FirFilter`, `SosFilter`, `IirFilter`) take coefficients. Design
  and application are therefore independent, as the design requirements requires.
- Design always runs in double precision, whatever precision the filter will
  run in. FIR coefficients are rounded once when a float32 filter is
  constructed. (Changed in the numerical and research validation reviews: second-order sections keep
  double coefficients and state also for float32 signals, in the Python
  filters, `SosFilter<float>` and `Graph<float>`; rounding narrow-band
  sections to float32 moved the poles enough to halve a low-pass DC gain.
  The C++ `IirFilter<float>` still rounds its b/a coefficients to float.)
- The pipeline keeps zpk until the final pairing into sections. The Python API
  offers `output="sos"` (default) and `output="zpk"`, not `"ba"`. `IirFilter`
  exists for user-supplied b/a coefficients and low orders.
- The section row layout is SciPy's `[b0, b1, b2, a0, a1, a2]`, so arrays move
  between the two libraries unchanged.
- Accuracy of designs is verified against designs computed in 50-digit
  arithmetic from the closed forms, not only against SciPy.

## Consequences

- Users who need b/a must expand it themselves and accept the conditioning.
- The pairing of poles and zeros into sections differs from SciPy's in detail;
  responses agree (to 1e-11 in the tests), coefficients do not.
