# Security policy

mdDSP is under active development. Security fixes are prioritized on the
current development branch. Older releases may not receive fixes.

## Reporting a vulnerability

Use private vulnerability reporting on the Security tab of the repository,
if enabled. Otherwise, contact the maintainer privately through the contact
information on the repository. Do not post vulnerability details or sensitive
reproduction data in a public issue.

Include the affected version or commit, operating system, compiler or Python
version, backend, a minimal reproduction, and the observed impact. Avoid
including credentials or personal data.

## Scope and limitations

The library is tested with sanitizers and fuzzing in selected configurations.
These tests do not establish the absence of vulnerabilities. In particular,
CUDA raw device pointer APIs require the caller to supply valid buffers of
sufficient size; Compute Sanitizer and multi-GPU validation remain outstanding.
See the [safety and correctness audit](docs/audit/safety-and-correctness.md)
for the validation scope and known limitations.
