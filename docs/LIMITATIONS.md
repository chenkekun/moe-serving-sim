# Scope and Limitations

This document states plainly what this repository does and does not cover.

## What is covered

- The reference implementation of the mechanisms described in the README.
- Numerical and behavioural properties asserted by the test/verification suite.
- Documentation of the design and its trade-offs.

## What is not covered

- **Production readiness.** No performance guarantees, no load testing at scale, no operational runbooks.
- **Integration.** Adapters for external frameworks, datasets or deployment targets are not included.
- **Trained artifacts.** Model weights, checkpoints and large datasets are not part of this repository.
- **Support.** Issues are triaged on a best-effort basis; there is no support contract.

## Interpreting the numbers

Measurements in the documentation describe the reference configuration and the workload used by the verification scripts. They are intended to make the mechanisms checkable, not to predict behaviour on arbitrary inputs or hardware.
