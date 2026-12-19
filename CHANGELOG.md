# Changelog

All notable changes to `moe-serving-sim` are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] - 2026-11-27

### Added

- Prefix-cache-aware routing score (`cache_aware_score`) with queue-wait and cost weights.
- SpecPrefill layer-group classification (run/defer/skip).
- PD disaggregation with KV migration and continuous batching.

### Changed

- Adaptive cache budget derived from measured available resources; removed fixed ceilings.

## [0.4.0] - 2026-10-09

### Added

- Incremental expert transfer (delta-only) with relay comparison.
- Layered prefill two-dimensional pipeline with compute/comm overlap.

## [0.3.0] - 2026-09-01

### Added

- Ablation matrix harness comparing baseline and each switch.
- Lane/device resource model with LRU expert residency.

## [0.2.0] - 2026-07-20

### Added

- Dataclass configuration for devices, model and scheduler.

## [0.1.0] - 2026-06-30

### Added

- Initial request-lifecycle simulator.

[Unreleased]: https://github.com/chenkekun/moe-serving-sim/commits/main
