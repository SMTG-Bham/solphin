# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versioning: [SemVer](https://semver.org/).

## [Unreleased]

### Added
- Publications page in the docs listing papers that use `solphin`.

## [1.1.0] - 2026-12-09

### Added
- Ionic contribution to the static dielectric constant (#88).
- AMSET transport reader and doping-dependent mobility for the PV figure of merit, with Cu2GeS3 reference data and a
  tutorial (#93).

### Changed
- `plot_FOM_vs_doping` log-scales the doping axis on both panels.

### Fixed
- `select_mobility` doping-window checks tolerate AMSET's float error.

## [1.0.0] - 2026-09-21

First public release.

[Unreleased]: https://github.com/SMTG-Bham/solphin/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/SMTG-Bham/solphin/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/SMTG-Bham/solphin/releases/tag/v1.0.0
