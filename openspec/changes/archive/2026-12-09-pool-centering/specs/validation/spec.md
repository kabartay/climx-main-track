## ADDED Requirements

### Requirement: Finite-pool centering

The emulator SHALL support removing a set fraction of the analog members' mean monthly departure from the target's
forced statistics, per target year, variable, cell and month, excluding same-calendar-year members, as a daily-field
operation; a fraction of zero SHALL reproduce the uncorrected fields exactly.

#### Scenario: Zero fraction

- **WHEN** the fraction is 0
- **THEN** every daily field equals the one produced without the correction

#### Scenario: Full fraction

- **WHEN** the fraction is 1
- **THEN** the count-weighted mean monthly departure of the analog members from the forced statistic is zero for
  temperatures and close to zero for rain (log of a mean versus mean of logs)
