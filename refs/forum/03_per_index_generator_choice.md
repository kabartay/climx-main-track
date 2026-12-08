# Clarification thread: per-index choice of daily-field generator (pasted by owner 2026-12-08)

Host rulings (Oscar J. Pellicer-Valero):

1. Choosing, index by index, which generator supplies the submitted values is NOT allowed: it is a weighted blend
   with weights 0 and 1. All 15 indices must be computed from the SAME set of daily fields.
2. Combining generators at the FIELD level is allowed, e.g. temperature from one generator and precipitation from
   another, as long as all indices are then computed from that single set of fields.
3. A resampling emulator may choose template years independently per grid cell (candidate-year settings fitted on
   the training scenarios): allowed. The condition on realizations is about averaging: every realization enters
   every cell's mean exactly once, with equal weight. How each realization is generated is a modelling choice.
4. Open follow-up (no host answer in the paste): N realizations, a fixed share from procedure A and the rest from
   procedure B, share constant across years/cells/indices and chosen on training scenarios.

Earlier host answers referenced in the thread (not pasted): repeated draws / realizations averaged per index are
allowed; "same draws for all indices and grid cells".
