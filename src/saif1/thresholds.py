"""Numbers that more than one module must agree on, written once.

Standard library only (this module is imported by the API-path modules, which must not need numpy, pandas or fastf1).

MIN_COMMON_LAPS: the fewest laps a statistic over laps is allowed to rest on without a warning. Below it the minisector calibration has no threshold at all, and
the track map refuses to call a segment; a published median lap time resting on fewer usable laps carries the `few_usable_laps` caveat. One number, not an
invented one per use: a second copy in another module is how two answers to the same question come to disagree with no test failing.
"""

MIN_COMMON_LAPS = 10
