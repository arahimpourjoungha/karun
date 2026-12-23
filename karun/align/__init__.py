"""Streams onto the session time base: one value per subject x session x measure.

:data:`RULES` is the catalogue of alignment rules (pre-session window, during,
post-session, same-day mean, daily sum, previous day, previous night, nearest
prompt, last value, rolling N-day mean); every measure has a default
(:func:`default_rule`) that a study can override per measure. :func:`align`
returns the features and a coverage report saying which sessions got no value
and why.
"""
from .align import Alignment, AlignmentWarning, align, default_rule, effective_default
from .rules import RULES, Rule, rule, rule_table

__all__ = ["Alignment", "AlignmentWarning", "RULES", "Rule", "align", "default_rule", "effective_default", "rule",
           "rule_table"]
