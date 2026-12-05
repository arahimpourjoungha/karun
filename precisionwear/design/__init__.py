"""Study designs, and the gate that keeps analyses within what a design supports.

>>> from precisionwear.design import infer_design, available, check
>>> infer_design(study).id                      # doctest: +SKIP
'precision'
>>> check(study, "fingerprint").reason          # doctest: +SKIP
"fingerprint is not defined for a 'precision' design ..."
"""
from .designs import DESIGNS, Design, DesignError, DesignInference, designs_table, get_design, infer_design
from .flow import StudyFlow, study_flow
from .gate import CATALOGUE, Check, DesignOverrideWarning, Requirement, available, check, register, require
from .shape import DataShape, arms_of, session_table, shape_of

__all__ = [
    "CATALOGUE", "Check", "DESIGNS", "DataShape", "Design", "DesignError", "DesignInference",
    "DesignOverrideWarning", "Requirement", "arms_of", "available", "check", "designs_table", "get_design",
    "infer_design", "register", "require", "session_table", "shape_of", "StudyFlow", "study_flow",
]
