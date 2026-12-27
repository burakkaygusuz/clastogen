"""Clastogen checks whether your pytest tests catch mistakes in an agent's system prompt."""

from importlib.metadata import version

from clastogen.core.models import Mutant
from clastogen.mutation.injection import override_prompt
from clastogen.mutation.mutator import PromptMutator
from clastogen.stats.assertions import assert_pass_rate, compute_wilson_interval, evaluate_pass_rate
from clastogen.stats.regression import assert_no_regression, evaluate_regression
from clastogen.stats.sprt import SPRT
from clastogen.stats.types import Decision, PassRateResult, RegressionResult, SPRTConfig, SPRTResult

__all__ = [
    "SPRT",
    "Decision",
    "Mutant",
    "PassRateResult",
    "PromptMutator",
    "RegressionResult",
    "SPRTConfig",
    "SPRTResult",
    "assert_no_regression",
    "assert_pass_rate",
    "compute_wilson_interval",
    "evaluate_pass_rate",
    "evaluate_regression",
    "override_prompt",
]

__version__ = version("clastogen")
