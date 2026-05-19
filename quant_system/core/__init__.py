"""
复合体理学量化交易系统 - 核心模块
基于"一现象，三视界"复合体理学诠释法
"""

from .consensus_field import ConsensusField
from .jitter_model import JitterModel
from .phase_transition import PhaseTransitionDetector
from .holo_pupation import HoloPupationModel
from .tai_mechanism import TAIMechanism
from .immune_defense import HIDS_Defense
from .digital_twin import DigitalTwin
from .ftel_operator import FtelOperator

__all__ = [
    'ConsensusField',
    'JitterModel',
    'PhaseTransitionDetector',
    'HoloPupationModel',
    'TAIMechanism',
    'HIDS_Defense',
    'DigitalTwin',
    'FtelOperator'
]
