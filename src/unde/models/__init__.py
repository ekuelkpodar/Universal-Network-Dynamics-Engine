"""Model implementations. Importing this package binds every model to its
workbook row (via @implements), so a workbook mismatch fails at import."""

from .adoption import Bass, Gompertz
from .cascade import IndependentCascade, LinearThreshold, WattsCascade
from .compartmental import SEIR, SEIRS, SI, SIR, SIRS, SIS
from .hawkes import Hawkes, HawkesN
from .synchronization import ActiveRotators, CoupledMapLattice, Kuramoto, SwingEquation
from .games import LogitResponse
from .opinion import FriedkinJohnsen, MajorityVote, NoisyVoter, QVoter, Voter, ZealotVoter
from .rumour import MakiThompson
from .spin import IsingGlauber, Potts
from .spiking import LIFNetwork, PulseCoupledOscillators
from .linear import Communicability, DeGroot, LaplacianDiffusion, RandomWalkWithRestart, SignedConsensus
from .economics import InoperabilityIO, Leontief
from .diffusion import AdvectionDiffusion, FractionalDiffusion, InsulatedHeatDiffusion, QuantumWalk
from .walks import (
    ContinuousTimeRandomWalk, ExtremeEventsOfWalkers, LevyWalk, MaximalEntropyRandomWalk, NonBacktrackingWalk,
    RandomWalk,
)

__all__ = [
    "SI", "SIS", "SIR", "SIRS", "SEIR", "IndependentCascade", "LinearThreshold", "WattsCascade",
    "RandomWalkWithRestart", "LaplacianDiffusion", "DeGroot", "Hawkes", "HawkesN",
    "Bass", "Gompertz", "Kuramoto", "SwingEquation", "CoupledMapLattice",
    "Voter", "FriedkinJohnsen", "ActiveRotators",
    "PulseCoupledOscillators", "LIFNetwork",
    "SEIRS", "NoisyVoter", "QVoter", "MakiThompson", "IsingGlauber",
    "ZealotVoter", "MajorityVote", "Potts", "LogitResponse",
    "RandomWalk", "MaximalEntropyRandomWalk", "NonBacktrackingWalk", "Communicability",
    "SignedConsensus", "Leontief", "InoperabilityIO",
    "InsulatedHeatDiffusion", "AdvectionDiffusion", "FractionalDiffusion", "QuantumWalk",
    "LevyWalk", "ContinuousTimeRandomWalk", "ExtremeEventsOfWalkers",
]
