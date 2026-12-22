from typing import Dict

from .det_engine import evaluate, train_one_epoch
from .solver import BaseSolver
from .det_solver import DetSolver


TASKS: Dict[str, BaseSolver] = {
    'detection': DetSolver,
}
