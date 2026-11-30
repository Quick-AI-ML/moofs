from .mofs_rfga import MOFSRFGA
from .nsga2 import NSGA2
from .nsga2_sdr import NSGA2SDR
from .sparseea import SparseEA
from .spea2 import SPEA2

ALGORITHMS = {
    "mofs-rfga": MOFSRFGA,
    "nsga2": NSGA2,
    "nsga2-sdr": NSGA2SDR,
    "spea2": SPEA2,
    "sparseea": SparseEA,
}

__all__ = ["MOFSRFGA", "NSGA2", "NSGA2SDR", "SPEA2", "SparseEA", "ALGORITHMS"]
