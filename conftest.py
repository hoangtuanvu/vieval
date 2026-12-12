"""vieval's test suite is standard-library Python. gym/ holds NeMo Gym servers and benchmarks whose tests
import nemo_gym and run in the venvs Gym builds (`gym env test`): keep a repository-wide pytest run from
collecting them."""

collect_ignore = ["gym"]
