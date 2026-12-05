# Display test.

"""Application entry point for Toto2 Phase 1."""

from experiment_controller import ExperimentController
from workbench import Workbench


def main() -> None:
    controller = ExperimentController()
    startup_error = None
    try:
        controller.prepare_experiment()
    except Exception as exc:
        startup_error = f"{type(exc).__name__}: {exc}"
    Workbench(controller, startup_error=startup_error).run()


if __name__ == "__main__":
    main()
