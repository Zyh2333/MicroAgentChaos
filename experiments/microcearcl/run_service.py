"""Run service localization against the MicroCERCL benchmark."""
from . import run


def main(argv=None):
    return run.main(argv, service_only=True)


if __name__ == "__main__":
    main()
