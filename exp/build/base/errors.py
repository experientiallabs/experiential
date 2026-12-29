"""Build failures shared by the runner and stage implementations."""


class StageUnavailableError(ValueError):
    """A requested stage cannot run against its current inputs."""
