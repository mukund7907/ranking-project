"""Provide timestamped console logs and periodic progress for project jobs.

Create a Logger with the project's ``logging`` settings, then use the standard
logging methods for messages. For long batch jobs, start a Progress reporter
to record the operation's size, periodic counts and elapsed time.
"""

import logging
from collections.abc import Mapping
from time import monotonic


class Logger(logging.Logger):
    """Configure a standalone stderr logger from the project settings.

    Messages use the standard Python logging API, such as
    ``logger.info("Loaded %s", source)``. Each instance owns its console
    handler, which keeps notebook reruns independent of root logging settings.

    Parameters
    ----------
    name : str, optional
        Display name included with the timestamp, level and message.
        Defaults to ``"ranking_project"``.
    config : Mapping or None, optional
        The ``logging`` section of the project configuration. ``active``
        enables messages and defaults to true. ``level`` sets the minimum
        severity and defaults to ``"INFO"``. ``progress_interval_seconds``
        controls the delay between periodic progress messages and defaults to 10.
    """

    def __init__(
        self,
        name: str = "ranking_project",
        config: Mapping | None = None,
    ):
        """Apply the logging settings and attach one timestamped stderr handler."""

        settings = config if config is not None else {}
        level = settings.get("level", "INFO")

        super().__init__(name, level.upper() if isinstance(level, str) else level)
        self.disabled = not settings.get("active", True)
        self.progress_interval = float(settings.get("progress_interval_seconds", 10))

        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        self.addHandler(handler)

    def progress(self, operation: str, total: int, unit: str) -> "Progress":
        """Start an INFO-level progress reporter for one batch operation.

        Parameters
        ----------
        operation : str
            Short description of the work, such as ``"Indexing source train"``.
        total : int
            Expected number of items for the entire operation.
        unit : str
            Display unit for the count, such as ``"queries"`` or ``"judgments"``.

        Returns
        -------
        Progress
            A reporter that has started its timer and logged the expected
            total. Pass the cumulative completed count to ``update`` after each
            batch, then call ``finish`` once the operation succeeds.
        """

        return Progress(self, operation, total, unit)


class Progress:
    """Track a single batch operation from start through successful completion.

    Normally constructed by :meth:`Logger.progress`. The reporter keeps an
    elapsed timer, applies the logger's interval to intermediate messages
    and writes the final total when the caller calls ``finish``.

    Parameters
    ----------
    logger : Logger
        Destination for the INFO-level messages.
    operation : str
        Description included in start, progress and completion messages.
    total : int
        Expected number of items in the operation.
    unit : str
        Human-readable label for the items being counted.
    """

    def __init__(self, logger: Logger, operation: str, total: int, unit: str):
        """Store the operation details, start a monotonic timer and log the total."""

        self.logger = logger
        self.operation = operation
        self.total = total
        self.unit = unit

        self.started = self.last_update = monotonic()
        self.logger.info("%s (%s %s)", operation, f"{total:,}", unit)

    def update(self, completed: int) -> None:
        """Report the cumulative completed count if a progress update is due.

        Pass the total processed across all batches, in the units supplied
        at initialization. For example, after batches of 100 and 200 rows,
        call ``update(300)``. A message is emitted only while work remains and
        the configured interval has elapsed since the start or previous update.
        The method returns ``None``.
        """

        now = monotonic()
        elapsed_since_update = now - self.last_update

        if completed < self.total and elapsed_since_update >= self.logger.progress_interval:
            self.logger.info(
                "%s: %s / %s %s",
                self.operation,
                f"{completed:,}",
                f"{self.total:,}",
                self.unit,
            )
            self.last_update = now

    def finish(self) -> None:
        """Log the configured total and elapsed time after a successful run.

        Call this after the operation has processed its expected total. The
        method takes no arguments and returns ``None``.
        """

        self.logger.info(
            "%s complete (%s %s in %.1fs)",
            self.operation,
            f"{self.total:,}",
            self.unit,
            monotonic() - self.started,
        )
