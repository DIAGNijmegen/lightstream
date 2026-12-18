"""Report elapsed time and sampled process memory for example phases."""

from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from time import perf_counter


def _resident_bytes():
    """Read current process RSS on Linux, in bytes."""
    try:
        with Path("/proc/self/status").open() as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


@contextmanager
def measure(label):
    """Time one phase and sample its additional resident memory.

    Parameters
    ----------
    label : str
        Phase name printed alongside the measurements.

    Yields
    ------
    None
        Run the phase inside the context.

    Notes
    -----
    RSS includes native tensor allocations and allocator overhead. The
    reported increase is relative to the RSS at the start of this phase.
    Sampling can miss short spikes, and memory retained from earlier phases
    can be reused. These numbers are process-level estimates.
    """
    baseline = _resident_bytes()
    peak = baseline
    stop = Event()

    def sample():
        nonlocal peak
        while not stop.wait(0.005):
            current = _resident_bytes()
            if current is not None:
                peak = max(peak, current)

    sampler = None
    if baseline is not None:
        sampler = Thread(target=sample, daemon=True)
        sampler.start()
    start = perf_counter()
    try:
        yield
    finally:
        elapsed = perf_counter() - start
        if sampler is None:
            print(f"{label}: {elapsed:.3f}s | RSS estimate unavailable without Linux /proc")
        else:
            stop.set()
            sampler.join()
            final = _resident_bytes()
            if final is not None:
                peak = max(peak, final)
            mib = 1024 ** 2
            print(
                f"{label}: {elapsed:.3f}s | sampled peak RSS {peak / mib:.1f} MiB "
                f"(+{(peak - baseline) / mib:.1f} MiB from phase start)"
            )
