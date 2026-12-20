python - <<'PY'
from pathlib import Path

from torchvision.models import resnet18

from lightstream.core.analytical_geometry import graph_cache, trace_geometry
from lightstream.models.resnet.factories import split_resnet


def memory_kib():
    return {
        line.split(":", 1)[0]: int(line.split()[1])
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith(("VmRSS:", "VmHWM:"))
    }


model = split_resnet(resnet18(weights=None)).eval().double()

Path("/proc/self/clear_refs").write_text("5\n")
baseline = memory_kib()["VmRSS"]
cache = graph_cache(trace_geometry(model), 1600, 1600, report=None)
peak = memory_kib()["VmHWM"]

print(f"Starting RSS:          {baseline / 1024:.2f} MiB")
print(f"Peak RSS during build: {peak / 1024:.2f} MiB")
print(f"Extra peak RSS:        {max(0, peak - baseline) / 1024:.2f} MiB")
PY
