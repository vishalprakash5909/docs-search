"""Low-memory guard: the indexer refuses to start when the Mac is short on free memory."""
import re
import subprocess


def free_mb() -> int:
    """Free + inactive + speculative + purgeable memory in MB on macOS (vm_stat). Returns a large number if unknown."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        page = int(re.search(r"page size of (\d+) bytes", out).group(1))
        pages = sum(int(m.group(1)) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")
                    for m in [re.search(rf"{k}:\s+(\d+)", out)] if m)
        return pages * page // (1024 * 1024)
    except Exception:
        return 10**6


def enough(min_free_mb: int, probe=free_mb) -> bool:
    return probe() >= min_free_mb
