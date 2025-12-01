import importlib.metadata

try:
    # When installed via pip, the distribution is named "mem0ai"
    __version__ = importlib.metadata.version("mem0ai")
except importlib.metadata.PackageNotFoundError:
    # Fallback for local development when the package is imported from source
    __version__ = "0.0.0"

from mem0.client.main import AsyncMemoryClient, MemoryClient  # noqa
from mem0.memory.main import AsyncMemory, Memory  # noqa
