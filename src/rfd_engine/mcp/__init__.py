"""Read-only MCP server package (`rfd-mcp`)."""

from rfd_engine.mcp.server import (
    RfdMcpServer,
    main,
    reject_nested_floats,
    wrap_untrusted_data,
)

__all__ = ["RfdMcpServer", "main", "reject_nested_floats", "wrap_untrusted_data"]
