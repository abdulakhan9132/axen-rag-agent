import ast
import operator
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPBase
except ImportError:
    from mcp.server.fastmcp import FastMCP as _MCPBase

from app.ingest import get_chroma_collection
from app.retriever import retrieve_top_k

mcp = _MCPBase("axen-rag-tools")

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Division by zero")
        return float(_ALLOWED_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return float(_ALLOWED_UNARYOPS[type(node.op)](_safe_eval_node(node.operand)))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


@mcp.tool()
def calculator(expression: str) -> dict[str, Any]:
    """Safely evaluate an arithmetic math expression (supports +, -, *, /, //, %, **, parentheses)."""
    cleaned = expression.strip()
    if not cleaned:
        return {"expression": expression, "error": "Empty expression"}
    try:
        tree = ast.parse(cleaned, mode="eval")
        result = _safe_eval_node(tree)
        formatted: int | float = int(result) if result.is_integer() else round(result, 6)
        return {"expression": cleaned, "result": formatted}
    except Exception as exc:
        return {"expression": cleaned, "error": str(exc)}


@mcp.tool()
def list_documents() -> dict[str, Any]:
    """List all indexed PDF documents and how many chunks each has in ChromaDB."""
    collection = get_chroma_collection()
    total = collection.count()
    if total == 0:
        return {"total_chunks": 0, "documents": []}

    data = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in data.get("metadatas") or []:
        src = str((meta or {}).get("source", "unknown"))
        counts[src] = counts.get(src, 0) + 1

    docs = [{"source": src, "chunks": cnt} for src, cnt in sorted(counts.items())]
    return {"total_chunks": total, "documents": docs}


@mcp.tool()
def search_documents(query: str, top_k: int = 6) -> dict[str, Any]:
    """Search indexed PDF chunks semantically for a query and return passages with source and page."""
    hits = retrieve_top_k(query=query, top_k=top_k)
    return {"query": query, "results": hits}


if __name__ == "__main__":
    mcp.run()