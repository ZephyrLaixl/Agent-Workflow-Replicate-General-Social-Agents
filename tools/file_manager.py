"""File management tool for agents."""

import json
import shutil
from pathlib import Path
from typing import Optional, List, Dict, Any


class FileManager:
    """Tool for file operations."""

    def __init__(self, base_dir: Optional[Path] = None):
        """Initialize file manager.

        Args:
            base_dir: Base directory for operations
        """
        self.base_dir = base_dir or Path.cwd()

    def read_file(self, path: Path | str) -> str:
        """Read file content.

        Args:
            path: File path

        Returns:
            File content
        """
        path = self._resolve_path(path)
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def write_file(
        self,
        path: Path | str,
        content: str,
        overwrite: bool = True,
    ) -> Dict[str, Any]:
        """Write content to file.

        Args:
            path: File path
            content: Content to write
            overwrite: Whether to overwrite existing file

        Returns:
            Operation result
        """
        path = self._resolve_path(path)

        if path.exists() and not overwrite:
            return {
                "success": False,
                "error": "File exists and overwrite=False",
            }

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return {
                "success": True,
                "path": str(path),
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }

    def read_json(self, path: Path | str) -> Dict[str, Any]:
        """Read JSON file.

        Args:
            path: File path

        Returns:
            Parsed JSON content
        """
        path = self._resolve_path(path)
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def write_json(
        self,
        path: Path | str,
        data: Dict[str, Any],
        indent: int = 2,
    ) -> Dict[str, Any]:
        """Write JSON file.

        Args:
            path: File path
            data: Data to write
            indent: JSON indentation

        Returns:
            Operation result
        """
        path = self._resolve_path(path)

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=indent)
            return {
                "success": True,
                "path": str(path),
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }

    def list_files(
        self,
        path: Optional[Path | str] = None,
        pattern: str = "*",
        recursive: bool = False,
    ) -> List[Path]:
        """List files in directory.

        Args:
            path: Directory path (default: base_dir)
            pattern: Glob pattern
            recursive: Whether to search recursively

        Returns:
            List of file paths
        """
        if path is None:
            path = self.base_dir
        else:
            path = self._resolve_path(path)

        if recursive:
            return list(path.rglob(pattern))
        else:
            return list(path.glob(pattern))

    def delete_file(self, path: Path | str) -> Dict[str, Any]:
        """Delete a file.

        Args:
            path: File path

        Returns:
            Operation result
        """
        path = self._resolve_path(path)

        if not path.exists():
            return {
                "success": False,
                "error": "File not found",
            }

        try:
            path.unlink()
            return {
                "success": True,
                "path": str(path),
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }

    def create_directory(
        self,
        path: Path | str,
        parents: bool = True,
    ) -> Dict[str, Any]:
        """Create directory.

        Args:
            path: Directory path
            parents: Create parent directories if needed

        Returns:
            Operation result
        """
        path = self._resolve_path(path)

        try:
            path.mkdir(parents=parents, exist_ok=True)
            return {
                "success": True,
                "path": str(path),
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }

    def copy_file(
        self,
        src: Path | str,
        dst: Path | str,
    ) -> Dict[str, Any]:
        """Copy file.

        Args:
            src: Source path
            dst: Destination path

        Returns:
            Operation result
        """
        src = self._resolve_path(src)
        dst = self._resolve_path(dst)

        if not src.exists():
            return {
                "success": False,
                "error": "Source file not found",
            }

        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return {
                "success": True,
                "src": str(src),
                "dst": str(dst),
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }

    def _resolve_path(self, path: Path | str) -> Path:
        """Resolve path relative to base_dir."""
        if isinstance(path, str):
            path = Path(path)

        if path.is_absolute():
            return path
        else:
            return self.base_dir / path
