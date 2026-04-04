"""Code execution tool for agents."""

import subprocess
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List


class CodeExecutor:
    """Tool for executing Python code safely."""

    def __init__(
        self,
        working_dir: Optional[Path] = None,
        timeout: int = 300,
    ):
        """Initialize code executor.

        Args:
            working_dir: Working directory for execution
            timeout: Default timeout in seconds
        """
        self.working_dir = working_dir or Path.cwd()
        self.timeout = timeout

    def execute(
        self,
        code: str,
        timeout: Optional[int] = None,
        capture_output: bool = True,
    ) -> Dict[str, Any]:
        """Execute Python code.

        Args:
            code: Python code to execute
            timeout: Execution timeout in seconds
            capture_output: Whether to capture stdout/stderr

        Returns:
            Execution result with status, output, and error
        """
        timeout = timeout or self.timeout

        # Write code to temporary file
        temp_file = self.working_dir / "_temp_execute.py"
        with open(temp_file, "w") as f:
            f.write(code)

        try:
            # Execute
            result = subprocess.run(
                [sys.executable, str(temp_file)],
                cwd=self.working_dir,
                capture_output=capture_output,
                text=True,
                timeout=timeout,
            )

            return {
                "success": result.returncode == 0,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }

        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": f"Execution timed out after {timeout}s",
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }
        finally:
            # Clean up temp file
            if temp_file.exists():
                temp_file.unlink()

    def execute_script(
        self,
        script_path: Path,
        args: Optional[List[str]] = None,
        timeout: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute a Python script file.

        Args:
            script_path: Path to script
            args: Command line arguments
            timeout: Execution timeout

        Returns:
            Execution result
        """
        timeout = timeout or self.timeout
        args = args or []

        try:
            cmd = [sys.executable, str(script_path)] + args
            result = subprocess.run(
                cmd,
                cwd=self.working_dir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )

            return {
                "success": result.returncode == 0,
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }

        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": f"Execution timed out after {timeout}s",
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }

    def check_syntax(self, code: str) -> Dict[str, Any]:
        """Check Python code syntax without executing.

        Args:
            code: Python code to check

        Returns:
            Syntax check result
        """
        try:
            compile(code, "<string>", "exec")
            return {
                "valid": True,
                "message": "Syntax OK",
            }
        except SyntaxError as e:
            return {
                "valid": False,
                "error": f"Syntax error: {e}",
                "line": e.lineno,
            }
