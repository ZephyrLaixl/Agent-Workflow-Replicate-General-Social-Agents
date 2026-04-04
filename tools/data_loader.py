"""Data loading tool for GSA experiments."""

import json
from pathlib import Path
from typing import Dict, List, Any, Optional


class DataLoader:
    """Tool for loading and processing data."""

    def __init__(self, data_dir: Optional[Path] = None):
        """Initialize data loader.

        Args:
            data_dir: Data directory
        """
        self.data_dir = data_dir or Path.cwd() / "data"

    def load_human_data(self, csv_path: Optional[Path] = None) -> Dict[str, List[float]]:
        """Load human experimental data.

        Args:
            csv_path: Path to CSV file (default: data_dir/human_data.csv)

        Returns:
            Dictionary of {game_id: pmf_list}
        """
        if csv_path is None:
            csv_path = self.data_dir / "human_data.csv"

        if not csv_path.exists():
            # Try to load from embedded data
            return self._load_embedded_human_data()

        # Parse CSV
        return self._parse_human_data_csv(csv_path)

    def _load_embedded_human_data(self) -> Dict[str, List[float]]:
        """Load embedded human data (from Arad & Rubinstein 2012).

        Returns:
            Human data PMFs for each game variant
        """
        # Data from Arad & Rubinstein (2012)
        # Table 1: Basic game (N=108)
        basic_counts = {
            11: 4, 12: 0, 13: 3, 14: 6, 15: 1,
            16: 6, 17: 32, 18: 30, 19: 12, 20: 6,
        }

        # Table 2: Cycle game (N=103)
        cycle_counts = {
            11: 1, 12: 0, 13: 1, 14: 2, 15: 4,
            16: 10, 17: 20, 18: 35, 19: 18, 20: 13,
        }

        # Table 3: Costless game (N=100)
        costless_counts = {
            11: 2, 12: 1, 13: 2, 14: 8, 15: 8,
            16: 12, 17: 25, 18: 28, 19: 10, 20: 4,
        }

        def counts_to_pmf(counts: Dict[int, int], actions: List[int]) -> List[float]:
            total = sum(counts.values())
            return [counts.get(a, 0) / total for a in actions]

        actions = list(range(11, 21))

        return {
            "11_20_basic": counts_to_pmf(basic_counts, actions),
            "11_20_cycle": counts_to_pmf(cycle_counts, actions),
            "11_20_costless": counts_to_pmf(costless_counts, actions),
        }

    def _parse_human_data_csv(self, csv_path: Path) -> Dict[str, List[float]]:
        """Parse human data from CSV file.

        Args:
            csv_path: Path to CSV file

        Returns:
            Human data PMFs
        """
        import csv

        data = {"11_20_basic": [], "11_20_cycle": [], "11_20_costless": []}
        actions = list(range(11, 21))

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Parse based on CSV format
                # Expected format: action,basic_count,cycle_count,costless_count
                try:
                    action = int(row.get("action", row.get("Choice", "")))
                    if action not in actions:
                        continue

                    basic = float(row.get("basic", row.get("basic_count", 0)))
                    cycle = float(row.get("cycle", row.get("cycle_count", 0)))
                    costless = float(row.get("costless", row.get("costless_count", 0)))

                    if len(data["11_20_basic"]) == 0:
                        data["11_20_basic"].append(basic)
                        data["11_20_cycle"].append(cycle)
                        data["11_20_costless"].append(costless)
                    else:
                        idx = action - 11
                        if idx < len(data["11_20_basic"]):
                            data["11_20_basic"][idx] = basic
                            data["11_20_cycle"][idx] = cycle
                            data["11_20_costless"][idx] = costless

                except (ValueError, KeyError):
                    continue

        # Normalize to PMF
        for key in data:
            total = sum(data[key])
            if total > 0:
                data[key] = [x / total for x in data[key]]

        return data

    def load_experiment_results(
        self,
        run_dir: Path,
    ) -> Dict[str, Any]:
        """Load experiment results.

        Args:
            run_dir: Run directory

        Returns:
            Results dictionary
        """
        results_path = run_dir / "results.json"
        if results_path.exists():
            with open(results_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def load_distribution(
        self,
        dist_path: Path,
    ) -> Optional[Dict[str, Any]]:
        """Load distribution result.

        Args:
            dist_path: Path to distribution JSON

        Returns:
            Distribution data or None
        """
        if dist_path.exists():
            with open(dist_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def save_data(
        self,
        data: Dict[str, Any],
        filename: str,
        format: str = "json",
    ) -> Dict[str, Any]:
        """Save data to file.

        Args:
            data: Data to save
            filename: Output filename
            format: File format ("json" or "csv")

        Returns:
            Save result
        """
        output_path = self.data_dir / filename

        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)

            if format == "json":
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
            elif format == "csv":
                import csv
                with open(output_path, "w", encoding="utf-8", newline="") as f:
                    if data and isinstance(data, list) and isinstance(data[0], dict):
                        writer = csv.DictWriter(f, fieldnames=data[0].keys())
                        writer.writeheader()
                        writer.writerows(data)

            return {
                "success": True,
                "path": str(output_path),
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }
