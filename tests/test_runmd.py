import unittest
from pathlib import Path


class TestRunMd(unittest.TestCase):
    """Tests for RUN.md pipeline instructions."""

    def setUp(self):
        self.runmd_path = Path("RUN.md")

    def test_runmd_exists(self):
        """RUN.md must exist at the project root."""
        self.assertTrue(self.runmd_path.exists(), "RUN.md must exist")

    def test_runmd_mentions_pipeline_command(self):
        """RUN.md should instruct users to run python run_pipeline.py."""
        content = self.runmd_path.read_text(encoding="utf-8")
        self.assertIn("python run_pipeline.py", content,
                      "RUN.md should instruct users to run python run_pipeline.py")

    def test_runmd_mentions_pipeline_before_api(self):
        """RUN.md should instruct to run the pipeline before starting the API."""
        content = self.runmd_path.read_text(encoding="utf-8").lower()
        self.assertIn("before starting the api", content,
                      "RUN.md should instruct to run the pipeline before starting the API")

    def test_runmd_keeps_test_instructions(self):
        """RUN.md should keep test instructions."""
        content = self.runmd_path.read_text(encoding="utf-8")
        self.assertIn("unittest discover", content,
                      "RUN.md should keep unittest test instructions")
        self.assertIn("pytest", content,
                      "RUN.md should keep pytest test instructions")

    def test_runmd_keeps_api_startup(self):
        """RUN.md should keep API startup instructions."""
        content = self.runmd_path.read_text(encoding="utf-8")
        self.assertIn("uvicorn api.main:app", content,
                      "RUN.md should keep uvicorn API startup instructions")


if __name__ == "__main__":
    unittest.main()
