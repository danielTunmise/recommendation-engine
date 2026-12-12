import os
import re
import unittest


class TestRequirements(unittest.TestCase):
    """Tests for the requirements.txt file."""

    def setUp(self):
        self.req_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "requirements.txt"
        )

    def test_file_exists(self):
        """Verify requirements.txt exists."""
        self.assertTrue(os.path.exists(self.req_path))

    def test_required_packages_present(self):
        """Verify all required packages are listed."""
        with open(self.req_path, "r") as f:
            content = f.read()
        
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        
        required_packages = [
            "pyyaml",
            "python-dotenv",
            "pandas",
            "numpy",
            "scikit-learn",
            "torch",
            "fastapi",
            "uvicorn",
            "pydantic",
            "matplotlib",
            "jupyter",
            "pytest"
        ]
        
        for pkg in required_packages:
            self.assertIn(pkg, lines, f"Missing required package: {pkg}")

    def test_no_unexpected_packages(self):
        """Verify no unexpected packages are listed."""
        with open(self.req_path, "r") as f:
            content = f.read()
        
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        
        allowed_packages = {
            "pyyaml",
            "python-dotenv",
            "pandas",
            "numpy",
            "scikit-learn",
            "torch",
            "fastapi",
            "uvicorn",
            "pydantic",
            "matplotlib",
            "jupyter",
            "pytest"
        }
        
        for line in lines:
            # Extract package name (before any version specifier)
            pkg_name = re.split(r'[<>=!~\[\s]', line)[0].strip()
            self.assertIn(pkg_name, allowed_packages, f"Unexpected package: {pkg_name}")

    def test_no_secrets_in_requirements(self):
        """Verify no secrets or API keys are in requirements.txt."""
        with open(self.req_path, "r") as f:
            content = f.read().lower()
        
        secret_patterns = ["api_key", "secret", "password", "token", "key="]
        for pattern in secret_patterns:
            self.assertNotIn(pattern, content, f"Potential secret found: {pattern}")


if __name__ == "__main__":
    unittest.main()
