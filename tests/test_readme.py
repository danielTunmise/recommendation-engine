import unittest
from pathlib import Path


class TestReadme(unittest.TestCase):

  def test_readme_exists_and_mentions_setup(self):
    readme_path = Path("README.md")
    self.assertTrue(readme_path.exists(), "README.md must exist")
    content = readme_path.read_text(encoding="utf-8")
    self.assertIn("pip install", content)
    self.assertIn(".env", content)
    self.assertIn("ADMIN_KEY", content)
    self.assertIn("uvicorn api.main:app", content)
    self.assertIn("pytest", content)


if __name__ == "__main__":
  unittest.main()
