import unittest
from pathlib import Path
import os
from api.static_setup import ensure_static_dir, create_env_example, verify_env_exists, setup_dashboard_assets


class TestStaticSetup(unittest.TestCase):
    def test_ensure_static_dir(self):
        d = ensure_static_dir("api/static_test_dir")
        self.assertTrue(d.exists())
        self.assertTrue(d.is_dir())
        # cleanup
        for f in d.iterdir():
            f.unlink()
        d.rmdir()

    def test_create_env_example(self):
        test_env_path = ".env.example.test"
        if Path(test_env_path).exists():
            Path(test_env_path).unlink()
        create_env_example(test_env_path)
        self.assertTrue(Path(test_env_path).exists())
        content = Path(test_env_path).read_text(encoding="utf-8")
        self.assertIn("ADMIN_KEY=", content)
        Path(test_env_path).unlink()

    def test_verify_env_exists(self):
        res = verify_env_exists()
        self.assertTrue(res)

    def test_setup_dashboard_assets(self):
        test_dir = "api/static_test_assets"
        setup_dashboard_assets(test_dir)
        p = Path(test_dir)
        self.assertTrue((p / "index.html").exists())
        self.assertTrue((p / "dashboard.css").exists())
        self.assertTrue((p / "dashboard.js").exists())
        
        # cleanup
        for f in p.iterdir():
            f.unlink()
        p.rmdir()


if __name__ == "__main__":
    unittest.main()
