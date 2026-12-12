import os
import unittest

class TestDashboardUI(unittest.TestCase):
    def setUp(self):
        self.html_path = os.path.join("api", "web", "dashboard", "index.html")
        self.css_path = os.path.join("api", "web", "dashboard", "dashboard.css")
        self.js_path = os.path.join("api", "web", "dashboard", "dashboard.js")

    def test_html_file_exists(self):
        self.assertTrue(os.path.exists(self.html_path), f"HTML file not found at {self.html_path}")

    def test_css_file_exists(self):
        self.assertTrue(os.path.exists(self.css_path), f"CSS file not found at {self.css_path}")

    def test_js_file_exists(self):
        self.assertTrue(os.path.exists(self.js_path), f"JavaScript file not found at {self.js_path}")

    def test_html_content(self):
        if not os.path.exists(self.html_path):
            self.skipTest("HTML file not created yet")
        with open(self.html_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("User recommendations", content)
        self.assertIn("Similar products", content)
        self.assertIn("Trending products", content)
        self.assertIn("Model comparison", content)
        self.assertIn("dashboard.css", content)
        self.assertIn("dashboard.js", content)

    def test_css_content(self):
        if not os.path.exists(self.css_path):
            self.skipTest("CSS file not created yet")
        with open(self.css_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("--bg-color", content)
        self.assertIn("--btn-main", content)

    def test_js_content(self):
        if not os.path.exists(self.js_path):
            self.skipTest("JS file not created yet")
        with open(self.js_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("fetchUserRecommendations", content)
        self.assertIn("fetchSimilarProducts", content)
        self.assertIn("fetchTrendingProducts", content)
        self.assertIn("fetchModelComparison", content)

if __name__ == "__main__":
    unittest.main()
