import os
import re
import unittest
from pathlib import Path


class TestDashboardHTML(unittest.TestCase):
    """Test that index.html contains all four required sections."""

    @classmethod
    def setUpClass(cls):
        """Load the dashboard HTML file."""
        dashboard_path = Path(__file__).parent.parent / "api" / "web" / "dashboard" / "index.html"
        if not dashboard_path.exists():
            raise FileNotFoundError(f"Dashboard HTML not found at {dashboard_path}")
        cls.html_content = dashboard_path.read_text(encoding="utf-8")

    def test_html_file_exists(self):
        """Test that index.html exists."""
        dashboard_path = Path(__file__).parent.parent / "api" / "web" / "dashboard" / "index.html"
        self.assertTrue(dashboard_path.exists(), f"index.html not found at {dashboard_path}")

    def test_user_recommendations_section_exists(self):
        """Test that User Recommendations section exists."""
        # Check for section heading
        self.assertIn("User Recommendations", self.html_content,
                      "User Recommendations section heading not found")
        # Check for user_id input
        self.assertRegex(self.html_content, r'user_id|userId|user-id',
                         "User ID input field not found")
        # Check for model select
        self.assertIn("model", self.html_content.lower(),
                      "Model select dropdown not found")
        # Check for fetch button
        self.assertIn("fetch", self.html_content.lower(),
                      "Fetch button not found")
        # Check for results table
        self.assertIn("table", self.html_content.lower(),
                      "Results table not found")

    def test_trending_products_section_exists(self):
        """Test that Trending Products section exists."""
        self.assertIn("Trending Products", self.html_content,
                      "Trending Products section heading not found")
        # Check for refresh button
        self.assertIn("refresh", self.html_content.lower(),
                      "Refresh button not found")
        # Check for results table
        self.assertIn("table", self.html_content.lower(),
                      "Results table not found")

    def test_similar_products_section_exists(self):
        """Test that Similar Products section exists."""
        self.assertIn("Similar Products", self.html_content,
                      "Similar Products section heading not found")
        # Check for item_id input
        self.assertRegex(self.html_content, r'item_id|itemId|item-id',
                         "Item ID input field not found")
        # Check for fetch button
        self.assertIn("fetch", self.html_content.lower(),
                      "Fetch button not found")
        # Check for results table
        self.assertIn("table", self.html_content.lower(),
                      "Results table not found")

    def test_model_comparison_section_exists(self):
        """Test that Model Comparison section exists."""
        self.assertIn("Model Comparison", self.html_content,
                      "Model Comparison section heading not found")
        # Check for static table
        self.assertIn("table", self.html_content.lower(),
                      "Results table not found")

    def test_html_structure_valid(self):
        """Test that HTML has valid structure with required elements."""
        # Check for DOCTYPE or html tag
        self.assertTrue(
            "<!DOCTYPE html>" in self.html_content or "<html" in self.html_content,
            "HTML document structure not found"
        )
        # Check for head and body tags
        self.assertIn("<head", self.html_content, "HTML head section not found")
        self.assertIn("<body", self.html_content, "HTML body section not found")
        # Check for script tag for dashboard.js
        self.assertIn("dashboard.js", self.html_content,
                      "dashboard.js not linked in HTML")


class TestDashboardCSS(unittest.TestCase):
    """Test that dashboard.css loads and contains required styles."""

    @classmethod
    def setUpClass(cls):
        """Load the dashboard CSS file."""
        css_path = Path(__file__).parent.parent / "api" / "web" / "dashboard" / "dashboard.css"
        if not css_path.exists():
            raise FileNotFoundError(f"Dashboard CSS not found at {css_path}")
        cls.css_content = css_path.read_text(encoding="utf-8")

    def test_css_file_exists(self):
        """Test that dashboard.css exists."""
        css_path = Path(__file__).parent.parent / "api" / "web" / "dashboard" / "dashboard.css"
        self.assertTrue(css_path.exists(), f"dashboard.css not found at {css_path}")

    def test_css_has_color_variables(self):
        """Test that CSS defines color variables."""
        # Check for CSS custom properties or common color definitions
        has_colors = (
            ":root" in self.css_content or
            "color" in self.css_content or
            "--" in self.css_content or
            "#fff" in self.css_content or
            "#000" in self.css_content
        )
        self.assertTrue(has_colors, "CSS color definitions not found")

    def test_css_has_spacing_scale(self):
        """Test that CSS implements spacing scale."""
        # Check for common spacing patterns
        has_spacing = (
            "margin" in self.css_content or
            "padding" in self.css_content or
            "gap" in self.css_content or
            "space" in self.css_content
        )
        self.assertTrue(has_spacing, "CSS spacing definitions not found")

    def test_css_has_table_styles(self):
        """Test that CSS has table styling."""
        self.assertIn("table", self.css_content, "Table styles not found in CSS")

    def test_css_has_button_styles(self):
        """Test that CSS has button styling."""
        self.assertIn("button", self.css_content, "Button styles not found in CSS")

    def test_css_has_form_styles(self):
        """Test that CSS has form/input styling."""
        has_form_styles = (
            "input" in self.css_content or
            "form" in self.css_content or
            ".input" in self.css_content
        )
        self.assertTrue(has_form_styles, "Form/input styles not found in CSS")

    def test_css_has_responsive_design(self):
        """Test that CSS includes responsive design."""
        has_responsive = (
            "@media" in self.css_content or
            "responsive" in self.css_content.lower() or
            "max-width" in self.css_content or
            "flex" in self.css_content
        )
        self.assertTrue(has_responsive, "Responsive design not found in CSS")


class TestDashboardJS(unittest.TestCase):
    """Test that dashboard.js has required functions."""

    @classmethod
    def setUpClass(cls):
        """Load the dashboard JavaScript file."""
        js_path = Path(__file__).parent.parent / "api" / "web" / "dashboard" / "dashboard.js"
        if not js_path.exists():
            raise FileNotFoundError(f"Dashboard JS not found at {js_path}")
        cls.js_content = js_path.read_text(encoding="utf-8")

    def test_js_file_exists(self):
        """Test that dashboard.js exists."""
        js_path = Path(__file__).parent.parent / "api" / "web" / "dashboard" / "dashboard.js"
        self.assertTrue(js_path.exists(), f"dashboard.js not found at {js_path}")

    def test_js_has_fetch_wrapper(self):
        """Test that JS has API fetch wrapper functions."""
        has_fetch = (
            "fetch" in self.js_content or
            "axios" in self.js_content or
            "http" in self.js_content
        )
        self.assertTrue(has_fetch, "API fetch functionality not found in JS")

    def test_js_has_table_rendering(self):
        """Test that JS has table rendering functions."""
        has_table_render = (
            "table" in self.js_content or
            "render" in self.js_content or
            "innerHTML" in self.js_content or
            "createElement" in self.js_content
        )
        self.assertTrue(has_table_render, "Table rendering functionality not found in JS")

    def test_js_has_user_recommendations_function(self):
        """Test that JS has function for user recommendations."""
        has_user_func = (
            "user" in self.js_content.lower() and
            ("recommend" in self.js_content.lower() or "fetch" in self.js_content.lower())
        )
        self.assertTrue(has_user_func, "User recommendations function not found in JS")

    def test_js_has_trending_function(self):
        """Test that JS has function for trending products."""
        has_trending = (
            "trending" in self.js_content.lower() or
            "popular" in self.js_content.lower()
        )
        self.assertTrue(has_trending, "Trending products function not found in JS")

    def test_js_has_similar_items_function(self):
        """Test that JS has function for similar items."""
        has_similar = (
            "similar" in self.js_content.lower() or
            "related" in self.js_content.lower()
        )
        self.assertTrue(has_similar, "Similar items function not found in JS")

    def test_js_has_model_comparison_function(self):
        """Test that JS has function for model comparison."""
        has_comparison = (
            "comparison" in self.js_content.lower() or
            "evaluate" in self.js_content.lower() or
            "metric" in self.js_content.lower()
        )
        self.assertTrue(has_comparison, "Model comparison function not found in JS")

    def test_js_handles_api_endpoints(self):
        """Test that JS references the API endpoints."""
        # Check for endpoint references
        has_endpoints = (
            "/recommendations" in self.js_content or
            "/evaluation" in self.js_content or
            "/interactions" in self.js_content
        )
        self.assertTrue(has_endpoints, "API endpoint references not found in JS")


class TestDashboardIntegration(unittest.TestCase):
    """Integration tests for dashboard components."""

    def test_all_dashboard_files_exist(self):
        """Test that all dashboard files exist."""
        base_path = Path(__file__).parent.parent / "api" / "web" / "dashboard"
        
        html_path = base_path / "index.html"
        css_path = base_path / "dashboard.css"
        js_path = base_path / "dashboard.js"
        
        self.assertTrue(html_path.exists(), f"index.html not found at {html_path}")
        self.assertTrue(css_path.exists(), f"dashboard.css not found at {css_path}")
        self.assertTrue(js_path.exists(), f"dashboard.js not found at {js_path}")

    def test_html_links_css(self):
        """Test that HTML links to dashboard.css."""
        html_path = Path(__file__).parent.parent / "api" / "web" / "dashboard" / "index.html"
        html_content = html_path.read_text(encoding="utf-8")
        
        self.assertIn("dashboard.css", html_content,
                      "HTML does not link to dashboard.css")

    def test_html_links_js(self):
        """Test that HTML links to dashboard.js."""
        html_path = Path(__file__).parent.parent / "api" / "web" / "dashboard" / "index.html"
        html_content = html_path.read_text(encoding="utf-8")
        
        self.assertIn("dashboard.js", html_content,
                      "HTML does not link to dashboard.js")


if __name__ == "__main__":
    unittest.main()
