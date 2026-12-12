"""Unit tests for dashboard CSS styling."""
import os
import re
import unittest


class TestDashboardCSS(unittest.TestCase):
    """Test dashboard CSS file exists and has required styles."""

    def setUp(self):
        """Set up test fixtures."""
        self.css_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'api', 'web', 'dashboard', 'dashboard.css'
        )

    def test_css_file_exists(self):
        """Test that dashboard.css file exists."""
        self.assertTrue(
            os.path.exists(self.css_path),
            f"dashboard.css not found at {self.css_path}"
        )

    def test_css_has_required_variables(self):
        """Test CSS defines required color variables."""
        with open(self.css_path, 'r') as f:
            content = f.read()
        
        required_vars = [
            '--color-bg-page',
            '--color-bg-card',
            '--color-text-main',
            '--color-text-secondary',
            '--color-border-decorative',
            '--color-border-field',
            '--color-button-bg',
            '--color-button-bg-hover',
            '--color-button-text',
            '--color-accent',
            '--color-success-bg',
            '--color-success-text',
            '--color-error-bg',
            '--color-error-text',
            '--color-table-header',
        ]
        
        for var in required_vars:
            self.assertIn(var, content, f"Missing CSS variable: {var}")

    def test_css_has_correct_colors(self):
        """Test CSS uses correct color values from design brief."""
        with open(self.css_path, 'r') as f:
            content = f.read()
        
        # Check page background
        self.assertIn('--color-bg-page: #F5F7FA', content)
        
        # Check card background
        self.assertIn('--color-bg-card: #FFFFFF', content)
        
        # Check main text
        self.assertIn('--color-text-main: #172033', content)
        
        # Check secondary text
        self.assertIn('--color-text-secondary: #566074', content)
        
        # Check decorative border
        self.assertIn('--color-border-decorative: #D9DEE7', content)
        
        # Check field border
        self.assertIn('--color-border-field: #7B8496', content)
        
        # Check button colors
        self.assertIn('--color-button-bg: #1F4FD8', content)
        self.assertIn('--color-button-bg-hover: #183EAD', content)
        self.assertIn('--color-button-text: #FFFFFF', content)
        
        # Check accent
        self.assertIn('--color-accent: #E8EEFC', content)
        
        # Check success colors
        self.assertIn('--color-success-text: #146C43', content)
        self.assertIn('--color-success-bg: #E7F4EC', content)
        
        # Check error colors
        self.assertIn('--color-error-text: #B42318', content)
        self.assertIn('--color-error-bg: #FDECEA', content)

    def test_css_has_typography_styles(self):
        """Test CSS has typography styles for headings and body."""
        with open(self.css_path, 'r') as f:
            content = f.read()
        
        # Check for heading styles
        self.assertIn('h1 {', content)
        self.assertIn('h2 {', content)
        
        # Check for body styles
        self.assertIn('body {', content)
        
        # Check for font-family with Inter
        self.assertIn('font-family: Inter', content)
        self.assertIn('system-ui, sans-serif', content)

    def test_css_has_card_styles(self):
        """Test CSS has card styles with correct properties."""
        with open(self.css_path, 'r') as f:
            content = f.read()
        
        # Check for card class
        self.assertIn('.card {', content)
        
        # Check card border radius
        self.assertIn('border-radius: 12px', content)
        
        # Check card border
        self.assertIn('border: 1px solid var(--color-border-decorative)', content)
        
        # Check card shadow
        self.assertIn('box-shadow: 0 1px 3px rgba(23, 32, 51, 0.08)', content)

    def test_css_has_button_styles(self):
        """Test CSS has button styles."""
        with open(self.css_path, 'r') as f:
            content = f.read()
        
        # Check for button classes
        self.assertIn('.btn {', content)
        self.assertIn('.btn-primary {', content)
        self.assertIn('.btn-secondary {', content)
        
        # Check button height
        self.assertIn('height: 44px', content)
        
        # Check button border radius
        self.assertIn('border-radius: 8px', content)

    def test_css_has_table_styles(self):
        """Test CSS has table styles."""
        with open(self.css_path, 'r') as f:
            content = f.read()
        
        # Check for table class
        self.assertIn('.table {', content)
        
        # Check table header background
        self.assertIn('--color-table-header: #F5F7FA', content)
        
        # Check table cell padding
        self.assertIn('padding: var(--space-12)', content)

    def test_css_has_message_styles(self):
        """Test CSS has message styles for success, error, info."""
        with open(self.css_path, 'r') as f:
            content = f.read()
        
        # Check for message classes
        self.assertIn('.message {', content)
        self.assertIn('.message-success {', content)
        self.assertIn('.message-error {', content)
        self.assertIn('.message-info {', content)
        
        # Check message border radius
        self.assertIn('border-radius: 8px', content)

    def test_css_has_loading_spinner(self):
        """Test CSS has loading spinner styles."""
        with open(self.css_path, 'r') as f:
            content = f.read()
        
        # Check for spinner class
        self.assertIn('.loading-spinner {', content)
        
        # Check for animation
        self.assertIn('@keyframes spin {', content)

    def test_css_has_responsive_styles(self):
        """Test CSS has responsive media queries."""
        with open(self.css_path, 'r') as f:
            content = f.read()
        
        # Check for mobile media query
        self.assertIn('@media (max-width: 768px)', content)

    def test_css_has_spacing_variables(self):
        """Test CSS defines spacing scale variables."""
        with open(self.css_path, 'r') as f:
            content = f.read()
        
        # Check for spacing variables
        self.assertIn('--space-4:', content)
        self.assertIn('--space-8:', content)
        self.assertIn('--space-12:', content)
        self.assertIn('--space-16:', content)
        self.assertIn('--space-24:', content)
        self.assertIn('--space-32:', content)
        self.assertIn('--space-48:', content)

    def test_css_has_container_max_width(self):
        """Test CSS has container with max-width."""
        with open(self.css_path, 'r') as f:
            content = f.read()
        
        # Check for container class with max-width
        self.assertIn('.container {', content)
        self.assertIn('max-width: 1120px', content)

    def test_css_has_grid_styles(self):
        """Test CSS has grid styles for layout."""
        with open(self.css_path, 'r') as f:
            content = f.read()
        
        # Check for grid class
        self.assertIn('.grid {', content)
        self.assertIn('.grid-2-col {', content)

    def test_css_has_focus_styles(self):
        """Test CSS has focus styles for accessibility."""
        with open(self.css_path, 'r') as f:
            content = f.read()
        
        # Check for focus outline
        self.assertIn('outline: 3px solid var(--color-button-bg)', content)
        self.assertIn('outline-offset: 2px', content)


if __name__ == '__main__':
    unittest.main()
