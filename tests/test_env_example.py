import os
import unittest


class TestEnvExample(unittest.TestCase):
    def setUp(self):
        self.env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env.example')
    
    def test_env_example_file_exists(self):
        """Test that .env.example exists"""
        self.assertTrue(os.path.exists(self.env_path), f".env.example not found at {self.env_path}")
    
    def test_env_example_has_admin_key(self):
        """Test that .env.example contains ADMIN_KEY"""
        with open(self.env_path, 'r') as f:
            content = f.read()
        
        self.assertIn('ADMIN_KEY=', content, ".env.example missing ADMIN_KEY")
    
    def test_env_example_no_actual_secret(self):
        """Test that .env.example uses placeholder value, not actual secret"""
        with open(self.env_path, 'r') as f:
            content = f.read()
        
        # Should contain placeholder, not actual secret
        self.assertIn('your-secret-key-here', content, 
                      ".env.example should use placeholder 'your-secret-key-here'")


if __name__ == '__main__':
    unittest.main()
