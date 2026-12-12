import pytest
import sqlite3
import tempfile
import os
from datetime import datetime, timedelta

from api.database import DatabaseLayer, get_database_layer


@pytest.fixture
def temp_db():
    """Create a temporary database for testing."""
    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)
    
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    
    # Create tables
    conn.execute("""
        CREATE TABLE IF NOT EXISTS events (
            timestamp_ms INTEGER,
            visitorid INTEGER,
            itemid INTEGER,
            event_type TEXT,
            transactionid TEXT
        )
    """)
    
    conn.execute("""
        CREATE TABLE IF NOT EXISTS item_property_history (
            timestamp_ms INTEGER,
            itemid INTEGER,
            property TEXT,
            value TEXT
        )
    """)
    
    conn.execute("""
        CREATE TABLE IF NOT EXISTS category_tree (
            categoryid INTEGER,
            parentid INTEGER
        )
    """)
    
    conn.execute("""
        CREATE TABLE IF NOT EXISTS id_mappings (
            entity_type TEXT,
            original_id INTEGER,
            encoded_id INTEGER
        )
    """)
    
    conn.execute("""
        CREATE TABLE IF NOT EXISTS evaluation_results (
            model_name TEXT,
            metric TEXT,
            k INTEGER,
            value REAL,
            dataset_split TEXT
        )
    """)
    
    conn.execute("""
        CREATE TABLE IF NOT EXISTS model_artifacts (
            name TEXT,
            path TEXT,
            trained_at TEXT
        )
    """)
    
    conn.commit()
    conn.close()
    
    yield db_path
    
    # Cleanup
    if os.path.exists(db_path):
        os.unlink(db_path)


@pytest.fixture
def db_layer(temp_db):
    """Create DatabaseLayer instance with temporary database."""
    return DatabaseLayer(temp_db)


class TestDatabaseLayer:
    """Tests for DatabaseLayer class."""
    
    def test_get_trending_empty_events(self, db_layer):
        """Test trending with no events."""
        result = db_layer.get_trending(limit=10, days=7)
        assert result == []
    
    def test_get_trending_with_events(self, db_layer):
        """Test trending with events."""
        # Insert test events
        now = int(datetime.now().timestamp() * 1000)
        events = [
            (now - 1000, 1, 100, 'view', None),
            (now - 2000, 1, 100, 'addtocart', None),
            (now - 3000, 2, 101, 'view', None),
            (now - 4000, 2, 101, 'transaction', None),
        ]
        
        conn = sqlite3.connect(db_layer.db_path)
        conn.executemany(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
            events
        )
        conn.commit()
        conn.close()
        
        # Insert item properties with category
        conn = sqlite3.connect(db_layer.db_path)
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now, 100, 'categoryid', '10')
        )
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now, 101, 'categoryid', '11')
        )
        conn.commit()
        conn.close()
        
        result = db_layer.get_trending(limit=10, days=7)
        
        assert len(result) > 0
        assert 'item_id' in result[0]
        assert 'score' in result[0]
        assert 'category_id' in result[0]
    
    def test_get_user_recommendations_new_user(self, db_layer):
        """Test recommendations for new user."""
        result = db_layer.get_user_recommendations(user_id=99999, model='hybrid', k=10)
        # Should return trending items for new user
        assert isinstance(result, list)
    
    def test_get_user_recommendations_existing_user(self, db_layer):
        """Test recommendations for existing user."""
        now = int(datetime.now().timestamp() * 1000)
        
        # Insert user mapping
        conn = sqlite3.connect(db_layer.db_path)
        conn.execute(
            "INSERT INTO id_mappings VALUES (?, ?, ?)",
            ('user', 1, 0)
        )
        conn.execute(
            "INSERT INTO id_mappings VALUES (?, ?, ?)",
            ('item', 100, 0)
        )
        conn.commit()
        conn.close()
        
        # Insert user events
        events = [
            (now - 1000, 1, 100, 'view', None),
            (now - 2000, 1, 100, 'addtocart', None),
        ]
        
        conn = sqlite3.connect(db_layer.db_path)
        conn.executemany(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
            events
        )
        conn.commit()
        conn.close()
        
        # Insert item properties
        conn = sqlite3.connect(db_layer.db_path)
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now, 100, 'categoryid', '10')
        )
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now, 100, 'available', '1')
        )
        conn.commit()
        conn.close()
        
        result = db_layer.get_user_recommendations(user_id=1, model='hybrid', k=10)
        
        assert isinstance(result, list)
    
    def test_get_similar_items(self, db_layer):
        """Test getting similar items."""
        now = int(datetime.now().timestamp() * 1000)
        
        # Insert item with category
        conn = sqlite3.connect(db_layer.db_path)
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now, 100, 'categoryid', '10')
        )
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now, 101, 'categoryid', '10')
        )
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now, 100, 'available', '1')
        )
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now, 101, 'available', '1')
        )
        conn.commit()
        conn.close()
        
        result = db_layer.get_similar_items(item_id=100, k=10)
        
        assert isinstance(result, list)
        if len(result) > 0:
            assert 'item_id' in result[0]
            assert 'score' in result[0]
            assert 'category_id' in result[0]
    
    def test_get_evaluation_results(self, db_layer):
        """Test getting evaluation results."""
        now = datetime.now().isoformat()
        
        conn = sqlite3.connect(db_layer.db_path)
        conn.execute(
            "INSERT INTO evaluation_results VALUES (?, ?, ?, ?, ?)",
            ('popularity', 'ndcg', 10, 0.75, 'test')
        )
        conn.commit()
        conn.close()
        
        result = db_layer.get_evaluation_results()
        
        assert len(result) == 1
        assert result[0]['model'] == 'popularity'
        assert result[0]['metric'] == 'ndcg'
        assert result[0]['value'] == 0.75
    
    def test_save_interaction(self, db_layer):
        """Test saving an interaction."""
        now = int(datetime.now().timestamp() * 1000)
        
        result = db_layer.save_interaction(
            visitorid=1,
            itemid=100,
            event='view',
            timestamp_ms=now
        )
        
        assert result['success'] is True
        assert result['visitorid'] == 1
        assert result['itemid'] == 100
        assert result['event'] == 'view'
        
        # Verify in database
        conn = sqlite3.connect(db_layer.db_path)
        cursor = conn.execute(
            "SELECT * FROM events WHERE visitorid = ? AND itemid = ?",
            (1, 100)
        )
        row = cursor.fetchone()
        assert row is not None
        conn.close()
    
    def test_save_interaction_idempotent(self, db_layer):
        """Test that saving same interaction twice doesn't duplicate."""
        now = int(datetime.now().timestamp() * 1000)
        
        # Save first time
        result1 = db_layer.save_interaction(
            visitorid=1,
            itemid=100,
            event='view',
            timestamp_ms=now
        )
        
        # Save second time with same timestamp
        result2 = db_layer.save_interaction(
            visitorid=1,
            itemid=100,
            event='view',
            timestamp_ms=now
        )
        
        # Both should succeed
        assert result1['success'] is True
        assert result2['success'] is True
        
        # Verify only one record in database
        conn = sqlite3.connect(db_layer.db_path)
        cursor = conn.execute(
            "SELECT COUNT(*) FROM events WHERE visitorid = ? AND itemid = ? AND timestamp_ms = ?",
            (1, 100, now)
        )
        count = cursor.fetchone()[0]
        assert count == 1
        conn.close()
    
    def test_get_latest_availability(self, db_layer):
        """Test getting latest availability."""
        now = int(datetime.now().timestamp() * 1000)
        
        # Insert item properties with availability
        conn = sqlite3.connect(db_layer.db_path)
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now - 2000, 100, 'available', '0')
        )
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now, 100, 'available', '1')
        )
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now, 101, 'available', '1')
        )
        conn.commit()
        conn.close()
        
        result = db_layer.get_latest_availability()
        
        assert 100 in result
        assert result[100] == 1  # Latest value
        assert 101 in result
        assert result[101] == 1
    
    def test_get_latest_availability_specific_items(self, db_layer):
        """Test getting availability for specific items."""
        now = int(datetime.now().timestamp() * 1000)
        
        # Insert item properties
        conn = sqlite3.connect(db_layer.db_path)
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now, 100, 'available', '1')
        )
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now, 101, 'available', '0')
        )
        conn.commit()
        conn.close()
        
        result = db_layer.get_latest_availability(item_ids=[100, 101])
        
        assert 100 in result
        assert result[100] == 1
        assert 101 in result
        assert result[101] == 0
    
    def test_get_item_category(self, db_layer):
        """Test getting item category."""
        now = int(datetime.now().timestamp() * 1000)
        
        conn = sqlite3.connect(db_layer.db_path)
        conn.execute(
            "INSERT INTO item_property_history VALUES (?, ?, ?, ?)",
            (now, 100, 'categoryid', '42')
        )
        conn.commit()
        conn.close()
        
        result = db_layer.get_item_category(item_id=100)
        
        assert result == 42
    
    def test_get_item_category_not_found(self, db_layer):
        """Test getting category for non-existent item."""
        result = db_layer.get_item_category(item_id=99999)
        assert result is None
    
    def test_trending_uses_max_timestamp(self, db_layer):
        """Test that trending uses max event timestamp, not current time."""
        # Insert events with old timestamp
        old_timestamp = int(datetime.now().timestamp() * 1000) - (10 * 24 * 60 * 60 * 1000)
        
        conn = sqlite3.connect(db_layer.db_path)
        conn.execute(
            "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
            (old_timestamp, 1, 100, 'view', None)
        )
        conn.commit()
        conn.close()
        
        # Get trending with 7 days window
        result = db_layer.get_trending(limit=10, days=7)
        
        # Should not include the old event since it's outside 7 days from max timestamp
        # (max timestamp is the old one, so 7 days before that would be even older)
        # Actually, with only one event, it should be included
        assert len(result) == 1
        assert result[0]['item_id'] == 100


class TestDatabaseLayerSingleton:
    """Tests for singleton pattern."""
    
    def test_get_database_layer_returns_instance(self):
        """Test that get_database_layer returns DatabaseLayer instance."""
        # This test requires a valid config with database path
        # We'll skip if config not available
        try:
            layer = get_database_layer()
            assert isinstance(layer, DatabaseLayer)
        except Exception:
            pytest.skip("Config not available for singleton test")
