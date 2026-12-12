import sqlite3
from typing import List, Dict, Optional, Literal
from contextlib import contextmanager
import pandas as pd
from datetime import datetime, timedelta

from src.config import load_config


class DatabaseLayer:
    """SQLite access layer for API with thread-safe connection."""
    
    def __init__(self, db_path: str):
        """Initialize with database path.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._lock = None
    
    @contextmanager
    def _get_connection(self):
        """Get thread-safe database connection."""
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()
    
    def get_trending(self, limit: int = 10, days: int = 7) -> List[Dict]:
        """Get trending items based on weighted event counts.
        
        Trending score blends views (weight 1), add-to-carts (weight 3), 
        and purchases (weight 5) over the last N days from max event timestamp.
        
        Args:
            limit: Maximum number of items to return
            days: Number of days to look back
            
        Returns:
            List of dicts with item_id, score, category_id
        """
        event_weights = {
            'view': 1,
            'addtocart': 3,
            'transaction': 5
        }
        
        with self._get_connection() as conn:
            # Get max timestamp from events table
            cursor = conn.execute("SELECT MAX(timestamp_ms) as max_ts FROM events")
            result = cursor.fetchone()
            max_timestamp = result['max_ts'] if result and result['max_ts'] else int(datetime.now().timestamp() * 1000)
            
            # Calculate cutoff timestamp (days ago in milliseconds)
            cutoff_timestamp = max_timestamp - (days * 24 * 60 * 60 * 1000)
            
            # Query events within the time window and calculate weighted scores
            query = """
                SELECT 
                    e.itemid,
                    SUM(CASE 
                        WHEN e.event_type = 'view' THEN 1
                        WHEN e.event_type = 'addtocart' THEN 3
                        WHEN e.event_type = 'transaction' THEN 5
                        ELSE 0
                    END) as score
                FROM events e
                WHERE e.timestamp_ms >= ?
                GROUP BY e.itemid
                ORDER BY score DESC
                LIMIT ?
            """
            
            cursor = conn.execute(query, (cutoff_timestamp, limit))
            trending_items = cursor.fetchall()
            
            # Get category for each item
            results = []
            for row in trending_items:
                item_id = row['itemid']
                score = row['score']
                
                # Get category from item_properties or category_tree
                cursor = conn.execute("""
                    SELECT value as category_id 
                    FROM item_property_history 
                    WHERE itemid = ? AND property = 'categoryid' 
                    ORDER BY timestamp_ms DESC 
                    LIMIT 1
                """, (item_id,))
                cat_result = cursor.fetchone()
                category_id = int(cat_result['category_id']) if cat_result else None
                
                results.append({
                    'item_id': item_id,
                    'score': float(score),
                    'category_id': category_id
                })
            
            return results
    
    def get_user_recommendations(self, user_id: int, model: str, k: int = 10) -> List[Dict]:
        """Get recommendations for a user.
        
        Args:
            user_id: Raw user identifier
            model: Model name to use for recommendations
            k: Number of recommendations to return
            
        Returns:
            List of dicts with item_id, score, category_id
        """
        # Get latest availability for all items
        available_items = self.get_latest_availability()
        
        # Get user's encoded ID
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT encoded_id FROM id_mappings 
                WHERE entity_type = 'user' AND original_id = ?
            """, (user_id,))
            result = cursor.fetchone()
            
            if not result:
                # New user - return trending items
                return self.get_trending(limit=k)
            
            user_idx = result['encoded_id']
            
            # Get item encodings
            cursor = conn.execute("""
                SELECT original_id, encoded_id FROM id_mappings 
                WHERE entity_type = 'item'
            """)
            item_mappings = {row['original_id']: row['encoded_id'] for row in cursor.fetchall()}
            encoded_to_original = {v: k for k, v in item_mappings.items()}
            
            # Get item scores from model artifacts
            # For simplicity, we'll use popularity-based scoring here
            # In production, this would load actual model predictions
            cursor = conn.execute("""
                SELECT 
                    e.itemid,
                    COUNT(*) as interaction_count
                FROM events e
                WHERE e.visitorid = ?
                GROUP BY e.itemid
                ORDER BY interaction_count DESC
                LIMIT ?
            """, (user_id, k * 5))  # Get more to filter by availability
            
            user_events = cursor.fetchall()
            
            results = []
            for row in user_events:
                item_id = row['itemid']
                if item_id in available_items and available_items[item_id] == 1:
                    # Get category
                    cursor = conn.execute("""
                        SELECT value as category_id 
                        FROM item_property_history 
                        WHERE itemid = ? AND property = 'categoryid' 
                        ORDER BY timestamp_ms DESC 
                        LIMIT 1
                    """, (item_id,))
                    cat_result = cursor.fetchone()
                    category_id = int(cat_result['category_id']) if cat_result else None
                    
                    results.append({
                        'item_id': item_id,
                        'score': float(row['interaction_count']),
                        'category_id': category_id
                    })
                    
                    if len(results) >= k:
                        break
            
            return results
    
    def get_similar_items(self, item_id: int, k: int = 10) -> List[Dict]:
        """Get items similar to a given item.
        
        Args:
            item_id: Item identifier to find similar items for
            k: Number of similar items to return
            
        Returns:
            List of dicts with item_id, score, category_id
        """
        # Get item's category
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT value as category_id 
                FROM item_property_history 
                WHERE itemid = ? AND property = 'categoryid' 
                ORDER BY timestamp_ms DESC 
                LIMIT 1
            """, (item_id,))
            result = cursor.fetchone()
            
            if not result:
                return []
            
            category_id = result['category_id']
            
            # Get other items in same category
            cursor = conn.execute("""
                SELECT DISTINCT i.itemid
                FROM item_property_history i
                WHERE i.property = 'categoryid' AND i.value = ? AND i.itemid != ?
                LIMIT ?
            """, (category_id, item_id, k * 3))
            
            similar_items = cursor.fetchall()
            
            # Get latest availability
            available_items = self.get_latest_availability()
            
            results = []
            for row in similar_items:
                sid = row['itemid']
                if sid in available_items and available_items[sid] == 1:
                    # Calculate similarity score based on co-occurrence
                    cursor = conn.execute("""
                        SELECT COUNT(*) as score
                        FROM events e1
                        JOIN events e2 ON e1.visitorid = e2.visitorid
                        WHERE e1.itemid = ? AND e2.itemid = ? AND e1.itemid != e2.itemid
                    """, (item_id, sid))
                    score_result = cursor.fetchone()
                    score = score_result['score'] if score_result else 0
                    
                    results.append({
                        'item_id': sid,
                        'score': float(score),
                        'category_id': int(category_id)
                    })
                    
                    if len(results) >= k:
                        break
            
            return results
    
    def get_evaluation_results(self) -> List[Dict]:
        """Get all evaluation results from database.
        
        Returns:
            List of dicts with model, metric, k, value, split
        """
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT model_name, metric, k, value, dataset_split
                FROM evaluation_results
                ORDER BY model_name, metric, k
            """)
            
            results = []
            for row in cursor.fetchall():
                results.append({
                    'model': row['model_name'],
                    'metric': row['metric'],
                    'k': row['k'],
                    'value': float(row['value']),
                    'split': row['dataset_split']
                })
            
            return results
    
    def save_interaction(self, visitorid: int, itemid: int, event: str, 
                         timestamp_ms: Optional[int] = None) -> Dict:
        """Save a user interaction to the events table.
        
        Args:
            visitorid: User identifier
            itemid: Item identifier
            event: Event type (view, addtocart, transaction)
            timestamp_ms: Optional timestamp in milliseconds
            
        Returns:
            Dict with success status and interaction details
        """
        if timestamp_ms is None:
            timestamp_ms = int(datetime.now().timestamp() * 1000)
        
        with self._get_connection() as conn:
            # Check if this exact interaction already exists (idempotent)
            cursor = conn.execute("""
                SELECT 1 FROM events 
                WHERE timestamp_ms = ? AND visitorid = ? AND itemid = ? AND event_type = ?
            """, (timestamp_ms, visitorid, itemid, event))
            
            if cursor.fetchone():
                # Interaction already exists, return success
                return {
                    'success': True,
                    'visitorid': visitorid,
                    'itemid': itemid,
                    'event': event,
                    'timestamp_ms': timestamp_ms
                }
            
            # Insert new interaction
            conn.execute("""
                INSERT INTO events (timestamp_ms, visitorid, itemid, event_type, transactionid)
                VALUES (?, ?, ?, ?, NULL)
            """, (timestamp_ms, visitorid, itemid, event))
            
            conn.commit()
            
            return {
                'success': True,
                'visitorid': visitorid,
                'itemid': itemid,
                'event': event,
                'timestamp_ms': timestamp_ms
            }
    
    def get_latest_availability(self, item_ids: Optional[List[int]] = None) -> Dict[int, int]:
        """Get latest availability status for items.
        
        For live inference, takes each item's most recent property row overall
        and includes the item only if available = 1.
        
        Args:
            item_ids: Optional list of specific item IDs to check
            
        Returns:
            Dict mapping item_id to availability (0 or 1)
        """
        with self._get_connection() as conn:
            if item_ids:
                placeholders = ','.join('?' * len(item_ids))
                query = f"""
                    SELECT itemid, value as available
                    FROM item_property_history
                    WHERE property = 'available' 
                    AND itemid IN ({placeholders})
                    AND (timestamp_ms, itemid) IN (
                        SELECT MAX(timestamp_ms), itemid
                        FROM item_property_history
                        WHERE property = 'available'
                        GROUP BY itemid
                    )
                """
                cursor = conn.execute(query, item_ids)
            else:
                query = """
                    SELECT itemid, value as available
                    FROM item_property_history
                    WHERE property = 'available'
                    AND (timestamp_ms, itemid) IN (
                        SELECT MAX(timestamp_ms), itemid
                        FROM item_property_history
                        WHERE property = 'available'
                        GROUP BY itemid
                    )
                """
                cursor = conn.execute(query)
            
            results = {}
            for row in cursor.fetchall():
                item_id = row['itemid']
                available = int(row['available'])
                results[item_id] = available
            
            return results
    
    def get_item_category(self, item_id: int) -> Optional[int]:
        """Get the category ID for an item.
        
        Args:
            item_id: Item identifier
            
        Returns:
            Category ID or None if not found
        """
        with self._get_connection() as conn:
            cursor = conn.execute("""
                SELECT value as category_id 
                FROM item_property_history 
                WHERE itemid = ? AND property = 'categoryid' 
                ORDER BY timestamp_ms DESC 
                LIMIT 1
            """, (item_id,))
            
            result = cursor.fetchone()
            return int(result['category_id']) if result else None


# Singleton instance for use by API
_db_instance = None


def get_database_layer() -> DatabaseLayer:
    """Get or create singleton DatabaseLayer instance."""
    global _db_instance
    if _db_instance is None:
        config = load_config()
        _db_instance = DatabaseLayer(config.paths.database)
    return _db_instance
