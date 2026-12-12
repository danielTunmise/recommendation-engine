"""
Exploration module for generating data reports and visualizations.
"""

import os
from typing import Optional
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt


def generate_report(
    events_df: pd.DataFrame,
    items_df: pd.DataFrame,
    cats_df: pd.DataFrame,
    output_dir: str
) -> None:
    """
    Generate a markdown report with data exploration statistics and save charts as PNG.
    
    Args:
        events_df: DataFrame with columns [timestamp, visitorid, event, itemid, transactionid]
        items_df: DataFrame with item properties
        cats_df: DataFrame with category tree (categoryid, parentid)
        output_dir: Directory to save the report and charts
    
    Returns:
        None
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Calculate statistics
    total_events = len(events_df)
    total_items = items_df['itemid'].nunique() if items_df is not None and len(items_df) > 0 and 'itemid' in items_df.columns else 0
    total_categories = len(cats_df) if cats_df is not None and len(cats_df) > 0 else 0
    
    # Event type distribution
    event_counts = events_df['event'].value_counts() if 'event' in events_df.columns else pd.Series()
    
    # User activity stats
    user_activity = events_df['visitorid'].value_counts() if 'visitorid' in events_df.columns else pd.Series()
    avg_events_per_user = user_activity.mean() if len(user_activity) > 0 else 0
    max_events_per_user = user_activity.max() if len(user_activity) > 0 else 0
    min_events_per_user = user_activity.min() if len(user_activity) > 0 else 0
    
    # Item activity stats
    item_activity = events_df['itemid'].value_counts() if 'itemid' in events_df.columns else pd.Series()
    avg_events_per_item = item_activity.mean() if len(item_activity) > 0 else 0
    max_events_per_item = item_activity.max() if len(item_activity) > 0 else 0
    min_events_per_item = item_activity.min() if len(item_activity) > 0 else 0
    
    # Date range
    if 'timestamp' in events_df.columns:
        min_timestamp = events_df['timestamp'].min()
        max_timestamp = events_df['timestamp'].max()
        date_range_str = f"{min_timestamp} to {max_timestamp}"
    else:
        date_range_str = "N/A"
        min_timestamp = None
        max_timestamp = None
    
    # Sparsity calculation
    if len(user_activity) > 0 and len(item_activity) > 0:
        n_users = len(user_activity)
        n_items = len(item_activity)
        n_interactions = len(events_df)
        sparsity = 1.0 - (n_interactions / (n_users * n_items)) if (n_users * n_items) > 0 else 1.0
    else:
        sparsity = 1.0
    
    # Missing values
    missing_values = events_df.isnull().sum() if len(events_df) > 0 else pd.Series()
    
    # Generate markdown report
    report_lines = [
        "# Data Exploration Report",
        "",
        "## Overview",
        "",
        f"- **Total Events:** {total_events}",
        f"- **Total Items:** {total_items}",
        f"- **Total Categories:** {total_categories}",
        "",
        "## Event Type Distribution",
        "",
    ]
    
    if len(event_counts) > 0:
        report_lines.append("| Event Type | Count | Percentage |")
        report_lines.append("|------------|-------|------------|")
        for event_type, count in event_counts.items():
            percentage = (count / total_events * 100) if total_events > 0 else 0
            report_lines.append(f"| {event_type} | {count} | {percentage:.2f}% |")
    else:
        report_lines.append("No event data available.")
    
    report_lines.extend([
        "",
        "## User Activity Statistics",
        "",
        f"- **Number of Unique Users:** {len(user_activity)}",
        f"- **Average Events per User:** {avg_events_per_user:.2f}",
        f"- **Max Events per User:** {max_events_per_user}",
        f"- **Min Events per User:** {min_events_per_user}",
        "",
        "## Item Activity Statistics",
        "",
        f"- **Number of Unique Items:** {len(item_activity)}",
        f"- **Average Events per Item:** {avg_events_per_item:.2f}",
        f"- **Max Events per Item:** {max_events_per_item}",
        f"- **Min Events per Item:** {min_events_per_item}",
        "",
        "## Date Range",
        "",
        f"- **Range:** {date_range_str}",
        "",
        "## Sparsity",
        "",
        f"- **Sparsity:** {sparsity:.4f} ({sparsity*100:.2f}%)",
        "",
        "## Missing Values",
        "",
    ])
    
    if len(missing_values) > 0:
        report_lines.append("| Column | Missing Count |")
        report_lines.append("|--------|---------------|")
        for col, count in missing_values.items():
            report_lines.append(f"| {col} | {count} |")
    else:
        report_lines.append("No missing values.")
    
    # Write markdown report
    report_path = os.path.join(output_dir, 'exploration_report.md')
    with open(report_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    # Generate and save charts
    # Chart 1: Event Type Distribution
    if len(event_counts) > 0:
        plt.figure(figsize=(10, 6))
        event_counts.plot(kind='bar', color='steelblue')
        plt.title('Event Type Distribution')
        plt.xlabel('Event Type')
        plt.ylabel('Count')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'event_distribution.png'), dpi=100)
        plt.close()
    
    # Chart 2: User Activity Distribution
    if len(user_activity) > 0:
        plt.figure(figsize=(10, 6))
        plt.hist(user_activity.values, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        plt.title('User Activity Distribution')
        plt.xlabel('Number of Events')
        plt.ylabel('Number of Users')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'user_activity.png'), dpi=100)
        plt.close()
    
    # Chart 3: Item Activity Distribution
    if len(item_activity) > 0:
        plt.figure(figsize=(10, 6))
        plt.hist(item_activity.values, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
        plt.title('Item Activity Distribution')
        plt.xlabel('Number of Events')
        plt.ylabel('Number of Items')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'item_activity.png'), dpi=100)
        plt.close()
    
    # Chart 4: Events Over Time (if timestamp available)
    if min_timestamp is not None and max_timestamp is not None and 'timestamp' in events_df.columns:
        plt.figure(figsize=(12, 6))
        events_df['timestamp'].value_counts().sort_index().plot(kind='line', color='steelblue')
        plt.title('Events Over Time')
        plt.xlabel('Timestamp')
        plt.ylabel('Number of Events')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'events_over_time.png'), dpi=100)
        plt.close()


# For testing
if __name__ == "__main__":
    # Create sample data for testing
    events_sample = pd.DataFrame({
        'timestamp': pd.date_range('2023-01-01', periods=100, freq='h'),
        'visitorid': np.random.randint(1, 100, 100),
        'event': np.random.choice(['view', 'addtocart', 'transaction'], 100),
        'itemid': np.random.randint(1, 50, 100),
        'transactionid': [None] * 90 + ['T1', 'T2', 'T3', 'T4', 'T5']
    })
    
    items_sample = pd.DataFrame({
        'itemid': range(1, 51),
        'categoryid': np.random.randint(1, 10, 50)
    })
    
    cats_sample = pd.DataFrame({
        'categoryid': range(1, 11),
        'parentid': [0] * 11
    })
    
    generate_report(events_sample, items_sample, cats_sample, './output')
    print("Report generated successfully!")
