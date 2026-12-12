# Recommendation Engine User Guide

## What This Does

This tool helps you explore and compare different recommendation algorithms for your products. It shows you what items are trending, what users might like based on their history, and how different recommendation approaches perform against each other. You can manually retrain the models whenever you want with the latest data.

## How to Start It

First, install the required software:

```
python -m pip install -r requirements.txt
```

Then, copy the example environment file to create your configuration:

```
copy .env.example .env
```

Edit the `.env` file and fill in the admin key for the retraining endpoint. Keep this file private.

To check everything works:

```
python -m unittest discover -s . -p 'test*.py'
```

If you're accessing this from a phone or another device, open your web browser and navigate to `http://localhost:8000` on that device, making sure both your device and the computer running this tool are connected to the same network.

## What You Can Do

1. **View User Recommendations**: Enter a user ID to see what items the system recommends for that user, filtered to only show currently available products.

2. **Check Trending Products**: See which products are currently trending based on views, add-to-carts, and purchases over the last 7 days.

3. **Find Similar Items**: Enter a product ID to discover other products that are similar based on category and availability.

4. **Compare Model Performance**: View a table showing how different recommendation models performed on the test data, with NDCG@10 as the main comparison metric.

5. **Retrain Models**: Use the admin endpoint to retrain all models with the latest data whenever you decide.

## If Something Goes Wrong

**The web page doesn't load or shows an error**: Make sure you've filled in the `.env` file with the admin key, and that no other program is using port 8000. Try restarting the server by running the tests again.

**Recommendations look wrong or empty**: Check that the data files (`events_100k.csv`, `item_properties_100k.csv`, `category_tree.csv`) are in the correct location and haven't been modified. The system only recommends items marked as available.

**Models won't retrain**: Ensure the admin key in your `.env` file matches what the system expects. The retraining endpoint requires this key for security.
