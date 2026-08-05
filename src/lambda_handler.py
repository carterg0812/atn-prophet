import json
import os
import sys
from datetime import datetime

# Ensure the src directory is in the Python path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# Import from db utilities
from db.db_utils import (
    get_db_connection,
    list_models_in_db,
    delete_model_from_db,
    DB_CONFIG
) 

# Import from training modules
from training.data_fetching import fetch_data_from_strapi, fetch_ro_data_from_strapi, post_forecast_to_strapi
from training.model_training import train_forecast_model
from training.model_saving import save_model, load_model
from training.visualization import plot_forecast
from training.data_preprocessing import preprocess_data, preprocess_ro_data

def train_model(dealership_id):
    """
    Train the forecasting model for a specific dealership.
    This function is designed to run within Lambda's execution time limits.
    """
    try:
        print(f"🚀 Starting model training for dealership {dealership_id}...")
        data = fetch_data_from_strapi(dealership_id)
        df = preprocess_data(data)
        
        results = {}
        for metric in ["total_deals", "house_gross", "back_end_gross"]:
            model, _ = train_forecast_model(df, metric)
            # Generate forecast
            forecast_df = model.make_future_dataframe(periods=30)
            forecast = model.predict(forecast_df)
            future_forecast = forecast[forecast['ds'] > df['ds'].max()].copy()
            # Post forecast to Strapi
            post_forecast_to_strapi(dealership_id, metric, future_forecast)
            results[metric] = "success"

        # Train repair order forecasts
        ro_data = fetch_ro_data_from_strapi(dealership_id)
        ro_df = preprocess_ro_data(ro_data)
        for metric in ["ro_count", "ro_gross"]:
            model, _ = train_forecast_model(ro_df, metric)
            forecast_df = model.make_future_dataframe(periods=30)
            forecast = model.predict(forecast_df)
            future_forecast = forecast[forecast['ds'] > ro_df['ds'].max()].copy()
            post_forecast_to_strapi(dealership_id, metric, future_forecast)
            results[metric] = "success"

        print(f"✅ Model training completed for dealership {dealership_id}")
        return {
            "statusCode": 200,
            "body": json.dumps({
                "status": "success",
                "message": f"Model training completed for dealership {dealership_id}",
                "results": results
            })
        }
    except Exception as e:
        print(f"❌ Error training model for dealership {dealership_id}: {e}")
        return {
            "statusCode": 500,
            "body": json.dumps({
                "status": "error",
                "message": str(e)
            })
        }

def list_models_handler():
    """Handle the GET /models request"""
    try:
        models = list_models_in_db()
        return {
            "statusCode": 200,
            "body": json.dumps({
                "status": "success",
                "count": len(models),
                "models": models
            })
        }
    except Exception as e:
        return {
            "statusCode": 500,
            "body": json.dumps({
                "status": "error",
                "message": str(e)
            })
        }

def delete_model_handler(dealership, metric):
    """Handle the DELETE /models/{dealership}/{metric} request"""
    try:
        success = delete_model_from_db(dealership, metric)
        if success:
            return {
                "statusCode": 200,
                "body": json.dumps({
                    "status": "success",
                    "message": f"Model for {dealership} ({metric}) deactivated"
                })
            }
        else:
            return {
                "statusCode": 404,
                "body": json.dumps({
                    "status": "error",
                    "message": "Model not found or already inactive"
                })
            }
    except Exception as e:
        return {
            "statusCode": 500,
            "body": json.dumps({
                "status": "error",
                "message": str(e)
            })
        }

def _parse_event(event):
    """
    Extract method, path, and raw body string from either a Lambda Function URL
    event or an API Gateway (v1) event — they use different field names.

    Function URL:  requestContext.http.method / rawPath / body
    API Gateway v1: httpMethod / path / body
    """
    req_ctx = event.get('requestContext', {})
    http_ctx = req_ctx.get('http', {})

    method = (
        http_ctx.get('method')          # Function URL
        or event.get('httpMethod')      # API Gateway v1
        or ''
    ).upper()

    path = (
        event.get('rawPath')            # Function URL
        or event.get('path')            # API Gateway v1
        or '/'
    )

    raw_body = event.get('body') or '{}'
    if event.get('isBase64Encoded'):
        import base64
        raw_body = base64.b64decode(raw_body).decode('utf-8')

    return method, path, raw_body


def lambda_handler(event, context):
    try:
        method, path, raw_body = _parse_event(event)

        if method == 'POST' and path == '/train':
            body = json.loads(raw_body)
            dealership_id = body.get('dealership_id')
            if not dealership_id:
                return {
                    "statusCode": 400,
                    "body": json.dumps({"error": "Missing dealership_id"})
                }
            return train_model(dealership_id)

        elif method == 'GET' and path == '/models':
            return list_models_handler()

        elif method == 'DELETE' and path.startswith('/models/'):
            parts = path.split('/')
            if len(parts) == 4:
                dealership = parts[2]
                metric = parts[3]
                return delete_model_handler(dealership, metric)

        return {
            "statusCode": 404,
            "body": json.dumps({"error": "Not found"})
        }

    except Exception as e:
        return {
            "statusCode": 500,
            "body": json.dumps({"error": str(e)})
        }