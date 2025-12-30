"""
Feast Feature Definitions for Customer Churn Prediction.

This module defines the entities, feature views, and data sources
for the churn prediction feature store.
"""
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource
from feast.types import Float64, Int64, String
from feast.value_type import ValueType


# Define the customer entity
customer = Entity(
    name="customer",
    join_keys=["customer_id"],
    value_type=ValueType.STRING,
    description="A customer of the service",
)

# Define the data source
customer_source = FileSource(
    name="customer_source",
    path="data/customers.parquet",
    timestamp_field="event_timestamp",
)

# Define the feature view
customer_features = FeatureView(
    name="customer_features",
    entities=[customer],
    ttl=timedelta(days=365),
    schema=[
        Field(name="tenure_months", dtype=Int64, description="Months as a customer"),
        Field(name="monthly_charges", dtype=Float64, description="Monthly charge amount"),
        Field(name="total_charges", dtype=Float64, description="Total charges to date"),
        Field(name="contract_type", dtype=Int64, description="Contract type (encoded)"),
        Field(name="payment_method", dtype=Int64, description="Payment method (encoded)"),
        Field(name="num_support_tickets", dtype=Int64, description="Number of support tickets"),
    ],
    source=customer_source,
    online=True,
    tags={"team": "ml", "project": "churn_prediction"},
)
