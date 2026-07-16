import torch
from chronos import ChronosPipeline

print("Loading model...")

pipeline = ChronosPipeline.from_pretrained(
    "amazon/chronos-t5-small"
)

print("Model Loaded!")

context = torch.randn(200)

forecast = pipeline.predict(
    context,
    prediction_length=24
)

print("Forecast Shape:", forecast.shape)
print(forecast)