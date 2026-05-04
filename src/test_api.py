import requests

response = requests.post(
    "http://127.0.0.1:5000/predict",
    json={"area": 3000, "rooms": 4, "amenities": 6}
)
print("Status:", response.status_code)
print("Response:", response.json())