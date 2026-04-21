import requests

url = "http://localhost:5001/invocations"
payload = {
    "dataframe_split": {
        "columns": ["age", "balance", "duration"],
        "data": [[30, 5000, 120]]
    }
}
response = requests.post(url, json=payload)
print(response.json())