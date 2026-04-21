
import time, requests, numpy as np
from prometheus_client import start_http_server, Counter, Histogram, Gauge, Summary

REQUEST_COUNT = Counter('ml_request_count', 'Total prediction requests', ['status'])
LATENCY = Histogram('ml_latency_seconds', 'Prediction latency in seconds')
ERROR_COUNT = Counter('ml_error_count', 'Total prediction errors')
CPU_USAGE = Gauge('ml_cpu_usage_percent', 'Simulated CPU usage')
MEMORY_USAGE = Gauge('ml_memory_usage_mb', 'Simulated Memory usage (MB)')
QUEUE_LENGTH = Gauge('ml_queue_length', 'Simulated request queue length')
SUCCESS_RATE = Gauge('ml_success_rate', 'Success rate percentage')
MODEL_VERSION = Gauge('ml_model_version', 'Current model version')
PRED_DIST = Summary('ml_prediction_dist', 'Prediction distribution')
ACTIVE_CONN = Gauge('ml_active_connections', 'Simulated active connections')

MODEL_VERSION.set(1.0)
SUCCESS_RATE.set(100.0)

def simulate_traffic():
    while True:
        start = time.time()
        try:
            resp = requests.post(
                "http://localhost:5001/invocations",
                json={"dataframe_split": {"columns": ["age","balance","duration"], "data": [[30,5000,120]]}},
                timeout=10
            )
            if resp.status_code == 200:
                REQUEST_COUNT.labels(status='success').inc()
            else:
                REQUEST_COUNT.labels(status='error').inc()
                ERROR_COUNT.inc()
        except:
            ERROR_COUNT.inc()
            REQUEST_COUNT.labels(status='error').inc()
        
        LATENCY.observe(time.time() - start)
        CPU_USAGE.set(np.random.uniform(25, 75))
        MEMORY_USAGE.set(np.random.uniform(300, 700))
        QUEUE_LENGTH.set(np.random.randint(0, 8))
        ACTIVE_CONN.set(np.random.randint(5, 40))
        PRED_DIST.observe(np.random.random())
        time.sleep(2)

if __name__ == "__main__":
    print("🚀 Exporter running on port 8000 (infinite loop)...")
    start_http_server(8000)
    simulate_traffic()