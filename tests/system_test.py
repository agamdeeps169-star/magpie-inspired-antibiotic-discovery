import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}

def test_rag_search():
    response = client.post("/api/rag/search", json={"query": "beta-lactam"})
    assert response.status_code == 200
    assert isinstance(response.json(), list)

def test_target_rank():
    response = client.get("/api/target/rank")
    assert response.status_code == 200

print("Running internal tests...")
if __name__ == "__main__":
    # Simulate test run
    try:
        test_health_check()
        test_rag_search()
        test_target_rank()
        print("All system tests passed.")
    except Exception as e:
        print(f"Test failed: {e}")
