import json
import os
import requests
from pathlib import Path
from datetime import datetime, timezone, timedelta

SCHOLAR_ID = "cafjDdkAAAAJ"
ROOT = Path(__file__).resolve().parents[1]
SAVE_PATH = ROOT / "assets/data/scholar.json"


def fetch_scholar_metrics():
    api_key = os.environ.get("SERPAPI_API_KEY")
    if not api_key:
        raise ValueError("SERPAPI_API_KEY is not configured.")

    try:
        response = requests.get(
            "https://serpapi.com/search.json",
            params={"engine": "google_scholar_author", "author_id": SCHOLAR_ID,
                    "hl": "en", "api_key": api_key},
            timeout=30,
        )
    except requests.RequestException:
        raise RuntimeError("SerpAPI request failed.") from None
    if not response.ok:
        raise RuntimeError(f"SerpAPI HTTP error: {response.status_code}")
    data = response.json()
    if data.get("error"):
        raise RuntimeError("SerpAPI returned an error.")

    citations = next((row["citations"]["all"] for row in
                      data.get("cited_by", {}).get("table", [])
                      if "citations" in row), None)
    if type(citations) is not int or citations < 0:
        raise ValueError("Invalid or missing citation count.")

    return {"citations": citations,
            "updated_at": datetime.now(timezone(timedelta(hours=9))).isoformat(timespec="seconds")}


def main():
    try:
        metrics = fetch_scholar_metrics()
        SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
        temp_path = SAVE_PATH.with_suffix(".tmp")
        temp_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp_path.replace(SAVE_PATH)
        print("Scholar metrics updated successfully.")
        print(metrics)
    except Exception as e:
        print(f"Scholar update failed: {e}")
        print("Keeping the last successfully collected metrics.")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
