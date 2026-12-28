import uvicorn

from services.ingestion.app import create_ingestion_app

app = create_ingestion_app()

if __name__ == "__main__":
    uvicorn.run("services.ingestion.main:app", host="0.0.0.0", port=8002, reload=False)
