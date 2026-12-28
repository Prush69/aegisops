import uvicorn

from services.voice.app import create_voice_app

app = create_voice_app()

if __name__ == "__main__":
    uvicorn.run("services.voice.main:app", host="0.0.0.0", port=8003, reload=False)
