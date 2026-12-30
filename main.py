"""Starts the NatiDex web app. Same as running server.py."""
import os


def main():
    # The app uses paths relative to the project folder (models, data, ui)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    import uvicorn
    from server import app

    print("NatiDex: open http://localhost:8000 in your browser (Ctrl+C to stop)")
    uvicorn.run(app, host="0.0.0.0", port=8000)


# Guarded because training's data-loading workers re-import this file on Windows and macOS
if __name__ == "__main__":
    main()
