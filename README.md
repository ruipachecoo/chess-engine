# Chess Engine

Chess Engine is a Windows desktop app for analyzing chess positions with Stockfish. It provides an interactive board, can scan a chessboard displayed on the screen, and can keep the detected position in sync as moves are played.

## Requirements

- Python installed and an internet connection to install Python packages and download Stockfish from the app.

## Installation

Run these commands in PowerShell from the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The virtual environment keeps this project's Python packages separate from other projects.

## Configuration

Start the app and open **Settings**:

- Download a Stockfish version using the utility, or add a Stockfish `.exe` you already have.
- Choose analysis depth, number of lines, CPU threads, and hash size.
- Set the board theme, accent color, and screen-tracking options.

Settings are saved to `config.json` in the project folder. Downloaded engines are stored in the `engines` folder. These are local files and are not tracked by Git.

## Run

From the project folder, use any of these PowerShell commands:

```powershell
.\run.bat
```

`run.bat` starts the app without a console when the project's virtual environment is available. Otherwise, it tries to use `python` from your `PATH`.

```powershell
.\run.ps1
```

`run.ps1` runs the Python interpreter in `.venv` and leaves console output visible.

You can also launch the app directly:

```powershell
.\.venv\Scripts\python.exe -m app.main
```

## Screenshots

### Main Window
![Main window](screenshots/main_window.png)

### Settings Window
![Settings window](screenshots/settings_window.png)