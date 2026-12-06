# PDF-to-Word Converter

An offline desktop utility with a browser interface. Conversion runs locally; the original PDF is preserved and temporary working files are removed after each attempt.

## Run on Windows

1. Install Python 3.9 or newer.
2. Double-click `run.bat`. On first launch it creates an isolated `.venv` and installs the runtime packages. Internet access is needed only if packages are not already installed.
3. The app opens at `http://127.0.0.1:8765` in the default browser. Use desktop Microsoft Edge or Google Chrome.
4. Choose a PDF and destination folder, then convert. Close the console window to stop the local service.

## Run tests

From this directory, install the development dependencies and run:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

The app extracts text from text-based PDFs into editable Word paragraphs, preserving page breaks. OCR for scanned PDFs is not included; images, columns, and precise page layout are not preserved.
