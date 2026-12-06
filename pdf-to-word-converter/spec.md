# PDF-to-Word Converter Specification

## Overview

Create an offline desktop utility with a browser-based user interface. The app runs a small Python service on the user's computer and opens its UI in a desktop browser. It converts a selected PDF into an editable Word `.docx` file and saves the result in a folder selected by the user.

The app must not send files to a remote service or retain them after conversion. The original PDF is preserved. The app makes a temporary working copy for conversion and removes its temporary files after both successful and failed attempts.

## Goals

- Let the user select one PDF file and one destination folder.
- Convert the PDF locally to a `.docx` file.
- Save the result in the selected destination folder.
- Clearly report success or failure.
- After success, offer to start another conversion or finish.
- Work without an internet connection after installation.
- Preserve the selected original PDF and clean up temporary files.

## Out of scope

- OCR for scanned/image-only PDFs.
- Cloud conversion, upload, accounts, telemetry, or remote file storage.
- Batch conversion.
- Guaranteed exact reproduction of complex PDF layouts.
- Editing the converted document within the app.

## User flow

1. The user starts the local app; it opens the app page in a supported desktop browser.
2. The user selects a PDF using the input-file control.
3. The user selects a destination folder using the folder picker.
4. The UI displays the selected file and folder and enables **Convert** when both selections are valid.
5. On conversion, the UI shows progress and prevents duplicate submissions.
6. The app converts the PDF locally and writes a DOCX with the same base filename into the selected folder.
7. On success, the UI confirms the saved filename and asks whether the user wants another conversion. Choosing another conversion resets the form; choosing finish leaves the success state available.
8. On failure, the UI displays an actionable error instead of a success message. The user can retry or select another file.

## Functional requirements

### Input and destination

- Accept one `.pdf` file at a time.
- Validate the extension and PDF content before conversion; reject unsupported or invalid files with a clear message.
- Require a destination folder before enabling conversion.
- Use the browser's local directory-selection capability to write the output into the chosen folder.
- Name the output using the input basename with a `.docx` extension.
- If an output with that name already exists, ask for overwrite confirmation before replacing it. If the user declines, leave the existing file unchanged and let them choose another folder or filename.
- Keep the original selected PDF unchanged.

### Conversion and cleanup

- Run conversion on the same machine; no network service is required.
- Make a temporary copy of the input in an app-owned per-conversion temporary workspace.
- Generate intermediate/output data in that temporary workspace, then write the resulting DOCX to the selected destination folder.
- Remove the temporary input copy and all other temporary conversion data after success and after any failure.
- Do not delete, move, or modify the original input PDF.
- Do not retain conversion history or file contents after the conversion attempt.
- Prevent simultaneous conversion requests in the UI.

### Status and errors

- Display a progress state while conversion is running.
- On success, show the output filename and destination and offer **Convert another** and **Finish** actions.
- On failure, show an error message and keep the user on a retry-capable screen.
- Handle at least: invalid/non-PDF input, corrupt or unsupported PDF, conversion failure, permission denial, destination write failure, and overwrite cancellation.
- Never display a success message when the conversion or destination write fails.

## Privacy and offline behavior

- Bind the local service to loopback only; do not expose it on the local network.
- Serve the UI and conversion API from the same local origin.
- Do not make external requests, upload files, or include analytics or telemetry.
- Do not persist the selected input, temporary copy, conversion output, or conversion history outside the user-selected destination.
- Delete the app-created temporary workspace in a guaranteed cleanup path after each attempt.
- The application may require internet access to install dependencies, but normal use must work offline after installation.

## Proposed implementation and packages

### Runtime

- **Python 3.9 or newer**: local service and conversion orchestration. Python 3.9 matches the available workspace interpreter; confirm the minimum supported version against the converter dependencies during implementation.
- **FastAPI**: local HTTP endpoint for conversion.
- **Uvicorn**: serve the API and static UI on loopback.
- **python-multipart**: parse the PDF upload sent from the browser to the local API.
- **pypdf**: extract text from PDF pages using a pure-Python parser. The implementation writes a minimal DOCX package with Python's built-in ZIP and XML libraries, avoiding native conversion libraries.
- **HTML, CSS, and vanilla JavaScript**: lightweight UI with no frontend build system or runtime package dependency.
- **File System Access API**: browser-native input and destination-folder selection and writing output locally. Target desktop Chromium browsers (Microsoft Edge and Google Chrome); show a clear unsupported-browser message otherwise.

### Development and tests

- **pytest**: Python unit and integration tests.
- **httpx**: exercise the FastAPI endpoints in tests.
- Use representative PDFs for text extraction tests, plus invalid and corrupt input cases. Keep test fixtures local and do not use personal documents.

### Proposed project structure

```text
pdf-to-word-converter/
  spec.md
  requirements.txt
  requirements-dev.txt
  README.md
  .gitignore
  run.bat
  app/
    __init__.py
    main.py
    converter.py
    static/
      index.html
      styles.css
      app.js
  tests/
    test_converter.py
    test_api.py
```

`run.bat` should launch the local service and open the UI in the default browser. The service must bind only to `127.0.0.1`. Dependency installation/setup instructions should be documented when the application is implemented.

## Limitations

- Text-based PDFs are the primary supported input. Scanned PDFs require OCR, which is not included in the initial scope.
- The initial converter extracts editable text and preserves page breaks. It does not preserve precise layout, images, tables, or formatting.
- Directory selection and writing rely on browser support and user-granted local-file permissions. The initial supported browsers are desktop Edge and Chrome.
- Large or malformed PDFs may take a long time or fail; failures must be reported and temporary files still cleaned up.

## Acceptance criteria

1. The app starts locally and opens its UI in a supported desktop browser.
2. The UI lets the user choose a PDF and destination folder, and prevents conversion until both are selected.
3. A supported PDF is converted locally to a `.docx` with the same base filename in the selected folder.
4. Conversion does not require network access after dependencies are installed.
5. The original PDF remains in its original location and is unchanged.
6. App-created temporary input and conversion files are removed after both successful and failed attempts.
7. The UI shows progress during conversion and success only after the DOCX has been written successfully.
8. The success state identifies the saved file and offers another conversion or finish.
9. Invalid input, conversion errors, permission problems, and destination write errors produce a clear error state with a retry path.
10. Existing output files are not overwritten without the user's confirmation.
11. The service listens only on loopback and makes no external network requests.
12. Unsupported browsers are told that a supported desktop browser is required.
