# Smart Campus Assistant

An independent student-support initiative for GRIET. Search your campus PDFs on your own computer with the original React interface and FastAPI backend.

## Install on Windows

1. Choose **Code > Download ZIP** on GitHub. Extract the entire folder into a writable location such as Documents.
2. Connect to the internet and double-click **Setup.bat**. It installs Python 3.12 and Node.js LTS through Windows Package Manager if needed, downloads the model and verified official PDFs, and builds the app and index. Accept the prerequisite installer prompts if Windows asks.
3. The app opens in your default browser at `http://127.0.0.1:8765`. Next time, double-click **Launch.bat**. Keep its console window open and press **Ctrl+C** there to stop the app.

Use Windows 10 or 11 on an x64 PC. If WinGet is unavailable, install [64-bit Python 3.12](https://www.python.org/downloads/windows/) and [Node.js 22.12 or later](https://nodejs.org/en/download), then rerun setup. Allow several minutes for the first installation. After setup, the application works offline without an account, API key, or hosting fees.

## Documents and updates

Setup fetches eight original GR22 handbooks and the current student code of conduct directly from GRIET, verifies their hashes, and keeps any files already in your `data/` folder. The application searches full local document text and opens cited pages from the PDFs stored on your computer.

To add more documents, place authorized PDFs in `data/syllabus/`, `data/regulations/`, or `data/placements/`. Stop the app and run `Setup.bat --reindex` from Command Prompt. This updates the index offline. If a pinned official edition changes, obtain the desired copy from the college website and add it manually. Historical placement reports and standalone semester outlines depend on the original files you add. [GRIET syllabus](https://griet.ac.in/academics/syllabus) ? [Student Code of Conduct](https://griet.ac.in/academics/code-of-conduct) ? [GRIET placements](https://griet.ac.in/placements)

Conversation history stays in your browser at the localhost address. The assistant supports follow-ups and abstains where the local documents lack evidence.

## Development and distribution

The localhost launcher serves the compiled React app and original FastAPI routes on one loopback origin. Retrieval uses the existing SQLite index, MiniLM, BM25, metadata, rank fusion, and extractive answering. Use `Setup.bat --no-launch` and `Launch.bat --no-browser` for automated tests.

The clean Windows runner installed the nine official PDFs and verified offline startup, follow-up chat, PDF access, and localhost request handling. Python and Node were provisioned by CI. The 243-case benchmark on the original local corpus matched the previous production evaluation for all non-timing fields. Run `evaluate_campus.py` and `evaluate_retrieval.py` against your authorized campus evaluation fixtures and index to reproduce it. [Windows installation check](https://github.com/Bunny422757/smart-campus-assistant/actions/runs/48971797213)

The current public Git tree excludes campus PDFs. Older commits may still contain previously tracked documents. The Windows setup manifest publishes source URLs and hashes. Keep original PDFs, generated indexes, and personal chat data out of public releases.
