# Smart Campus Assistant

**An AI-powered academic information assistant for GRIET students.**

[![Download for Windows](https://img.shields.io/badge/Download_for_Windows-0969DA?style=for-the-badge)](https://github.com/Bunny422757/smart-campus-assistant/archive/refs/heads/main.zip)
![Offline after setup](https://img.shields.io/badge/Offline-after_setup-087F5B?style=for-the-badge)

Smart Campus Assistant is an independent student-support initiative that makes academic information easier to find through natural-language conversations. It uses retrieval-augmented generation (RAG) to search campus documents, carry context across follow-up questions, and build evidence-based answers with citations.

The application runs locally and works offline after setup. It requires no paid APIs or hosting subscriptions.

[Getting Started](#getting-started) · [System Architecture](#system-architecture) · [Example Questions](#example-questions) · [Evaluation](#evaluation-and-performance)

![Smart Campus Assistant desktop welcome screen](images/campus_welcome.png)

<details>
<summary>View the mobile layout</summary>

<img src="images/campus_mobile.png" alt="Smart Campus Assistant mobile welcome screen" width="320">

</details>

## Key Features

- **Academic Q&A** over syllabus and regulation documents, with conversational follow-ups.
- **Hybrid search** using MiniLM semantic retrieval, BM25 keyword search, metadata filtering, and rank fusion.
- **Evidence-based answers** with source citations and PDF previews. The assistant can give a partial answer or abstain when evidence is missing.
- **Local indexing** with an extensible knowledge base for authorized syllabus, regulation, and placement PDFs.
- **Offline access** after initial setup, with a double-click Windows installer and launcher.

## Technology Stack

| Technology | Role |
| --- | --- |
| ![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) | Document ingestion, retrieval, and answer synthesis |
| ![FastAPI](https://img.shields.io/badge/FastAPI-007D73?logo=fastapi&logoColor=white) | Local API for chat, citations, and PDF previews |
| ![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB) | Conversational interface and citation drawer |
| ![SQLite](https://img.shields.io/badge/SQLite-003B57?logo=sqlite&logoColor=white) | Persistent local knowledge index |
| ![Sentence Transformers](https://img.shields.io/badge/Sentence_Transformers-6246A6) | Document and query encoding |
| ![MiniLM](https://img.shields.io/badge/MiniLM-4B5563) | Compact semantic embedding model |
| ![PyTorch](https://img.shields.io/badge/PyTorch-B73C27?logo=pytorch&logoColor=white) | Local CPU inference |
| ![BM25](https://img.shields.io/badge/BM25-22577A) | Lexical ranking for course codes, names, and exact keywords |
| ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-155EAD?logo=githubactions&logoColor=white) | Windows installation validation and production checks |

## System Architecture

```mermaid
flowchart TB
    subgraph App["Local Windows application"]
        Query["User query"] --> UI["React interface"]
        UI --> API["FastAPI backend"]
        API --> Process["Query processing<br/>Follow-up context and metadata"]
        Process --> Hybrid["Hybrid retrieval"]
        Hybrid --> Dense["MiniLM semantic search"]
        Hybrid --> Sparse["BM25 keyword search"]
        Dense --> Fusion["Rank fusion"]
        Sparse --> Fusion
        Fusion --> Evidence["Evidence selection"]
        Evidence --> Answer["Answer generation<br/>Extractive synthesis"]
        Answer --> Response["Response with citations"]
        Response --> UI
    end

    subgraph Ingestion["Document ingestion and indexing"]
        Official["Official GRIET PDFs"] --> Data["Local data folder"]
        Additional["Additional authorized PDFs"] --> Data
        Data --> Parse["Parse PDF pages and preserve metadata"]
        Parse --> Index["Build or update the SQLite index"]
    end

    Index --> Dense
    Index --> Sparse
    Data -->|Cited PDF preview| API
```

## Getting Started

Use a 64-bit Windows 10 or 11 PC. You need internet access for the first setup.

**[Download for Windows](https://github.com/Bunny422757/smart-campus-assistant/archive/refs/heads/main.zip)**

1. Download the repository ZIP and extract it to a writable folder such as Documents.
2. Double-click **Setup.bat**. Accept prerequisite installer prompts if Windows asks.
3. Wait for setup to install dependencies, download the model and official PDFs, and build the local index.
4. Double-click **Launch.bat** when you want to use the assistant. Setup also opens it after the first successful installation.
5. Access the assistant at **[http://127.0.0.1:8765](http://127.0.0.1:8765)**. Keep the launcher window open while you use it. Press **Ctrl+C** in that window to stop it.

If Windows Package Manager (WinGet) is unavailable, install [64-bit Python 3.12](https://www.python.org/downloads/windows/) and [Node.js 22.12 or later](https://nodejs.org/en/download), then rerun setup.

## Knowledge Base

Setup downloads **eight official GR22 programme handbooks** and the **GRIET Student Code of Conduct** directly from the college website. It verifies the pinned files against SHA-256 hashes and preserves PDFs already in the local data folder. [Official syllabus](https://griet.ac.in/academics/syllabus) · [Official Student Code of Conduct](https://griet.ac.in/academics/code-of-conduct) · [Source manifest](deploy/windows-sources.json)

You can add authorized PDFs to `data/syllabus/`, `data/placements/`, or `data/regulations/`. Stop the app, open Command Prompt in the extracted folder, and run `Setup.bat --reindex` to update the index offline. Placement answers and standalone semester outlines depend on the documents you add.

## Example Questions

- What units are covered in Digital Logic Design for GR22 CSE?
- Which subjects and labs are in CSE third year, first semester under GR22?
- How many credits does Digital Logic Design carry?
- What topics are covered in the GR22 CSE Database Management Systems syllabus?
- What do the GR22 CSE regulations say about promotion to the next year?
- After asking for semester subjects, follow up with “How many credits is that in total?”

## Evaluation and Performance

| Check | Verified result |
| --- | --- |
| Campus benchmarks | **243 cases run** on the original local corpus. Results matched the previous production baseline across all non-timing fields. |
| End-to-end answer evaluation | **164 of 173 cases passed** the full benchmark checks. The other nine involved unavailable sources or historical abstention expectations. |
| Retrieval evaluation | **70 cases run** across validation and held-out sets. Rankings and outcomes matched the previous production baseline. |
| Clean Windows installation | **Passed** on a fresh Windows runner. Verified all nine official PDF downloads, offline startup, chat follow-ups, cited PDF access, and localhost request guards. CI provided Python and Node. |
| Production checks | **Passed** for the Windows distribution commit. |

The benchmark uses the original local corpus, which includes documents beyond the automatic downloads. Coverage on a fresh install depends on the PDFs available locally. [Windows installation check](https://github.com/Bunny422757/smart-campus-assistant/actions/runs/48971797213) · [Production checks](https://github.com/Bunny422757/smart-campus-assistant/actions/runs/48971797215)

## Privacy and Offline Accessibility

Document parsing, embeddings, retrieval, and answer synthesis run locally. The backend listens on `127.0.0.1` and serves the UI and cited PDFs over that loopback address. Conversation history is stored in the browser for that address. Internet access is needed for initial setup and future downloads. Searching the installed corpus, chatting, and opening cited local PDFs work offline.

## Project Objective

GRIET students often need to look through lengthy handbooks to find course topics, credit requirements, or academic rules. Smart Campus Assistant lets students ask a question, refine it with a follow-up, and open the cited page to verify the answer in context.

## Future Enhancements

- Add multilingual queries and answers, starting with Telugu and English.
- Improve retrieval for ambiguous course names and comparisons across regulation versions.
- Expand coverage with additional verified documents as authorized sources become available.
- Simplify setup with better prerequisite checks, progress reporting, and installation recovery.

## Developer

**Akkinapalli Sai Pranav**
