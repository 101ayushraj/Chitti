# Project Chitti: Agentic Voice-to-AI Lithography Bridge 🤖⚙️

Project **"Chitti"** is an active, multi-agent RAG system built for **NIT Rourkela**. It establishes a serverless, bidirectional connection between a **Streamlit/LangGraph AI Brain** and **Unreal Engine 5 (UE5)**. 

Users can issue voice or text commands in English or Hindi to query technical college documents, trigger physical maintenance/safety protocols, or automatically manipulate and render geometric structures in a 3D Lithography simulation environment.

---

## 🚀 Key Features

* **LangGraph Multi-Agent Routing:** Dynamically routes user intent to specialized agents using a 70B parameter LLM (`llama-3.3-70b-versatile`). Agents include:
    * `Draw Agent`: Generates spatial coordinates and geometry.
    * `Safety Agent`: Handles hazards and operational thresholds.
    * `Maintenance Agent`: Handles hardware wear and calibration.
    * `Chatbot`: Manages general inquiries.
* **Agentic Draw Tool (120B OSS):** A specialized `spawn_geometry` LangChain tool that converts semantic text ("draw a 500x500 spiral") into precise coordinate execution steps.
* **Serverless Mailbox Handshake:** Safely bridges Python and Unreal Engine by writing JSON payloads directly to `unreal_mailbox.json` in the UE5 Content folder, bypassing traditional network ports to avoid render-thread race conditions.
* **Asynchronous Audio Pipeline:** Bypasses Unreal Engine's Web Browser (CEF) microphone restrictions by natively recording `.wav` files to disk and utilizing a Streamlit `@st.fragment` watcher to auto-transcribe using Google Speech Recognition.
* **Bilingual RAG (Hindi/English):** Features strict engineering constraints providing pure Hindi (Devanagari script) TTS and text output while preserving English for mathematical/programming terminology.
* **Advanced RAG Ingestion:** Uses IBM's `docling` to flawlessly convert complex PDFs to Markdown, chunks data via `RecursiveCharacterTextSplitter`, and embeds locally using Ollama (`bge-m3:latest`) into ChromaDB.

---

## 🛠️ Tech Stack

* **Frontend/Environment:** Unreal Engine 5, Streamlit
* **LLM Orchestration:** LangChain, LangGraph
* **Models:** ChatGroq (`openai/gpt-oss-120b` & `llama-3.3-70b-versatile`)
* **Vector Database:** ChromaDB
* **Embeddings:** Ollama (`bge-m3:latest`)
* **Document Parsing:** Docling (`DocumentConverter`), PyMuPDF
* **Audio Processing:** `speech_recognition`, `gTTS` (Google Text-to-Speech)
* **Translation:** `deep-translator`

---

## 📦 System Architecture 

1. **Data Ingestion :** PDFs are converted to Markdown - (`document_docling.py`) , deep-cleaned of control characters, chunked, and embedded into a local Chroma vector store - (`load_txt.py`).
2. **Voice Capture (`app.py`):** Unreal Engine records audio to `Your_litho_file\Saved\UserAudioInput.wav.wav`. Streamlit detects the file lock release, transcribes it, and pushes it to LangGraph.
3. **Routing & RAG (`backend.py`):** The LLM retrieves NIT Rourkela documentation, assigns the prompt to an Agent Role, and translates the final answer.
4. **Execution:** If the *Draw Agent* is triggered, a JSON sequence is formatted and pushed to `G:/litho/Content/unreal_mailbox.json`, which Unreal Engine polls and renders in 3D.

---

## ⚙️ Installation & Setup

### 1. Prerequisites

Ensure you have Python 3.10+ installed and a local instance of [Ollama](https://ollama.com/) running. 

Pull the required embedding model locally:

```bash
ollama pull bge-m3:latest
```

### 2. Environment Setup

Clone the repository and install dependencies:

```bash
git clone 
cd Project-Chitti
pip install -r requirements.txt
```

Create a `.env` file in the root directory and add your API keys:

```
GROQ_API_KEY=your_groq_api_key_here
```

### 3. File Path Configuration

The backend is hardcoded to connect to a specific local Unreal Engine environment. Before running, ensure you update the paths in `app.py` and `backend.py` to match your local machine, or set them up exactly like this:

* **Unreal Audio Output:** `Your_litho_file\Saved\UserAudioInput.wav.wav`
* **Mailbox Output:** `Your_litho_file\Content\unreal_mailbox.json`

### 4. Running the Project

**Step 1: Build the Vector Database**

Place source PDFs inside `our_database/database_documents/` and run the ingestor:

source pdfs = [https://drive.google.com/drive/folders/1qTx3htT9DI_Ed6KPRrZfan2U0fDr-7wp?usp=drive_link]

```bash
python document_docling.py
python load_txt.py
```

**Step 2: Start the AI Brain**

Launch the Streamlit UI to begin listening for Unreal Engine interactions:

```bash
streamlit run frontend.py
```

**Step 3: Configure Unreal Engine**

1. Download and install **Unreal Engine 5.7**.
2. Download the provided Unreal Engine project ZIP file and extract it to your preferred location.
3. Open the extracted project in Unreal Engine 5.7.
4. Inside the Unreal Engine Blueprint ( BP_MicManager ), locate the node, variable and other classes that specifies the audio file path and update it to point to the generated `.wav` file.
5. Save the Blueprint and compile it before running the project.

**Required Downloads**

* Unreal Engine Project ZIP: [(https://drive.google.com/file/d/1hB2Z_reYEIA6pDivunKVZC__TFhyq6x1/view?usp=sharing)]

After updating the `.wav` file path and compiling the Blueprint, start the project from Unreal Engine and interact with the AI assistant through the Streamlit interface.

---

## 🔒 Security Note (What is NOT in this Repo)

To maintain security, the following files are explicitly excluded via `.gitignore`:

* `.env` (Contains private API Keys)
* `our_database/chroma_storage/` (Local vector database files)
* Virtual environment folders (`venv/`, `.venv/`)
* Unreal Engine `DerivedDataCache`, `Intermediate`, `Saved`, and `Binaries` folders

---

## 📝 Key Implementation Details

### Docling/Ollama Workflow
Your codebase heavily relies on **Docling** for PDF conversion and local **bge-m3:latest** embeddings for superior multilingual document understanding without external API dependencies.

### LLM Models
The system utilizes Groq's high-performance models:
* `gpt-oss-120b` for specialized drawing/geometry tasks
* `llama-3.3-70b-versatile` for general routing and NIT Rourkela document queries

### Hardcoded Paths Warning
⚠️ **Important:** The paths for Unreal Engine integration are hardcoded to `G:\litho\...`. If cloning this repository on a different machine, you **must** update these paths in `app.py` and `backend.py` to match your Unreal Engine project structure.

### CHATBOT Context
The system is specifically trained to act as a knowledgeable assistant for  Lithography machine, understanding protocols, equipment specifications, and safety guidelines.

---

