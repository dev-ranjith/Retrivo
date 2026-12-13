# Retrivo

### Get back what's yours.

An AI-powered consumer recovery platform that helps users resolve delayed refunds, incorrect charges, billing disputes, and unresolved consumer complaints through intelligent evidence analysis and actionable recovery strategies.

## The Problem

Consumers often struggle to recover their money because of complicated complaint processes, scattered evidence, unclear policies, and repeated follow-ups.

Retrivo simplifies this process using AI-driven analysis, personalized recovery plans, and human-controlled decision-making.

## Key Features

- AI-powered consumer dispute analysis
- Multi-format document and evidence processing
- Multilingual analysis and complaint drafting
- International country and currency awareness
- Personalized recovery action plans
- Evidence-backed timeline generation
- Official consumer resource references
- Intelligent complaint and follow-up drafting
- Human-in-the-loop approval
- Case tracking and resolution management
- Multi-provider LLM routing and fallback
- User authentication and case-level data isolation
- Responsive web interface

## System Architecture

```mermaid
flowchart TD
    A[User Interface] --> B[FastAPI Backend]
    B --> C[Evidence Processing]
    C --> D[Analysis Agent]
    D --> E[Planning Agent]
    E --> F[Drafting Agent]
    F --> G[Human Approval]
    G --> H[User Action]
    H --> I[Follow-up Agent]
    I --> J[Case Resolution]

    D --> K[LLM Router]
    E --> K
    F --> K

    K --> L[Groq]
    K --> M[Google Gemini]

    B <--> N[Supabase]
```

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite, CSS |
| Backend | Python, FastAPI, Pydantic |
| AI | Large Language Models, LangChain |
| AI Providers | Groq, Google Gemini |
| Database | PostgreSQL, Supabase |
| Authentication | Supabase Auth |
| Document Processing | PyPDF, PDFium, Pillow, OpenPyXL, Python-docx |
| Testing | Pytest |
| Version Control | Git, GitHub |

## AI Engineering

Retrivo implements several practical AI engineering techniques:

- Multi-agent workflow orchestration
- Structured LLM output validation
- Dynamic evidence-based reasoning
- Prompt injection mitigation
- Model selection and provider fallback
- API quota management
- Circuit breaker and retry mechanisms
- Human-in-the-loop decision-making
- Multimodal evidence extraction

## Supported Evidence Formats

| Category | Formats |
|---|---|
| Documents | PDF, DOCX, TXT |
| Spreadsheets | XLSX, CSV |
| Images | JPG, JPEG, PNG, WEBP |
| Emails | EML |
| Structured data | JSON, XML |
| Web documents | HTML, HTM |

Scanned PDFs and images can be processed using AI vision with explicit user consent.

## How It Works

1. Describe the consumer dispute.
2. Upload supporting documents or screenshots.
3. Allow AI to analyze the available evidence.
4. Review the generated findings and timeline.
5. Receive a personalized recovery strategy.
6. Review, edit, and approve complaint drafts.
7. Submit approved communications through the appropriate external channel.
8. Track follow-ups and record the final resolution.

## Security and Privacy

- Environment-based credential management
- Authenticated API endpoints
- User-specific case access
- Database row-level security
- Document validation and upload restrictions
- Explicit consent for AI processing
- Human approval before external actions
- Case deletion functionality

Raw uploaded documents are not intentionally retained by the evidence intake service. Extracted evidence and case information may be stored for case management.

## Project Structure

```text
Retrivo/
├── backend/
│   ├── agents/
│   ├── api/
│   ├── core/
│   ├── models/
│   ├── services/
│   ├── tools/
│   └── utils/
├── frontend/
│   ├── public/
│   └── src/
├── tests/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Local Installation

### Prerequisites

- Python 3.12
- Node.js and npm
- Supabase project
- Supported AI provider API credentials

### Clone the repository

```bash
git clone https://github.com/dev-ranjith/Retrivo.git
cd Retrivo
```

### Backend setup

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a local `.env` file using `.env.example` as a reference. Configure the required AI provider and Supabase credentials.

Start the backend:

```bash
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

### Frontend setup

Open a separate terminal:

```bash
cd frontend
npm install
```

Create `frontend/.env.local` with the required Supabase configuration and API base URL.

Start the frontend:

```bash
npm run dev
```

Open:

http://localhost:5173

### API Documentation

http://127.0.0.1:8000/docs

## Testing

The project includes automated tests covering:

- AI agent state and workflow
- Document extraction and validation
- Document security
- Evidence processing
- Model routing and fallback
- Quota management
- Provider connectivity
- Retry and circuit breaker mechanisms

Run the test suite:

```bash
python -m pytest tests/
```

Live provider tests may require configured API credentials and available quotas.

## Current Status

- Core application implemented
- Local functional testing completed
- GitHub repository initialized
- Production security review in progress
- Public deployment pending

## Limitations

Retrivo provides AI-assisted consumer recovery guidance, not professional legal or financial advice.

AI-generated findings may contain inaccuracies and should be reviewed before use. Official consumer resources are currently available for selected jurisdictions.

Retrivo does not automatically submit complaints, initiate financial transactions, or guarantee successful recovery.

## Developer

**Ranjith S**

Computer Science and Engineering Graduate

Interested in AI Engineering, Agentic AI, Generative AI, and real-world intelligent applications.

GitHub: https://github.com/dev-ranjith

---

**Retrivo — Get back what's yours.**
