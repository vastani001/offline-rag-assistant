\# Offline RAG Assistant



A privacy-focused, locally running \*\*Retrieval-Augmented Generation (RAG)\*\* application that allows users to upload PDF documents and ask questions about their contents using a local AI language model.



The application retrieves relevant information from uploaded documents using semantic search and generates answers grounded in the retrieved context.



\## Features



\- \*\*PDF document processing\*\* — Extract text from uploaded PDF files.

\- \*\*Text chunking\*\* — Divide extracted content into smaller, overlapping chunks.

\- \*\*Semantic search\*\* — Find relevant document passages using sentence embeddings.

\- \*\*Vector database\*\* — Store and retrieve embeddings using FAISS.

\- \*\*Local LLM inference\*\* — Generate answers using Qwen2.5-0.5B-Instruct.

\- \*\*Source references\*\* — Display the source document and page number.

\- \*\*Relevance filtering\*\* — Filter retrieval results using a similarity threshold.

\- \*\*Privacy-focused architecture\*\* — Process documents and generate answers locally.



\## Architecture



```text

&#x20;            PDF Documents

&#x20;                  |

&#x20;                  v

&#x20;            PDF Processor

&#x20;                  |

&#x20;                  v

&#x20;              Chunker

&#x20;                  |

&#x20;                  v

&#x20;         Embedding Model

&#x20;      (all-MiniLM-L6-v2)

&#x20;                  |

&#x20;                  v

&#x20;            FAISS Index

&#x20;                  |

&#x20;                  |

User Question ------+

&#x20;      |

&#x20;      v

Question Embedding

&#x20;      |

&#x20;      v

&#x20;FAISS Similarity Search

&#x20;      |

&#x20;      v

Relevant Document Chunks

&#x20;      |

&#x20;      v

&#x20;Local Language Model

(Qwen2.5-0.5B-Instruct)

&#x20;      |

&#x20;      v

&#x20;Generated Answer

&#x20;      |

&#x20;      v

&#x20;Answer + Source References

```



\## Technology Stack



| Component | Technology |

|---|---|

| Programming Language | Python |

| User Interface | Streamlit |

| PDF Processing | PyMuPDF |

| Embeddings | Sentence Transformers |

| Embedding Model | all-MiniLM-L6-v2 |

| Vector Database | FAISS |

| Similarity Search | Cosine similarity using normalized embeddings |

| Language Model | Qwen2.5-0.5B-Instruct |

| Deep Learning Framework | PyTorch |

| Model Framework | Hugging Face Transformers |



\## Project Structure



```text

offline-rag-assistant/

│

├── app.py

│

├── data/

│   ├── documents/

│   └── vector\_store/

│

├── models/

│

├── src/

│   ├── pdf\_processor.py

│   ├── chunker.py

│   ├── embedder.py

│   ├── vector\_store.py

│   ├── llm.py

│   ├── rag\_pipeline.py

│   └── document\_manager.py

│

├── tests/

├── screenshots/

├── .gitignore

└── README.md

```



\## Installation



\### 1. Clone the repository



```bash

git clone https://github.com/YOUR\_USERNAME/offline-rag-assistant.git

cd offline-rag-assistant

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



Activate it on Windows:



```cmd

.venv\\Scripts\\activate

```



\### 3. Install dependencies



Install the dependencies listed in `requirements.txt`:



```bash

pip install -r requirements.txt

```



\### 4. Run the application



```bash

streamlit run app.py

```



Open the local application in your browser at:



```text

http://localhost:8501

```



\## How It Works



1\. Upload one or more PDF documents.

2\. The PDF processor extracts their text and page information.

3\. The chunker divides the extracted text into smaller sections.

4\. Sentence Transformers converts the chunks into numerical embeddings.

5\. FAISS stores the embeddings for efficient similarity search.

6\. When a question is submitted, the application converts it into an embedding.

7\. FAISS retrieves the most relevant document chunks.

8\. The local language model generates an answer using the retrieved context.

9\. The application displays the answer and its document sources.



\## Privacy and Local Processing



The application is designed to run locally without requiring paid AI APIs.



The language model and embedding model are downloaded from Hugging Face when first needed. An internet connection may therefore be required during initial setup. Once the required models are downloaded, inference can run locally.



Uploaded documents and the local vector database are stored on the user's machine and are not intended to be committed to this repository.



\## Current Limitations



\- Answer quality depends on the quality of PDF text extraction and document retrieval.

\- Scanned PDFs may require OCR support.

\- Small language models may struggle with complex tables and multi-step questions.

\- Model inference speed depends on available system resources.

\- Similarity scores are retrieval signals, not guaranteed measures of answer correctness.



\## Future Improvements



\- Hybrid search using semantic search and keyword-based retrieval.

\- Better handling of tables and structured PDF content.

\- OCR support for scanned documents.

\- Improved document management and deletion.

\- Conversation history and follow-up questions.

\- Retrieval evaluation and automated testing.

\- Support for additional document formats.



\## License



This project is intended as an open-source portfolio project. A license will be added once the project license is selected.

