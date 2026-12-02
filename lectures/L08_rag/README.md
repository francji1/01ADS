# Lecture 08: Retrieval-augmented generation (RAG)

One notebook. A small RAG system over real FJFI documents, built and measured step by step: why a language model
needs retrieval (closed-book answers about FJFI are confidently wrong); a test set of 100 Czech questions with known
answers and their location in the documents; from PDF text to chunks (cleaning, fixed windows vs. chunks along the
structure of the documents, the token limit of the embedding model, comparison at a fixed context budget); retrieval
with BM25 for Czech, dense vectors (multilingual-e5-small) and hybrid search; approximate nearest neighbours with FAISS
(IVF, HNSW); reranking with a cross-encoder (bge-reranker-v2-m3); generation with Qwen3.5-2B from numbered sources
with citations and the right to answer "Nevím"; evaluation of retrieval vs. answers (closed book, RAG with and
without the reranker, oracle context); a mini chat app in Gradio; a checklist for the semester project.

**Notebook (2026/27):** [01ADS_L08_RAG.ipynb](01ADS_L08_RAG.ipynb)
<a href="https://colab.research.google.com/github/francji1/01ADS/blob/main/lectures/L08_rag/01ADS_L08_RAG.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

In Colab choose *Runtime → Change runtime type → T4 GPU* and start with *Runtime → Run all*: with a GPU the first run
downloads about 7.5 GB of models and computes everything live (the evaluation generates 240 answers, several
minutes on a T4); without a GPU it downloads 2.2 GB, loads the reranker scores and generated answers from `outputs/`
and generates only a few answers live.

## Files

- `data/fjfi_pages.jsonl`: text of 173 pages extracted with PyMuPDF from two public documents,
  - *Studijní a zkušební řád pro studenty ČVUT*, XI. úplné znění (registered by MŠMT on 11 November 2025), all 28 pages,
    source <https://edu.fjfi.cvut.cz/edu/SZR/SZR_2025_11_11_uz11.pdf>;
  - *Bílá kniha FJFI ČVUT: Studijní programy 2026–2027* (© FJFI ČVUT v Praze, 2026), 145 of 178 pages (pages with
    staff directories and contact lists left out), source <https://edu.fjfi.cvut.cz/edu/BK/BK_aktualni.pdf>.

  Both PDFs were downloaded on 26 November 2026 (the White Book link always points to the current edition, so page
  links may not match later editions). The documents are used for teaching; the binding versions are those published
  by CTU and FJFI. Their texts remain the property of CTU / FJFI and are not covered by the licence of this
  repository; they are included only to make the lecture reproducible.
- `data/fjfi_questions.json`: 100 Czech questions written for this lecture (40 dev, 60 test; types fact, number,
  table, multi, unanswerable) with a gold answer, scoring keys and the verbatim evidence with its page.
- `outputs/`: results of the GPU run (chunking comparison, embeddings, reranker scores, generated answers), so that the
  notebook also runs on a CPU-only machine.

## Materials from previous years

- 2024/25 (in the git history): a RAG movie bot over TMDB movies,
  [L08_llm_user_guide/moviebot](https://github.com/francji1/01ADS/tree/c08d1b8/lectures/L08_llm_user_guide/moviebot),
  and a Flask chatbot over embedded documents,
  [L10_deployment](https://github.com/francji1/01ADS/tree/c08d1b8/lectures/L10_deployment).
