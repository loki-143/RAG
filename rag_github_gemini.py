import os
import sys
import tempfile
import shutil
import stat
import git
import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

import google.generativeai as genai


# ============ CONFIG ============
genai.configure(api_key="AIzaSyDC1lyV6CTg58qA9HC6UMOfRjuEx-hfz6E")
# ================================


def get_index_path(repo_url):
    repo_hash = hashlib.md5(repo_url.encode()).hexdigest()[:8]
    return f"faiss_index_{repo_hash}"


def remove_readonly(func, path, _):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def clone_repo(repo_url: str, target_dir: str):
    print(f"Cloning {repo_url} ...")
    git.Repo.clone_from(repo_url, target_dir)
    print("✅ Clone complete.")


def load_source_files(repo_path: str):
    extensions = [".java", ".cpp", ".cc", ".hpp", ".h", ".py", ".js", ".ts", ".tsx"]
    docs = []

    for root, _, files in os.walk(repo_path):
        for file in files:
            if any(file.endswith(ext) for ext in extensions):
                filepath = os.path.join(root, file)
                try:
                    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read()
                    docs.append(Document(page_content=text, metadata={"source": filepath}))
                except:
                    pass

    print(f"📄 Found {len(docs)} source files.")
    return docs


def split_docs(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    print(f"🔹 Total chunks: {len(chunks)}")
    return chunks


def build_vectorstore(docs, persist_path):
    print("⚙️ Building FAISS vectorstore...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(persist_path)
    print("✅ Vectorstore saved at:", persist_path)
    return vectorstore


def load_or_build_index(repo_url):
    index_path = get_index_path(repo_url)

    if os.path.exists(index_path):
        print("🧠 Loading existing FAISS index...")
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)

    tmpdir = tempfile.mkdtemp()

    try:
        clone_repo(repo_url, tmpdir)
        docs = load_source_files(tmpdir)
        chunks = split_docs(docs)
        return build_vectorstore(chunks, index_path)
    finally:
        shutil.rmtree(tmpdir, onerror=remove_readonly)



def ask_gemini_llm(question, context):
    model = genai.GenerativeModel("gemini-2.0-flash")

    prompt = f"""
You are a coding assistant. Use ONLY the provided code context.
If the answer is not found, say: "Not enough information in the codebase."

Context:
{context}

Question:
{question}

Answer:
    """
    print(prompt)
    resp = model.generate_content(prompt)
    return resp.text



def rag_answer(vectorstore, question):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    docs = retriever.invoke(question)

    context = "\n\n---\n\n".join([d.page_content for d in docs])

    return ask_gemini_llm(question, context)



def main():
    if len(sys.argv) < 2:
        print("Usage: python rag_github_gemini.py <github_repo_url>")
        sys.exit(1)

    repo_url = sys.argv[1]
    vectorstore = load_or_build_index(repo_url)

    print("\n🤖 Ask questions about the codebase (type 'exit' to quit):")
    while True:
        q = input("You: ")
        if q.lower() in ["exit", "quit"]:
            break

        ans = rag_answer(vectorstore, q)
        print("\nAI:", ans, "\n")


if __name__ == "__main__":
    main()
