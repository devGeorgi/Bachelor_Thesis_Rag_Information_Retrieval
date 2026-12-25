import os
import warnings
import pandas as pd
import chromadb
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Απενεργοποίηση ενοχλητικών warnings
warnings.filterwarnings("ignore")

# 1. LOAD DATASET
print("Φόρτωση δεδομένων ειδήσεων (Dataset)...")
path = "labelled_newscatcher_dataset.csv"
pdf = pd.read_csv(path, sep=";")
pdf["id"] = pdf.index
pdf_subset = pdf.head(1000)

# 2. LLM SETUP
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
print(f"Φόρτωση του AI Μοντέλου: {model_id} (Αυτό θα πάρει λίγο χρόνο)...")
os.makedirs("cache", exist_ok=True)
tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir="./cache")
lm_model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir="./cache")

# 3. ΣΥΝΑΡΤΗΣΗ ΓΙΑ CHUNKING & CHROMADB
chroma_client = chromadb.Client()
collection_name = "my_news"

def build_chromadb(chunk_size, chunk_overlap):
    print(f"\n[Επεξεργασία] Δημιουργία RAG Database με Chunk Size: {chunk_size}, Overlap: {chunk_overlap}...")

    if len(chroma_client.list_collections()) > 0 and collection_name in [c.name for c in chroma_client.list_collections()]:
        chroma_client.delete_collection(name=collection_name)

    collection = chroma_client.create_collection(name=collection_name)

    def chunk_text(text, c_size, c_overlap):
        text = str(text)
        if len(text) <= c_size: return [text]
        step = c_size - c_overlap
        if step <= 0: return [text]
        return [text[i:i + c_size] for i in range(0, len(text), step)]

    candidate_cols = ["summary", "content", "title"]
    source_col = next((col for col in candidate_cols if col in pdf_subset.columns), "title")

    chunked_docs = []
    chunked_metas = []
    chunked_ids = []
    MAX_SOURCE_DOCS = 100

    for _, row in pdf_subset.head(MAX_SOURCE_DOCS).iterrows():
        chunks = chunk_text(row[source_col], chunk_size, chunk_overlap)
        topic = row["topic"] if "topic" in row else "UNKNOWN"

        for chunk_idx, chunk in enumerate(chunks):
            chunked_docs.append(chunk)
            chunked_metas.append({
                "topic": topic, "source_id": int(row["id"]),
                "chunk_size": chunk_size, "chunk_overlap": chunk_overlap
            })
            chunked_ids.append(f"id{len(chunked_ids)}")

    collection.add(documents=chunked_docs, metadatas=chunked_metas, ids=chunked_ids)
    print(f"✓ Η βάση ενημερώθηκε. Προστέθηκαν συνολικά {len(chunked_docs)} chunks.")
    return collection

current_chunk_size = 180
current_chunk_overlap = 40
collection = build_chromadb(current_chunk_size, current_chunk_overlap)

# 4. INTERACTIVE LOOP (CHATBOT & ΚΑΤΑΓΡΑΦΗ)
print("\n" + "="*60)
print("Το σύστημα RAG είναι Πανέτοιμο!")
print("Οι ερωτήσεις και οι απαντήσεις θα αποθηκεύονται αυτόματα στο 'text.txt'")
print("="*60)

# Αρχικοποίηση του αρχείου text.txt (ώστε να ξέρουμε πότε ξεκίνησε νέο πείραμα)
with open("text.txt", "a", encoding="utf-8") as f:
    f.write("\n" + "="*50 + "\n")
    f.write("ΝΕΑ ΣΥΝΕΔΡΙΑ ΠΕΙΡΑΜΑΤΩΝ (RAG EXPERIMENTS)\n")
    f.write("="*50 + "\n")

while True:
    print(f"\n--- Τρέχουσες Ρυθμίσεις: Chunk Size: {current_chunk_size} | Overlap: {current_chunk_overlap} ---")
    print("1. Κάνε ερώτηση στα ειδησεογραφικά κείμενα")
    print("2. Άλλαξε Chunk Size / Overlap (Για πειράματα)")
    print("3. Έξοδος")

    choice = input("Διάλεξε (1, 2 ή 3): ").strip()

    if choice == '3' or choice.lower() in ['exit', 'quit']:
        print("Τερματισμός... Το αρχείο 'text.txt' είναι έτοιμο να μου το στείλεις!")
        break

    elif choice == '2':
        try:
            new_size = int(input("Δώσε νέο Chunk Size (π.χ. 300): "))
            new_overlap = int(input("Δώσε νέο Overlap (π.χ. 50): "))
            current_chunk_size = new_size
            current_chunk_overlap = new_overlap
            collection = build_chromadb(current_chunk_size, current_chunk_overlap)
        except ValueError:
            print("Λάθος καταχώρηση. Πρέπει να βάλεις ακέραιο αριθμό.")

    elif choice == '1':
        question = input("\nΓράψε την ερώτησή σου: ").strip()
        if not question: continue

        print("\nΑναζήτηση chunks στο ChromaDB...")
        results = collection.query(query_texts=[question], n_results=10)

        docs = results.get("documents", [])
        if not docs or len(docs) == 0 or len(docs[0]) == 0:
            print("Δεν βρέθηκαν σχετικά chunks.")
            continue

        context = " ".join([f"[{i+1}] {chunk}" for i, chunk in enumerate(docs[0])])

        prompt = f"<|system|>\nAnswer the question based ONLY on the following context. If the context does not contain the answer, reply exactly with: 'I don't have enough information to answer this.' Do not try to guess. Provide a concise answer without follow-up questions.</s>\n<|user|>\nContext: {context}\n\nQuestion: {question}</s>\n<|assistant|>\n"

        inputs = tokenizer(prompt, return_tensors="pt").to(lm_model.device)

        print("Παραγωγή απάντησης από το LLM...")
        torch.manual_seed(42)

        output = lm_model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

        generated_text = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

        print("\n" + "-" * 50)
        print(f"ΑΠΑΝΤΗΣΗ: {generated_text}")
        print("-" * 50)

        # --- ΑΠΟΘΗΚΕΥΣΗ ΣΤΟ text.txt ---
        try:
            with open("text.txt", "a", encoding="utf-8") as f:
                f.write(f"\nΕρώτηση: {question}\n")
                f.write(f"Ρυθμίσεις: Chunk Size = {current_chunk_size}, Chunk Overlap = {current_chunk_overlap}\n")
                f.write("Retrieved Chunks:\n")
                for i, chunk in enumerate(docs[0]):
                    f.write(f"--- Chunk {i+1} ---\n{chunk}\n")
                f.write(f"\nΑπάντηση LLM:\n{generated_text}\n")
                f.write("-" * 60 + "\n")
            print("✓ Η ερώτηση και η απάντηση αποθηκεύτηκαν επιτυχώς στο 'text.txt'.")
        except Exception as e:
            print(f"Προέκυψε σφάλμα κατά την αποθήκευση στο αρχείο: {e}")

    else:
        print("Μη έγκυρη επιλογή. Πάτα 1, 2 ή 3.")