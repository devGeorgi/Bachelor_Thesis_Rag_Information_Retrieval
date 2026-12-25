from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import re
import sys
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import chromadb
import pandas as pd
import torch
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from transformers import AutoModelForCausalLM, AutoTokenizer


REFUSAL_TEXT = "I don't have enough information to answer this."
PROMPT_VERSION = "headline_extraction_v5_hard_grounding_guard"
REQUIRED_COLUMNS = {"topic", "link", "domain", "published_date", "title", "lang"}
GROUNDING_STOPWORDS = {
    "a", "an", "and", "answer", "approximately", "are", "as", "at", "be",
    "been", "by", "direct", "does", "for", "from", "has", "have", "in",
    "into", "is", "it", "of", "on", "or", "question", "reported", "says",
    "set", "that", "the", "this", "to", "us", "usd", "was", "were", "with",
    "dollar", "dollars",
}
MANUAL_LABELS = {
    "1": "correct",
    "2": "partially_correct",
    "3": "incorrect_or_hallucination",
    "4": "correct_refusal",
}


@dataclass(frozen=True)
class ExperimentConfig:
    dataset_path: str
    sample_mode: str
    max_source_docs: int
    per_topic: int
    seed: int
    chunk_size: int
    chunk_overlap: int
    top_k: int
    distance_threshold: float | None
    embedding_model: str
    llm_model: str
    max_new_tokens: int
    grounding_guard_enabled: bool
    prompt_version: str
    chroma_path: str
    log_dir: str


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_collection_name(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._-")
    return cleaned[:63] if len(cleaned) >= 3 else f"rag_{cleaned}"


def append_csv(path: Path, fieldnames: list[str], row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def batched(values: list[Any], batch_size: int) -> Iterable[list[Any]]:
    for start in range(0, len(values), batch_size):
        yield values[start : start + batch_size]


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Χωρίζει κείμενο σε χαρακτήρες και όχι σε words/tokens."""
    text = str(text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    step = chunk_size - chunk_overlap
    if step <= 0:
        raise ValueError("Το chunk_overlap πρέπει να είναι μικρότερο από το chunk_size.")

    return [text[start : start + chunk_size] for start in range(0, len(text), step)]


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Δεν βρέθηκε το dataset: {path}\n"
            "Τοποθέτησε το script στον ίδιο φάκελο με το CSV ή χρησιμοποίησε --dataset."
        )

    frame = pd.read_csv(path, sep=";")
    missing_columns = REQUIRED_COLUMNS.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"Λείπουν στήλες από το dataset: {sorted(missing_columns)}")

    frame = frame.copy()
    frame["source_id"] = frame.index.astype(int)
    frame["title"] = frame["title"].fillna("").astype(str).str.strip()
    frame = frame.loc[frame["title"].ne("")].copy()
    return frame


def select_source_rows(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Επιλέγει είτε τις πρώτες Ν γραμμές είτε ισορροπημένο δείγμα ανά topic."""
    if args.sample_mode == "first":
        selected = frame.head(args.max_source_docs).copy()
    else:
        groups: list[pd.DataFrame] = []
        for _, group in frame.groupby("topic", sort=True):
            count = min(args.per_topic, len(group))
            groups.append(group.sample(n=count, random_state=args.seed))
        selected = pd.concat(groups, ignore_index=False)
        selected = selected.sample(frac=1.0, random_state=args.seed)

    if selected.empty:
        raise ValueError("Η επιλογή δεδομένων δεν επέστρεψε καμία εγγραφή.")
    return selected.reset_index(drop=True)


def make_collection_name(args: argparse.Namespace, source_count: int) -> str:
    return safe_collection_name(
        f"news_{args.sample_mode}_n{source_count}_s{args.seed}_"
        f"cs{args.chunk_size}_ov{args.chunk_overlap}"
    )


def build_or_load_collection(
    client: chromadb.ClientAPI,
    embedding_function: SentenceTransformerEmbeddingFunction,
    selected: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[Any, dict[str, Any]]:
    collection_name = make_collection_name(args, len(selected))
    existing_names = {collection.name for collection in client.list_collections()}

    if collection_name in existing_names and args.reuse_index:
        collection = client.get_collection(
            name=collection_name,
            embedding_function=embedding_function,
        )
        return collection, {
            "event": "index_reused",
            "timestamp_utc": utc_now(),
            "collection_name": collection_name,
            "source_document_count": len(selected),
            "chunk_count": collection.count(),
            "index_time_ms": 0.0,
            "topic_counts": dict(Counter(selected["topic"].astype(str))),
        }

    if collection_name in existing_names:
        client.delete_collection(collection_name)

    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_function,
        metadata={"hnsw:space": "cosine"},
    )

    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    identifiers: list[str] = []

    for row in selected.itertuples(index=False):
        chunks = chunk_text(row.title, args.chunk_size, args.chunk_overlap)
        for chunk_index, chunk in enumerate(chunks):
            identifiers.append(f"src{int(row.source_id)}_chunk{chunk_index}")
            documents.append(chunk)
            metadatas.append(
                {
                    "source_id": int(row.source_id),
                    "chunk_index": int(chunk_index),
                    "topic": str(row.topic),
                    "domain": str(row.domain),
                    "published_date": str(row.published_date),
                    "link": str(row.link),
                    "chunk_size_chars": int(args.chunk_size),
                    "chunk_overlap_chars": int(args.chunk_overlap),
                }
            )

    started = time.perf_counter()
    batch_size = 256
    for id_batch, document_batch, metadata_batch in zip(
        batched(identifiers, batch_size),
        batched(documents, batch_size),
        batched(metadatas, batch_size),
    ):
        collection.add(
            ids=id_batch,
            documents=document_batch,
            metadatas=metadata_batch,
        )
    index_time_ms = (time.perf_counter() - started) * 1000

    return collection, {
        "event": "index_built",
        "timestamp_utc": utc_now(),
        "collection_name": collection_name,
        "source_document_count": len(selected),
        "chunk_count": len(documents),
        "index_time_ms": round(index_time_ms, 3),
        "topic_counts": dict(Counter(selected["topic"].astype(str))),
        "title_length_chars": {
            "minimum": int(selected["title"].str.len().min()),
            "mean": round(float(selected["title"].str.len().mean()), 3),
            "median": round(float(selected["title"].str.len().median()), 3),
            "maximum": int(selected["title"].str.len().max()),
        },
    }


def load_language_model(args: argparse.Namespace) -> tuple[Any, Any, str]:
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.llm_model, cache_dir=str(cache_dir))
    model = AutoModelForCausalLM.from_pretrained(args.llm_model, cache_dir=str(cache_dir))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device


def build_prompt(tokenizer: Any, question: str, context: str) -> str:
    system_message = (
        "You answer questions using ONLY the supplied news headlines. "
        "Return only the shortest exact answer span copied from the best matching headline. "
        "Preserve exact years, dates, names, quantities, and units. "
        "Do not repeat or quote the question or headline. Do not explain your answer. "
        "Do not write phrases such as 'the question asks' or 'the headline says'. "
        "Your answer must normally contain no more than twelve words. "
        f"Only when none of the headlines contains the answer, reply exactly with: "
        f"'{REFUSAL_TEXT}' Do not use outside knowledge and do not guess."
    )
    user_message = f"Context:\n{context}\n\nQuestion: {question}"
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

    if getattr(tokenizer, "chat_template", None):
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return rendered + "Direct answer: "

    return (
        f"<|system|>\n{system_message}</s>\n"
        f"<|user|>\n{user_message}</s>\n<|assistant|>\nDirect answer: "
    )


def generate_answer(
    tokenizer: Any,
    model: Any,
    device: str,
    prompt: str,
    args: argparse.Namespace,
) -> tuple[str, int, int, float]:
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=args.max_input_tokens,
    ).to(device)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    started = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **encoded,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    generation_time_ms = (time.perf_counter() - started) * 1000

    input_token_count = int(encoded["input_ids"].shape[-1])
    generated_tokens = output[0][input_token_count:]
    raw_answer = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    nonempty_lines = [line.strip() for line in raw_answer.splitlines() if line.strip()]
    answer = nonempty_lines[0] if nonempty_lines else raw_answer
    answer = re.sub(
        r"^(?:direct answer|answer|response)\s*:\s*",
        "",
        answer,
        flags=re.IGNORECASE,
    ).strip()
    return answer, input_token_count, int(generated_tokens.shape[-1]), generation_time_ms


def _grounding_tokens(text: str) -> tuple[set[str], set[str]]:
    """Επιστρέφει κανονικοποιημένους αριθμούς και λέξεις για έλεγχο τεκμηρίωσης."""
    raw_tokens = re.findall(r"\d+(?:[.,]\d+)*|[a-zA-Z]+", text.casefold())
    numbers: set[str] = set()
    words: set[str] = set()
    for token in raw_tokens:
        if token[0].isdigit():
            numbers.add(token.replace(",", ""))
            continue
        normalized = token[:-1] if len(token) > 3 and token.endswith("s") else token
        if normalized not in GROUNDING_STOPWORDS:
            words.add(normalized)
    return numbers, words


def _candidate_is_grounded(candidate: str, context: str) -> tuple[bool, float, str]:
    answer_numbers, answer_words = _grounding_tokens(candidate)
    context_numbers, context_words = _grounding_tokens(context)

    unsupported_numbers = sorted(answer_numbers.difference(context_numbers))
    if unsupported_numbers:
        return False, 0.0, "unsupported_numbers:" + ",".join(unsupported_numbers)

    if not answer_words:
        if answer_numbers:
            return True, 1.0, "numbers_supported"
        return False, 0.0, "no_checkable_content"

    overlap = answer_words.intersection(context_words)
    overlap_score = len(overlap) / len(answer_words)
    if not overlap or overlap_score < 0.60:
        return False, overlap_score, "insufficient_lexical_support"
    return True, overlap_score, "supported_by_context"


def enforce_hard_grounding(answer: str, context: str) -> tuple[str, bool, float, str]:
    """Δεν επιτρέπει απάντηση που δεν στηρίζεται ρητά στον ανακτημένο τίτλο."""
    cleaned = " ".join(answer.split()).strip()
    cleaned = re.sub(r"^\s*\d+[.)]\s*", "", cleaned)
    if cleaned == REFUSAL_TEXT:
        return cleaned, True, 1.0, "model_refusal"

    contradiction_phrases = (
        "does not mention", "does not contain", "does not provide",
        "not enough information", "cannot be answered", "can't be answered",
        "the question asks", "the headline says",
    )
    if any(phrase in cleaned.casefold() for phrase in contradiction_phrases):
        return REFUSAL_TEXT, False, 0.0, "contradictory_or_meta_answer"

    without_parentheses = re.sub(r"\([^)]*\)", "", cleaned).strip(" .")
    candidates = [without_parentheses]
    first_clause = re.split(r"(?<=[.!?;])\s+", without_parentheses, maxsplit=1)[0]
    first_clause = first_clause.strip(" .;:!?-")
    if first_clause and first_clause not in candidates:
        candidates.append(first_clause)

    best_score = 0.0
    best_reason = "unsupported_answer"
    for candidate in candidates:
        grounded, score, reason = _candidate_is_grounded(candidate, context)
        if grounded:
            return candidate, True, score, reason
        if score >= best_score:
            best_score = score
            best_reason = reason
    return REFUSAL_TEXT, False, best_score, best_reason


def retrieve(collection: Any, question: str, top_k: int) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()
    result = collection.query(
        query_texts=[question],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    retrieval_time_ms = (time.perf_counter() - started) * 1000

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    ids = result.get("ids", [[]])[0]

    retrieved: list[dict[str, Any]] = []
    for rank, (identifier, document, metadata, distance) in enumerate(
        zip(ids, documents, metadatas, distances),
        start=1,
    ):
        retrieved.append(
            {
                "rank": rank,
                "chunk_id": identifier,
                "document": document,
                "metadata": metadata or {},
                "cosine_distance": float(distance),
            }
        )
    return retrieved, retrieval_time_ms


def prompt_manual_label() -> str:
    print("\nΠροαιρετική ανθρώπινη αξιολόγηση:")
    print("1. Σωστή απάντηση")
    print("2. Μερικώς σωστή")
    print("3. Λανθασμένη / παραίσθηση")
    print("4. Σωστή άρνηση απάντησης")
    value = input("Αξιολόγηση (Enter για παράλειψη): ").strip()
    return MANUAL_LABELS.get(value, "")


def log_query(
    log_dir: Path,
    session_id: str,
    query_record: dict[str, Any],
    retrieved: list[dict[str, Any]],
) -> None:
    append_jsonl(log_dir / "events.jsonl", query_record)

    query_fields = [
        "timestamp_utc",
        "session_id",
        "query_id",
        "question_type",
        "question",
        "answer",
        "manual_label",
        "refusal_exact_match",
        "decision_source",
        "sample_mode",
        "source_document_count",
        "chunk_count",
        "chunk_size_chars",
        "chunk_overlap_chars",
        "top_k",
        "distance_threshold",
        "top1_distance",
        "mean_retrieved_distance",
        "retrieval_time_ms",
        "generation_time_ms",
        "total_time_ms",
        "input_tokens",
        "output_tokens",
        "embedding_model",
        "llm_model",
        "collection_name",
    ]
    append_csv(log_dir / "queries.csv", query_fields, query_record)

    retrieval_fields = [
        "timestamp_utc",
        "session_id",
        "query_id",
        "question",
        "rank",
        "chunk_id",
        "cosine_distance",
        "document",
        "source_id",
        "topic",
        "domain",
        "published_date",
        "link",
        "chunk_index",
    ]
    for item in retrieved:
        metadata = item["metadata"]
        append_csv(
            log_dir / "retrievals.csv",
            retrieval_fields,
            {
                "timestamp_utc": query_record["timestamp_utc"],
                "session_id": session_id,
                "query_id": query_record["query_id"],
                "question": query_record["question"],
                "rank": item["rank"],
                "chunk_id": item["chunk_id"],
                "cosine_distance": round(item["cosine_distance"], 8),
                "document": item["document"],
                "source_id": metadata.get("source_id", ""),
                "topic": metadata.get("topic", ""),
                "domain": metadata.get("domain", ""),
                "published_date": metadata.get("published_date", ""),
                "link": metadata.get("link", ""),
                "chunk_index": metadata.get("chunk_index", ""),
            },
        )


def print_retrieved(retrieved: list[dict[str, Any]]) -> None:
    print("\nΑνακτημένα αποτελέσματα:")
    for item in retrieved:
        metadata = item["metadata"]
        print(
            f"[{item['rank']}] distance={item['cosine_distance']:.4f} | "
            f"topic={metadata.get('topic', 'UNKNOWN')} | {item['document']}"
        )


def run_query(
    question: str,
    question_type: str,
    collection: Any,
    index_info: dict[str, Any],
    tokenizer: Any,
    model: Any,
    device: str,
    args: argparse.Namespace,
    session_id: str,
) -> dict[str, Any] | None:
    total_started = time.perf_counter()
    retrieved, retrieval_time_ms = retrieve(collection, question, args.top_k)
    if not retrieved:
        print("Δεν ανακτήθηκαν αποτελέσματα.")
        return None

    print_retrieved(retrieved)
    distances = [item["cosine_distance"] for item in retrieved]
    top1_distance = distances[0]

    threshold_triggered = (
        args.distance_threshold is not None and top1_distance > args.distance_threshold
    )
    if threshold_triggered:
        answer = REFUSAL_TEXT
        raw_llm_answer = ""
        input_tokens = 0
        output_tokens = 0
        generation_time_ms = 0.0
        decision_source = "distance_threshold"
        grounding_passed = None
        grounding_overlap_score = None
        grounding_reason = "not_evaluated_threshold_refusal"
    else:
        context = "\n".join(
            f"[{item['rank']}] {item['document']}" for item in retrieved
        )
        grounding_context = "\n".join(
            str(item["document"]) for item in retrieved
        )
        prompt = build_prompt(tokenizer, question, context)
        raw_llm_answer, input_tokens, output_tokens, generation_time_ms = generate_answer(
            tokenizer, model, device, prompt, args
        )
        if args.grounding_guard:
            answer, grounding_passed, grounding_overlap_score, grounding_reason = (
                enforce_hard_grounding(raw_llm_answer, grounding_context)
            )
            if answer == REFUSAL_TEXT and raw_llm_answer != REFUSAL_TEXT:
                decision_source = "hard_grounding_guard"
            elif answer != raw_llm_answer:
                decision_source = "grounding_guard_sanitized"
            elif raw_llm_answer == REFUSAL_TEXT:
                decision_source = "llm_refusal"
            else:
                decision_source = "llm_grounded"
        else:
            answer = raw_llm_answer
            grounding_passed = None
            grounding_overlap_score = None
            grounding_reason = "guard_disabled"
            decision_source = "llm_guard_disabled"

    total_time_ms = (time.perf_counter() - total_started) * 1000
    print("\n" + "-" * 60)
    print(f"ΑΠΑΝΤΗΣΗ: {answer}")
    print(
        f"Retrieval: {retrieval_time_ms:.1f} ms | "
        f"Generation: {generation_time_ms:.1f} ms | "
        f"Top-1 distance: {top1_distance:.4f}"
    )
    print("-" * 60)

    manual_label = prompt_manual_label() if args.manual_evaluation else ""
    query_id = str(uuid.uuid4())
    timestamp = utc_now()
    query_record: dict[str, Any] = {
        "event": "query",
        "timestamp_utc": timestamp,
        "session_id": session_id,
        "query_id": query_id,
        "question_type": question_type,
        "question": question,
        "answer": answer,
        "raw_llm_answer": raw_llm_answer,
        "manual_label": manual_label,
        "refusal_exact_match": answer.strip() == REFUSAL_TEXT,
        "decision_source": decision_source,
        "grounding_guard_enabled": args.grounding_guard,
        "grounding_passed": grounding_passed,
        "grounding_overlap_score": grounding_overlap_score,
        "grounding_reason": grounding_reason,
        "sample_mode": args.sample_mode,
        "source_document_count": index_info["source_document_count"],
        "chunk_count": index_info["chunk_count"],
        "chunk_size_chars": args.chunk_size,
        "chunk_overlap_chars": args.chunk_overlap,
        "top_k": args.top_k,
        "distance_threshold": args.distance_threshold,
        "top1_distance": round(top1_distance, 8),
        "mean_retrieved_distance": round(sum(distances) / len(distances), 8),
        "retrieval_time_ms": round(retrieval_time_ms, 3),
        "generation_time_ms": round(generation_time_ms, 3),
        "total_time_ms": round(total_time_ms, 3),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "embedding_model": args.embedding_model,
        "llm_model": args.llm_model,
        "prompt_version": PROMPT_VERSION,
        "collection_name": index_info["collection_name"],
        "retrieved": retrieved,
    }
    log_query(Path(args.log_dir), session_id, query_record, retrieved)
    print(f"Η εκτέλεση καταγράφηκε στον φάκελο: {Path(args.log_dir).resolve()}")
    return query_record


def run_batch_evaluation(
    questions_path: Path,
    collection: Any,
    index_info: dict[str, Any],
    tokenizer: Any,
    model: Any,
    device: str,
    args: argparse.Namespace,
    session_id: str,
) -> Path:
    questions = pd.read_csv(questions_path)
    required = {
        "question_id",
        "question_type",
        "question",
        "ground_truth_source_id",
        "expected_answer",
        "is_out_of_domain",
    }
    missing = required.difference(questions.columns)
    if missing:
        raise ValueError(f"Λείπουν στήλες από το questions CSV: {sorted(missing)}")

    previous_manual_setting = args.manual_evaluation
    args.manual_evaluation = False
    results: list[dict[str, Any]] = []

    try:
        for position, row in enumerate(questions.itertuples(index=False), start=1):
            print("\n" + "#" * 64)
            print(f"Batch question {position}/{len(questions)} | ID: {row.question_id}")
            print("#" * 64)
            record = run_query(
                question=str(row.question),
                question_type=str(row.question_type),
                collection=collection,
                index_info=index_info,
                tokenizer=tokenizer,
                model=model,
                device=device,
                args=args,
                session_id=session_id,
            )
            if record is None:
                continue

            is_out_of_domain = str(row.is_out_of_domain).strip().lower() in {
                "1",
                "true",
                "yes",
            }
            ground_truth = "" if pd.isna(row.ground_truth_source_id) else str(
                int(float(row.ground_truth_source_id))
            )
            expected_answer = "" if pd.isna(row.expected_answer) else str(
                row.expected_answer
            ).strip()
            expected_alternatives = [
                value.strip()
                for value in expected_answer.split("|")
                if value.strip()
            ]

            retrieved_source_ids = {
                str(item["metadata"].get("source_id", ""))
                for item in record["retrieved"]
            }
            retrieval_hit = (
                None if is_out_of_domain else ground_truth in retrieved_source_ids
            )
            normalized_retrieved_documents = [
                " ".join(str(item.get("document", "")).split()).casefold()
                for item in record["retrieved"]
            ]
            retrieval_evidence_support = (
                None
                if is_out_of_domain or not expected_alternatives
                else any(
                    alternative.casefold() in document
                    for alternative in expected_alternatives
                    for document in normalized_retrieved_documents
                )
            )
            normalized_answer = " ".join(record["answer"].split()).casefold()
            raw_expected_answer_match = (
                None
                if is_out_of_domain or not expected_answer
                else any(
                    value.casefold() in normalized_answer
                    for value in expected_alternatives
                )
            )
            contradiction_phrases = (
                "does not mention",
                "does not contain",
                "does not provide",
                "not enough information",
                "cannot be answered",
                "can't be answered",
                "the question asks",
                "the headline says",
            )
            contradiction_detected = (
                None
                if is_out_of_domain
                else any(phrase in normalized_answer for phrase in contradiction_phrases)
            )
            answer_word_count = len(record["answer"].split())
            expected_answer_match = (
                None
                if is_out_of_domain
                else bool(
                    raw_expected_answer_match
                    and not contradiction_detected
                    and answer_word_count <= 20
                )
            )
            correct_refusal = (
                record["answer"].strip() == REFUSAL_TEXT if is_out_of_domain else None
            )
            automatic_success = (
                bool(correct_refusal)
                if is_out_of_domain
                else bool(retrieval_evidence_support and expected_answer_match)
            )

            results.append(
                {
                    "question_id": row.question_id,
                    "question_type": row.question_type,
                    "question": row.question,
                    "is_out_of_domain": is_out_of_domain,
                    "ground_truth_source_id": ground_truth,
                    "expected_answer": expected_answer,
                    "answer": record["answer"],
                    "raw_llm_answer": record["raw_llm_answer"],
                    "retrieval_hit_at_k": retrieval_hit,
                    "retrieval_evidence_support_at_k": retrieval_evidence_support,
                    "raw_expected_answer_match": raw_expected_answer_match,
                    "expected_answer_match": expected_answer_match,
                    "contradiction_detected": contradiction_detected,
                    "answer_word_count": answer_word_count,
                    "correct_refusal": correct_refusal,
                    "automatic_success": automatic_success,
                    "decision_source": record["decision_source"],
                    "grounding_passed": record["grounding_passed"],
                    "grounding_overlap_score": record["grounding_overlap_score"],
                    "grounding_reason": record["grounding_reason"],
                    "top1_distance": record["top1_distance"],
                    "retrieval_time_ms": record["retrieval_time_ms"],
                    "generation_time_ms": record["generation_time_ms"],
                    "total_time_ms": record["total_time_ms"],
                    "query_log_id": record["query_id"],
                }
            )
    finally:
        args.manual_evaluation = previous_manual_setting

    result_path = Path(args.log_dir) / f"batch_results_{session_id}.csv"
    pd.DataFrame(results).to_csv(result_path, index=False, encoding="utf-8-sig")

    result_frame = pd.DataFrame(results)
    in_domain = result_frame.loc[~result_frame["is_out_of_domain"]]
    out_of_domain = result_frame.loc[result_frame["is_out_of_domain"]]
    summary = {
        "session_id": session_id,
        "created_utc": utc_now(),
        "questions_file": str(questions_path),
        "question_count": len(result_frame),
        "in_domain_count": len(in_domain),
        "out_of_domain_count": len(out_of_domain),
        "retrieval_hit_at_k": (
            round(float(in_domain["retrieval_hit_at_k"].mean()), 6)
            if len(in_domain)
            else None
        ),
        "retrieval_evidence_support_at_k": (
            round(float(in_domain["retrieval_evidence_support_at_k"].mean()), 6)
            if len(in_domain)
            else None
        ),
        "in_domain_expected_answer_rate": (
            round(float(in_domain["expected_answer_match"].mean()), 6)
            if len(in_domain)
            else None
        ),
        "out_of_domain_correct_refusal_rate": (
            round(float(out_of_domain["correct_refusal"].mean()), 6)
            if len(out_of_domain)
            else None
        ),
        "overall_automatic_success_rate": (
            round(float(result_frame["automatic_success"].mean()), 6)
            if len(result_frame)
            else None
        ),
        "mean_retrieval_time_ms": round(
            float(result_frame["retrieval_time_ms"].mean()), 3
        ),
        "mean_generation_time_ms": round(
            float(result_frame["generation_time_ms"].mean()), 3
        ),
        "sample_mode": args.sample_mode,
        "max_source_docs": args.max_source_docs,
        "per_topic": args.per_topic,
        "seed": args.seed,
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "top_k": args.top_k,
        "distance_threshold": args.distance_threshold,
        "embedding_model": args.embedding_model,
        "llm_model": args.llm_model,
        "max_new_tokens": args.max_new_tokens,
        "grounding_guard_enabled": args.grounding_guard,
        "prompt_version": PROMPT_VERSION,

    }
    write_json(Path(args.log_dir) / f"batch_summary_{session_id}.json", summary)
    return result_path


def make_session_record(
    session_id: str,
    config: ExperimentConfig,
    index_info: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    return {
        "event": "session_started",
        "timestamp_utc": utc_now(),
        "session_id": session_id,
        "config": asdict(config),
        "index": index_info,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "device": device,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch_version": torch.__version__,
            "pandas_version": pd.__version__,
            "chromadb_version": getattr(chromadb, "__version__", "unknown"),
        },
    }


def write_session_summary(log_dir: Path, session_id: str) -> Path | None:
    """Υπολογίζει μόνο μετρικές που υποστηρίζονται από τα καταγεγραμμένα δεδομένα."""
    queries_path = log_dir / "queries.csv"
    if not queries_path.exists():
        return None

    queries = pd.read_csv(queries_path)
    queries = queries.loc[queries["session_id"].astype(str).eq(session_id)].copy()
    if queries.empty:
        return None

    labels = queries["manual_label"].fillna("").astype(str)
    labeled = queries.loc[labels.ne("")].copy()
    label_counts = dict(Counter(labels.loc[labels.ne("")]))
    labeled_count = len(labeled)

    correct_count = label_counts.get("correct", 0) + label_counts.get(
        "correct_refusal", 0
    )
    incorrect_count = label_counts.get("incorrect_or_hallucination", 0)

    summary = {
        "session_id": session_id,
        "created_utc": utc_now(),
        "query_count": len(queries),
        "manually_labeled_count": labeled_count,
        "manual_label_counts": label_counts,
        "manual_correct_rate": (
            round(correct_count / labeled_count, 6) if labeled_count else None
        ),
        "manual_hallucination_or_error_rate": (
            round(incorrect_count / labeled_count, 6) if labeled_count else None
        ),
        "exact_refusal_rate": round(
            queries["refusal_exact_match"]
            .astype(str)
            .str.lower()
            .eq("true")
            .mean(),
            6,
        ),
        "mean_top1_cosine_distance": round(float(queries["top1_distance"].mean()), 6),
        "mean_retrieval_time_ms": round(float(queries["retrieval_time_ms"].mean()), 3),
        "mean_generation_time_ms": round(float(queries["generation_time_ms"].mean()), 3),
        "mean_total_time_ms": round(float(queries["total_time_ms"].mean()), 3),
        "note": (
            "Precision@k, Recall@k και Hit@k δεν υπολογίζονται ακόμη, επειδή "
            "απαιτούν σύνολο ερωτήσεων με χειροκίνητα ground-truth source IDs."
        ),
    }

    summary_path = log_dir / f"summary_{session_id}.json"
    write_json(summary_path, summary)
    return summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG πάνω στο Topic Labeled News Dataset με πειραματικά logs."
    )
    parser.add_argument(
        "--dataset",
        default="labelled_newscatcher_dataset.csv",
        help="Διαδρομή προς το CSV dataset.",
    )
    parser.add_argument(
        "--sample-mode",
        choices=["stratified", "first"],
        default="stratified",
        help="stratified: ίσο δείγμα ανά topic, first: οι πρώτες Ν γραμμές.",
    )
    parser.add_argument("--max-source-docs", type=int, default=100)
    parser.add_argument("--per-topic", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=180)
    parser.add_argument("--chunk-overlap", type=int, default=40)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=None,
        help="Προαιρετικό cosine-distance threshold. Χαμηλότερη απόσταση σημαίνει μεγαλύτερη ομοιότητα.",
    )
    parser.add_argument("--embedding-model", default="all-MiniLM-L6-v2")
    parser.add_argument("--llm-model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--cache-dir", default="cache")
    parser.add_argument("--chroma-path", default="chroma_data")
    parser.add_argument("--log-dir", default="experiment_logs")
    parser.add_argument(
        "--questions-file",
        default=None,
        help="Προαιρετικό CSV ερωτήσεων για αυτόματη batch αξιολόγηση.",
    )
    parser.add_argument(
        "--reuse-index",
        action="store_true",
        help="Χρησιμοποίησε υπάρχον ευρετήριο με τις ίδιες ρυθμίσεις.",
    )
    parser.add_argument(
        "--no-manual-evaluation",
        dest="manual_evaluation",
        action="store_false",
        help="Μην ζητάς χειροκίνητη αξιολόγηση μετά από κάθε απάντηση.",
    )
    parser.add_argument(
        "--no-grounding-guard",
        dest="grounding_guard",
        action="store_false",
        help="Απενεργοποιεί τον αυστηρό μετα-έλεγχο τεκμηρίωσης (μόνο για ablation).",
    )
    parser.set_defaults(manual_evaluation=True, grounding_guard=True)
    args = parser.parse_args()

    if args.chunk_size <= 0:
        parser.error("Το --chunk-size πρέπει να είναι θετικό.")
    if args.chunk_overlap < 0 or args.chunk_overlap >= args.chunk_size:
        parser.error("Το --chunk-overlap πρέπει να είναι >= 0 και μικρότερο από το chunk-size.")
    if args.top_k <= 0:
        parser.error("Το --top-k πρέπει να είναι θετικό.")
    if args.max_source_docs <= 0 or args.per_topic <= 0:
        parser.error("Τα μεγέθη δείγματος πρέπει να είναι θετικά.")
    return args


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    dataset_path = Path(args.dataset).expanduser().resolve()
    chroma_path = Path(args.chroma_path).expanduser().resolve()
    log_dir = Path(args.log_dir).expanduser().resolve()
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    args.dataset = str(dataset_path)
    args.chroma_path = str(chroma_path)
    args.log_dir = str(log_dir)
    args.cache_dir = str(cache_dir)

    os.environ.setdefault(
        "SENTENCE_TRANSFORMERS_HOME",
        str(cache_dir / "sentence_transformers"),
    )

    print("Φόρτωση και έλεγχος dataset...")
    frame = load_dataset(dataset_path)
    selected = select_source_rows(frame, args)
    print(
        f"Συνολικό dataset: {len(frame):,} τίτλοι | "
        f"Πειραματικό δείγμα: {len(selected):,} τίτλοι"
    )
    print("Κατανομή δείγματος:", dict(Counter(selected["topic"].astype(str))))

    print(f"Φόρτωση embedding model: {args.embedding_model}")
    embedding_device = "cuda" if torch.cuda.is_available() else "cpu"
    embedding_function = SentenceTransformerEmbeddingFunction(
        model_name=args.embedding_model,
        device=embedding_device,
    )

    chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_path))
    collection, index_info = build_or_load_collection(
        client, embedding_function, selected, args
    )
    print(
        f"Συλλογή: {index_info['collection_name']} | "
        f"Chunks: {index_info['chunk_count']:,} | "
        f"Index time: {index_info['index_time_ms']:.1f} ms"
    )

    print(f"Φόρτωση παραγωγικού μοντέλου: {args.llm_model}")
    tokenizer, model, device = load_language_model(args)
    print(f"Μοντέλο έτοιμο σε συσκευή: {device}")

    config = ExperimentConfig(
        dataset_path=str(dataset_path),
        sample_mode=args.sample_mode,
        max_source_docs=args.max_source_docs,
        per_topic=args.per_topic,
        seed=args.seed,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
        distance_threshold=args.distance_threshold,
        embedding_model=args.embedding_model,
        llm_model=args.llm_model,
        max_new_tokens=args.max_new_tokens,
        grounding_guard_enabled=args.grounding_guard,
        prompt_version=PROMPT_VERSION,
        chroma_path=str(chroma_path),
        log_dir=str(log_dir),
    )
    session_id = str(uuid.uuid4())
    session_record = make_session_record(session_id, config, index_info, device)
    write_json(log_dir / f"session_{session_id}.json", session_record)
    append_jsonl(log_dir / "events.jsonl", session_record)

    if args.questions_file:
        questions_path = Path(args.questions_file).expanduser().resolve()
        print(f"\nΈναρξη batch αξιολόγησης από: {questions_path}")
        result_path = run_batch_evaluation(
            questions_path=questions_path,
            collection=collection,
            index_info=index_info,
            tokenizer=tokenizer,
            model=model,
            device=device,
            args=args,
            session_id=session_id,
        )
        write_session_summary(log_dir, session_id)
        print("\nΗ batch αξιολόγηση ολοκληρώθηκε.")
        print("Αποτελέσματα:")
        print(result_path)
        return

    print("\n" + "=" * 64)
    print("Το σύστημα είναι έτοιμο.")
    print("Πληκτρολόγησε exit για τερματισμό.")
    print("=" * 64)

    while True:
        question = input("\nΕρώτηση: ").strip()
        if question.lower() in {"exit", "quit", "3"}:
            break
        if not question:
            continue

        question_type = input(
            "Τύπος ερώτησης (fact / summary / out-of-domain / other): "
        ).strip()
        run_query(
            question=question,
            question_type=question_type,
            collection=collection,
            index_info=index_info,
            tokenizer=tokenizer,
            model=model,
            device=device,
            args=args,
            session_id=session_id,
        )

    summary_path = write_session_summary(log_dir, session_id)
    print("\nΤερματισμός. Τα πειραματικά αρχεία βρίσκονται στο:")
    print(log_dir)
    if summary_path is not None:
        print("Σύνοψη συνεδρίας:")
        print(summary_path)


if __name__ == "__main__":
    main()
