"""Document ingestion, chunking, and hybrid retrieval engine."""

import os
import re
import csv
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class DocumentChunk:
    """Represents a discrete indexed text chunk with metadata."""
    def __init__(
        self,
        chunk_id: str,
        source: str,
        text: str,
        section: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.chunk_id = chunk_id
        self.source = source
        self.text = text
        self.section = section or "General"
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "section": self.section,
            "text": self.text,
            "metadata": self.metadata,
        }


class DocumentStore:
    """Loads, chunks, and indexes a folder of diverse documents."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.raw_documents: Dict[str, str] = {}
        self.chunks: List[DocumentChunk] = []
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.tabular_catalogs: Dict[str, List[Dict[str, str]]] = {}

    def load_directory(self, dir_path: str) -> int:
        """Loads all supported documents from the target directory."""
        if not os.path.isdir(dir_path):
            raise ValueError(f"Directory not found: {dir_path}")

        loaded_count = 0
        for root, _, files in os.walk(dir_path):
            for file in sorted(files):
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, dir_path)
                ext = os.path.splitext(file)[1].lower()

                if ext in [".txt", ".md", ".markdown"]:
                    with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read()
                    self.raw_documents[rel_path] = text
                    loaded_count += 1
                elif ext == ".csv":
                    text, rows = self._parse_csv(full_path)
                    self.raw_documents[rel_path] = text
                    self.tabular_catalogs[rel_path] = rows
                    loaded_count += 1
                elif ext == ".pdf":
                    text = self._parse_pdf(full_path)
                    self.raw_documents[rel_path] = text
                    loaded_count += 1

        self.rebuild_index()
        return loaded_count

    def _parse_csv(self, file_path: str) -> Tuple[str, List[Dict[str, str]]]:
        """Parses CSV into both searchable text chunks and structured rows."""
        rows: List[Dict[str, str]] = []
        text_lines: List[str] = []
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            for row in reader:
                rows.append(row)
                row_repr = ", ".join(f"{k}: {v}" for k, v in row.items() if v)
                text_lines.append(f"Row item: {row_repr}")
        text = f"Dataset columns: {', '.join(fieldnames)}\n" + "\n".join(text_lines)
        return text, rows

    def _parse_pdf(self, file_path: str) -> str:
        """Lightweight PDF text extractor using binary stream extraction or pypdf."""
        try:
            import pypdf
            reader = pypdf.PdfReader(file_path)
            extracted = []
            for page in reader.pages:
                txt = page.extract_text()
                if txt:
                    extracted.append(txt)
            if extracted:
                return "\n\n".join(extracted)
        except Exception:
            pass

        # Robust binary stream regex fallback for raw PDF text objects
        try:
            with open(file_path, "rb") as f:
                content = f.read().decode("latin1", errors="ignore")
            # Extract text enclosed between BT and ET operators
            text_blocks = re.findall(r"\((.*?)\)\s*Tj", content)
            if text_blocks:
                return " ".join(text_blocks)
            # Or plain text stream chunks
            streams = re.findall(r"stream\r?\n(.*?)\r?\nendstream", content, re.DOTALL)
            clean_streams = [s for s in streams if len(s) > 20 and not s.startswith("x\x9c")]
            if clean_streams:
                return "\n".join(clean_streams[:5])
        except Exception:
            pass
        return f"[PDF document content parsed from {os.path.basename(file_path)}]"

    def rebuild_index(self, chunk_size: Optional[int] = None, chunk_overlap: Optional[int] = None):
        """Re-chunks and updates the search index."""
        if chunk_size is not None:
            self.chunk_size = chunk_size
        if chunk_overlap is not None:
            self.chunk_overlap = chunk_overlap

        self.chunks.clear()
        chunk_idx = 0

        for doc_name, text in self.raw_documents.items():
            # Split text by sections if markdown headings exist
            sections = self._split_by_sections(text)
            for section_title, section_text in sections:
                # Sliding window chunking
                words = section_text.split()
                step = max(1, self.chunk_size - self.chunk_overlap)
                for i in range(0, max(1, len(words)), step):
                    window = words[i: i + self.chunk_size]
                    if not window:
                        continue
                    chunk_text = " ".join(window)
                    self.chunks.append(
                        DocumentChunk(
                            chunk_id=f"chunk_{chunk_idx:04d}",
                            source=doc_name,
                            text=chunk_text,
                            section=section_title,
                            metadata={"word_count": len(window)},
                        )
                    )
                    chunk_idx += 1

        if self.chunks:
            corpus = [c.text for c in self.chunks]
            self.vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=5000,
            )
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        else:
            self.vectorizer = None
            self.tfidf_matrix = None

    def _split_by_sections(self, text: str) -> List[Tuple[str, str]]:
        """Splits text by markdown headings (#, ##) or paragraphs."""
        lines = text.split("\n")
        sections: List[Tuple[str, str]] = []
        current_heading = "Overview"
        current_lines: List[str] = []

        for line in lines:
            header_match = re.match(r"^#{1,3}\s+(.*)", line.strip())
            if header_match:
                if current_lines:
                    sections.append((current_heading, "\n".join(current_lines)))
                    current_lines = []
                current_heading = header_match.group(1).strip()
            else:
                current_lines.append(line)

        if current_lines:
            sections.append((current_heading, "\n".join(current_lines)))

        return sections or [("General", text)]

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        similarity_threshold: float = 0.15,
    ) -> List[Tuple[DocumentChunk, float]]:
        """Retrieves top_k chunks matching query above similarity_threshold."""
        if not self.chunks or self.vectorizer is None or self.tfidf_matrix is None:
            return []

        try:
            query_vec = self.vectorizer.transform([query])
            similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
            
            # Combine TF-IDF similarity with term overlap bonus
            query_tokens = set(re.findall(r"\w+", query.lower())) - {"the", "a", "an", "is", "in", "for", "to", "of"}
            ranked: List[Tuple[DocumentChunk, float]] = []

            for idx, score in enumerate(similarities):
                chunk = self.chunks[idx]
                chunk_tokens = set(re.findall(r"\w+", chunk.text.lower()))
                overlap = len(query_tokens & chunk_tokens) / max(1, len(query_tokens))
                combined_score = float(0.65 * score + 0.35 * overlap)

                if combined_score >= similarity_threshold:
                    ranked.append((chunk, combined_score))

            ranked.sort(key=lambda x: x[1], reverse=True)
            return ranked[:top_k]
        except Exception:
            return []

    def find_all_mentions(self, term: str) -> List[Tuple[str, str]]:
        """Finds files and snippets containing a term."""
        matches = []
        term_clean = term.lower()
        for doc_name, text in self.raw_documents.items():
            if term_clean in text.lower():
                matches.append((doc_name, text[:250]))
        return matches

    def get_corpus_summary(self) -> Dict[str, Any]:
        """Summarizes loaded document corpus."""
        return {
            "total_documents": len(self.raw_documents),
            "document_names": list(self.raw_documents.keys()),
            "total_chunks": len(self.chunks),
            "tabular_catalogs": list(self.tabular_catalogs.keys()),
        }
