"""Composable end-to-end RAG pipeline orchestrator."""

import json
import re
import threading

from src.core.gateway import AIGateway
from src.core.llm import (
    get_llm_client,
    get_model_name,
    get_ocr_llm_client,
    get_ocr_model_name,
)
from src.core.semantic import create_encoder, create_reranker
from src.core.settings import (
    COLLECTION_NAME,
    EDGE_CASE_PROPOSALS_FILE,
    EDGE_CASES_FILE,
    FEEDBACK_FILE,
    LEARNED_DOCUMENT,
    POLICY_PROPOSALS_FILE,
    POLICIES_FILE,
    get_ocr_reasoning_effort,
)
from src.documents.prompt_learner import load_prompts
from src.documents.reader import (
    LARGE_OPEN_DOC_CHARS,
    LARGE_OPEN_INLINE_MAX_CHARS,
    LARGE_OPEN_PAGE_CHARS,
    LARGE_OPEN_SUMMARY_PREVIEW_CHARS,
    LARGE_OPEN_TOC_BUTTON_LIMIT,
    LARGE_OPEN_TOC_LIST_LIMIT,
    LargeDocumentReader,
    _document_from_chunks,
    _document_from_text_file,
    _extract_document_sections,
    _format_char_size,
    _is_gfm_table_separator,
    _normalize_open_stem,
    _paginate_markdown_blocks,
    _render_document_blocks,
    _split_large_markdown_block,
    _split_oversized_paragraph,
    _truncate_label,
)
from src.documents.sql_tool import DatasetSqlTool
from src.documents.store import ManualUploadStore
from src.guardrails.edge_cases import short_circuit_question
from src.guardrails.edge_learning import (
    apply_approved_edge_cases,
    parse_learn_it_command,
    propose_edge_case,
)
from src.guardrails.input_guard import guard_input
from src.guardrails.policy_learning import (
    apply_approved_policy_cases,
    propose_policy_case,
)
from src.housekeeper.service import Housekeeper
from src.rag.documents import dataset_checksum, format_context
from src.rag.feedback import export_approved_corrections
from src.rag.generation import confidence_for, generate_answer, validate_answer
from src.rag.indexer import INDEX_FORMAT, load_or_build_index
from src.rag.retriever import Retriever

_OPTION_LINE_PATTERN = re.compile(
    r"^\s*(?:[-*•]\s*)?Option:\s*(.+?)\s*$", re.IGNORECASE
)

SPECIALIST_GUIDANCE: dict[str, str] = {
    "project assistant": (
        "Focus on timelines, milestones, deliverables, dependencies, risks, "
        "owners, and action items supported by the context."
    ),
    "product assistant": (
        "Focus on product capabilities, features, plans, workflows, user impact, "
        "and specifications supported by the context."
    ),
    "finance assistant": (
        "Focus on financial figures, budgets, revenue, costs, pricing, metrics, "
        "and fiscal comparisons supported by the context."
    ),
    "marketing assistant": (
        "Focus on positioning, messaging, target audiences, campaigns, channels, "
        "and market highlights supported by the context."
    ),
}


def _extract_clarification_options(answer: str) -> tuple[str, list[dict]]:
    options: list[dict] = []
    seen: set[str] = set()
    kept_lines: list[str] = []
    for line in (answer or "").splitlines():
        match = _OPTION_LINE_PATTERN.match(line)
        if not match:
            kept_lines.append(line)
            continue
        option_text = match.group(1).strip()
        key = option_text.casefold()
        if option_text and key not in seen:
            seen.add(key)
            options.append({"label": option_text, "question": option_text})
    if len(options) < 2:
        return answer, []
    clean_answer = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()
    return clean_answer, options[:6]


def build_system_prompt(
    base_prompt: str,
    product_name: str,
    specialist: str | None = None,
) -> str:
    """Format the system prompt, optionally appending a grounded specialist role."""
    prompt = base_prompt.format(product_name=product_name)
    cleaned = " ".join(specialist.split()) if isinstance(specialist, str) else ""
    if not cleaned or cleaned.casefold() == "general assistant":
        return prompt
    guidance = SPECIALIST_GUIDANCE.get(cleaned.casefold())
    guidance_line = f"{guidance}\n" if guidance else ""
    return (
        f"{prompt}\n\n"
        f"ACTIVE SPECIALIST ROLE: {cleaned}.\n"
        f"{guidance_line}"
        "Tailor your tone, terminology, and framing as this specialist while strictly "
        "following all grounding, citation, and fallback rules above. Answer ONLY from "
        "the provided context and never invent information outside retrieved documents."
    )


class RAGPipeline:
    def __init__(self):
        print("Initialising RAG engine...")
        self.encoder = create_encoder()
        self.reranker = create_reranker()
        self.client = get_llm_client()
        self.model = get_model_name()
        self.gateway = AIGateway(self.client, self.model, purpose="chat")
        self.ocr_model = get_ocr_model_name()
        self.ocr_gateway = AIGateway(
            get_ocr_llm_client(),
            self.ocr_model,
            default_reasoning_effort=get_ocr_reasoning_effort(),
            purpose="ocr",
        )
        self.dataset_sql = DatasetSqlTool()
        self.upload_store = ManualUploadStore()
        self.housekeeper = Housekeeper(
            upload_store=self.upload_store,
            on_knowledge_changed=self.refresh_knowledge,
        )
        self.system_prompt, self.user_template = load_prompts()
        self.chunks, self.database, self.collection = load_or_build_index(self.encoder)
        self.retriever = Retriever(
            self.collection, self.encoder, self.reranker, self.chunks
        )
        self.index_checksum = f"{dataset_checksum()}:{COLLECTION_NAME}:v{INDEX_FORMAT}"
        self.refresh_lock = threading.Lock()
        self.doc_reader = LargeDocumentReader(
            upload_store=self.upload_store,
            get_chunks=lambda: self.chunks,
            refresh_knowledge=self.refresh_knowledge,
        )
        print(f"RAG engine ready — {len(self.chunks)} chunks, model: {self.model}")

    def _get_doc_reader(self) -> LargeDocumentReader:
        reader = getattr(self, "doc_reader", None)
        if reader is None:
            reader = LargeDocumentReader(
                upload_store=self.upload_store,
                get_chunks=lambda: self.chunks,
                refresh_knowledge=self.refresh_knowledge,
            )
            self.doc_reader = reader
        return reader

    def refresh_knowledge(self) -> None:
        with self.refresh_lock:
            export_approved_corrections(FEEDBACK_FILE, LEARNED_DOCUMENT)
            self.system_prompt, self.user_template = load_prompts()
            current_checksum = (
                f"{dataset_checksum()}:{COLLECTION_NAME}:v{INDEX_FORMAT}"
            )
            if current_checksum == self.index_checksum:
                return

            self.chunks, self.database, self.collection = load_or_build_index(self.encoder)
            self.retriever = Retriever(
                self.collection,
                self.encoder,
                self.reranker,
                self.chunks,
            )
            self.index_checksum = current_checksum

    def retrieve(self, query: str, category: str | None = None) -> list[dict]:
        self.refresh_knowledge()
        return self.retriever.retrieve(query, category)

    def query(
        self,
        question: str,
        category: str | None = None,
        specialist: str | None = None,
        chat_id: str | None = None,
    ) -> dict:
        apply_approved_policy_cases(POLICY_PROPOSALS_FILE, POLICIES_FILE)
        apply_approved_edge_cases(EDGE_CASE_PROPOSALS_FILE, EDGE_CASES_FILE)
        moderation = guard_input(question)
        if moderation:
            return moderation
        learn_request = parse_learn_it_command(question)
        if learn_request:
            return self._learn_suggested_edge_case(learn_request)
        sql_answer = self.dataset_sql.answer(question)
        if sql_answer:
            return sql_answer
        housekeeper_answer = self.housekeeper.handle_query(
            question, category=category, active_chat_id=chat_id
        )
        if housekeeper_answer:
            return housekeeper_answer
        disambiguation = self._disambiguate_open_command(question)
        if disambiguation:
            return disambiguation
        instant_response = short_circuit_question(question)
        if instant_response:
            return instant_response
        direct_open = self._handle_large_open_command(question)
        if direct_open:
            return direct_open

        retrieved = self._retrieve_for_open_command(question) or self.retrieve(
            question, category
        )
        if not retrieved:
            threading.Thread(
                target=self._learn_unmatched_input,
                args=(question,),
                daemon=True,
            ).start()
            return {
                "answer": (
                    "I don't have enough information in the knowledge base "
                    "to answer that. Try rephrasing your question "
                    "or adding more detail."
                ),
                "sources": [],
                "ok": False,
                "confidence": 0.0,
            }

        sources = [chunk["meta"]["doc_id"] for chunk in retrieved]
        messages = [
            {
                "role": "system",
                "content": build_system_prompt(
                    self.system_prompt, "Let's Talk", specialist=specialist
                ),
            },
            {
                "role": "user",
                "content": self.user_template.format(
                    context=format_context(retrieved),
                    question=question,
                ),
            },
        ]
        answer = generate_answer(self.gateway, messages, sources)
        clean_answer, clarification_options = _extract_clarification_options(answer)
        if clarification_options:
            return {
                "answer": clean_answer,
                "sources": [],
                "source_links": {},
                "clarification_options": clarification_options,
                "ok": True,
                "confidence": 1.0,
                "fast_path": True,
            }
        ok = validate_answer(answer, sources)
        return {
            "answer": answer,
            "sources": sources,
            "source_links": self._resolve_source_links(sources),
            "ok": ok,
            "confidence": confidence_for(ok, len(retrieved)),
        }

    def _resolve_source_links(self, sources: list[str]) -> dict[str, dict]:
        links: dict[str, dict] = {}
        seen: set[str] = set()
        for doc_id in sources:
            if not isinstance(doc_id, str) or doc_id in seen:
                continue
            seen.add(doc_id)
            matched = self.upload_store.find_uploaded_file(doc_id)
            if not matched:
                continue
            links[doc_id] = {
                "import_id": matched["import_id"],
                "filename": matched["filename"],
                "record_key": matched["record_key"],
                "title": matched["title"],
                "media_type": matched["media_type"],
                "url": matched["url"],
            }
        return links

    def _find_section_matches_for_open(self, req: dict) -> list[dict]:
        return self._get_doc_reader().find_section_matches_for_open(req)

    def _disambiguate_open_command(self, question: str) -> dict | None:
        return self._get_doc_reader().disambiguate_open_command(question)

    def _resolve_direct_open_by_import_id(self, import_id: str) -> dict | None:
        return self._get_doc_reader().resolve_direct_open_by_import_id(import_id)

    def _resolve_direct_open_target(self, target: str) -> dict | None:
        return self._get_doc_reader().resolve_direct_open_target(target)

    def _handle_large_open_command(self, question: str) -> dict | None:
        return self._get_doc_reader().handle_large_open_command(question)

    def _retrieve_for_open_command(self, question: str) -> list[dict] | None:
        return self._get_doc_reader().retrieve_for_open_command(question)

    def _learn_suggested_edge_case(self, suggestion: dict) -> dict:
        try:
            queued = propose_edge_case(
                self.gateway,
                suggestion["phrase"],
                EDGE_CASE_PROPOSALS_FILE,
                suggestion["answer"],
            )
        except (json.JSONDecodeError, ValueError) as exc:
            from src.core.issue_logging import get_issue_logger

            get_issue_logger().error(
                "Suggested edge-case learning failed: %s",
                type(exc).__name__,
            )
            queued = False
        applied = apply_approved_edge_cases(
            EDGE_CASE_PROPOSALS_FILE, EDGE_CASES_FILE
        ) if queued else 0
        if applied:
            return {
                "answer": (
                    f'I learned "{suggestion["phrase"]}" and will use it in future '
                    "conversations."
                ),
                "sources": [],
                "ok": True,
                "confidence": 1.0,
                "fast_path": True,
            }
        return {
            "answer": (
                "I couldn't learn that phrase safely. Please suggest a short "
                "conversational phrase and an appropriate response."
            ),
            "sources": [],
            "ok": False,
            "confidence": 0.0,
            "fast_path": True,
        }

    def _learn_unmatched_input(self, question: str) -> None:
        try:
            if not propose_policy_case(self.gateway, question, POLICY_PROPOSALS_FILE):
                propose_edge_case(
                    self.gateway,
                    question,
                    EDGE_CASE_PROPOSALS_FILE,
                )
        except Exception as exc:
            from src.core.issue_logging import get_issue_logger

            get_issue_logger().error(
                "Background input learning failed: %s",
                type(exc).__name__,
            )
