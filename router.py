# Smart Campus Assistant — Dynamic Router Chain (V3 Hardened)
# Orchestration layer: strict category-isolated MMR retrieval + hardened prompting.
# Phase 1 upgrade: almanac isolation, 3-layer subject detection, unit/section filtering,
# placement prompt, anti-hallucination guardrails.

import re
import httpx
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage

from prompts.timetable_prompt import TIMETABLE_RULES
from prompts.syllabus_prompt import SYLLABUS_RULES
from prompts.regulation_prompt import REGULATION_RULES
from prompts.placement_prompt import PLACEMENT_RULES
from handlers.syllabus_handler import try_syllabus_direct_answer
from handlers.timetable_handler import try_timetable_direct_answer
from handlers.regulation_handler import try_regulation_direct_answer
from backend.retrieval import CATEGORY_DOC_TYPES, SharedRetrieval


# ──────────────────────────────────────────────
class DynamicRouterChain:
    # Canonical not-found response (used everywhere — do NOT change the wording)
    NOT_FOUND_TEMPLATE = (
        "This information is not available in the campus documents currently uploaded. "
        "Please contact the {college_short} administration for further details."
    )

    def __init__(
        self,
        vectorstore,
        college_name,
        college_short,
        groq_api_key=None,
        groq_model="llama-3.1-8b-instant",
        groq_timeout_seconds=60.0,
        groq_connect_timeout_seconds=5.0,
        groq_read_timeout_seconds=60.0,
        groq_max_retries=0,
        metadata_schema_version=1,
    ):
        self.vectorstore = vectorstore
        self.shared_retrieval = SharedRetrieval(
            vectorstore, metadata_schema_version=metadata_schema_version
        )
        self.college_name = college_name
        self.college_short = college_short
        self.not_found_response = self.NOT_FOUND_TEMPLATE.format(college_short=college_short)
        self.retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 8, "fetch_k": 20}
        )
        self.llm = ChatGroq(
            model=groq_model,
            groq_api_key=groq_api_key,
            temperature=0,
            max_tokens=1000,
            timeout=httpx.Timeout(
                timeout=groq_timeout_seconds,
                connect=groq_connect_timeout_seconds,
                read=groq_read_timeout_seconds,
            ),
            max_retries=groq_max_retries,
        )

    # ──────────────────────────────────────────────
    # Chat history condensation
    # ──────────────────────────────────────────────

    def _condense_question(self, question, chat_history):
        history_str = ""
        for msg in chat_history:
            role = "User" if msg.type == "human" else "Assistant"
            history_str += f"{role}: {msg.content}\n"
            
        prompt = PromptTemplate(
            template="Given the following conversation and a follow up question, rephrase the follow up question to be a standalone question.\n\nChat History:\n{history}\n\nFollow Up Input: {question}\nStandalone question: ",
            input_variables=["history", "question"]
        )
        prompt_val = prompt.format(history=history_str, question=question)
        response = self.llm.invoke([HumanMessage(content=prompt_val)])
        answer = re.sub(r'<think>.*?</think>', '', response.content, flags=re.DOTALL).strip()
        return answer

    # ──────────────────────────────────────────────
    # Post-retrieval mode voting
    # ──────────────────────────────────────────────

    def _doc_type_vote(self, docs):
        """Post-retrieval Layer: Pure majority vote based strictly on doc_type metadata."""
        if not docs:
            return "regulation_mode", 0.0
            
        counts = {}
        for doc in docs:
            dtype = str(doc.metadata.get("doc_type", "regulations")).lower()
            
            # Map raw metadata string to 4 active router modes
            if "syllabus" in dtype:
                mode_key = "syllabus_mode"
            elif "timetable" in dtype:
                mode_key = "timetable_mode"
            elif "regulation" in dtype or "conduct" in dtype:
                mode_key = "regulation_mode"
            elif "placement" in dtype:
                mode_key = "placement_mode"
            else:
                mode_key = "regulation_mode"
                
            counts[mode_key] = counts.get(mode_key, 0) + 1

        mode = max(counts, key=counts.get)
        confidence = counts[mode] / len(docs)
        return mode, confidence

    # ──────────────────────────────────────────────
    # System prompt assembly (with placement support)
    # ──────────────────────────────────────────────

    def _get_system_prompt(self, mode):
        base_formatting = f"""You are the **Smart Campus Assistant** for **{self.college_name}**.
You answer student questions **strictly based on the provided context**.

### STRICT OUTPUT FORMATTING & STYLE (VERY IMPORTANT)
- **NO REASONING TEXT**: NEVER display `<think>`, reasoning steps, internal analysis, or chain-of-thought. Return ONLY the clean final answer.
- **CONCISE & DIRECT**: Answer ONLY the specific question the student asked. Do not add extra explanations, commentary, or follow-up Q&A pairs unless explicitly requested. Stop immediately after answering.
- **BULLET POINTS**: Use bullet points only when listing items.
- **NOT FOUND**: If the answer is not found in the provided context, respond exactly with: "{self.not_found_response}"

### ANTI-HALLUCINATION RULES (MANDATORY)
- If the provided context does NOT contain information to answer the question, you MUST respond with the NOT FOUND message above. Do NOT guess, infer, or use outside knowledge.
- NEVER fabricate course codes, faculty names, dates, rule numbers, or placement figures.
- If only partial information is available, state what IS available and explicitly note what is missing.
- Do NOT combine information from different subjects, sections, or categories.

### SUBJECT-AWARE ANSWERING (CRITICAL)
Academic PDFs may contain multiple subjects.
1. Always identify the subject mentioned in the question.
2. Use ONLY the context belonging to that subject.
3. Ignore all other subjects in the same PDF. Never mix content across subjects.
"""

        if mode == "timetable_mode":
            return base_formatting + "\n" + TIMETABLE_RULES
        elif mode == "syllabus_mode":
            return base_formatting + "\n" + SYLLABUS_RULES
        elif mode == "regulation_mode":
            return base_formatting + "\n" + REGULATION_RULES
        elif mode == "placement_mode":
            return base_formatting + "\n" + PLACEMENT_RULES
        else:
            return base_formatting + "\n### SEARCH INSTRUCTIONS\nExtract relevant facts to answer directly from the provided context."

    # ──────────────────────────────────────────────
    def _extract_subject_from_query(self, question: str):
        return self.shared_retrieval.extract_subject(question)

    def _detect_syllabus_query_type(self, question: str) -> str:
        return self.shared_retrieval.syllabus_query_type(question)

    def _extract_unit_roman(self, question: str):
        return self.shared_retrieval.extract_unit(question)

    # Main invoke (all category filters applied here)
    # ──────────────────────────────────────────────

    def invoke(self, inputs):
        question = inputs["question"]
        # Request history must be supplied explicitly.  Loading this instance's
        # memory here leaked one API user's context into subsequent requests.
        chat_history = inputs.get("chat_history") or []
        category = inputs.get("category", "Timetable")
        section = inputs.get("section", "All")
        semester = inputs.get("semester", "All")

        detected_subject_initial, initial_conf = self._extract_subject_from_query(question)

        if chat_history and len(question.split()) < 6 and initial_conf < 0.55:
            standalone_question = self._condense_question(question, chat_history)
        else:
            standalone_question = question

        retrieval = self.shared_retrieval.retrieve(
            standalone_question, category, section=section, semester=semester
        )
        docs = list(retrieval.documents)
        custom_k = retrieval.k
        if category not in CATEGORY_DOC_TYPES or not docs:
            return {"answer": self.not_found_response, "source_documents": []}

        # Structured document chunks can answer common timetable/syllabus
        # questions deterministically. This avoids an unnecessary LLM call and
        # is safer than generating from partially relevant context.
        direct_answer = None
        if category == "Timetable":
            direct_answer = try_timetable_direct_answer(standalone_question, docs)
        elif category == "Syllabus":
            direct_answer = try_syllabus_direct_answer(
                standalone_question, docs,
                metadata_schema_version=self.metadata_schema_version,
            )
        elif category == "Regulations":
            direct_answer = try_regulation_direct_answer(standalone_question, docs)
        if direct_answer:
            return {"answer": direct_answer, "source_documents": docs}

        # Remove noisy chunks and limit results (as per valid cleanup rules)
        docs = [d for d in docs if len(d.page_content.strip()) > 100][:custom_k]

        if not docs:
            return {"answer": self.not_found_response, "source_documents": []}

        # Post-retrieval doc verification for Prompt Formatting Strategy
        mode, confidence = self._doc_type_vote(docs)
        print(f"[ROUTER V3] Extracted Style Prompt: {mode} ({confidence:.2f})")

        # LLM Pipeline Strategy
        system_prompt = self._get_system_prompt(mode)
        
        context_chunks = []
        for i, d in enumerate(docs):
            subj = d.metadata.get('subject_name', d.metadata.get('subject', 'Unknown Subject'))
            unit = d.metadata.get('unit_label', d.metadata.get('unit', ''))
            unit_str = f" | Unit: {unit}" if unit else ""
            context_chunks.append(f"--- Document {i+1} ---\nSubject: {subj}{unit_str}\nContent:\n{d.page_content}")
        context = "\n\n".join(context_chunks)
        history_str = ""
        for msg in chat_history:
            role = "User" if msg.type == "human" else "Assistant"
            history_str += f"{role}: {msg.content}\n"
            
        final_prompt = f"""Context:
{context}

---
Chat History:
{history_str}

---
Student Question: {standalone_question}

Instructions: Answer ONLY the above question using the context provided. Be concise. Stop after answering.
Answer:"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=final_prompt)
        ]
        
        response = self.llm.invoke(messages)
        answer = response.content
        
        answer = re.sub(r'<think>.*?</think>', '', answer, flags=re.DOTALL).strip()
        
        return {"answer": answer, "source_documents": docs}
