from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_pipeline.models import ArticleChunk, ClauseChunk, ParsedDocument
from data_pipeline.parsers import LaborLegalDocumentParser
from data_pipeline.text_normalization import normalize_search_text


STOPWORDS = {
    "ve",
    "va",
    "cac",
    "cua",
    "cho",
    "trong",
    "doi",
    "voi",
    "nguoi",
    "lao",
    "dong",
    "quy",
    "dinh",
    "vi",
    "pham",
    "hanh",
    "chinh",
    "tai",
    "mot",
    "nhung",
    "theo",
    "khoan",
    "dieu",
    "khi",
    "duoc",
    "co",
    "khong",
    "tu",
    "den",
    "la",
    "bi",
}

GENERAL_SANCTION_ARTICLE_TITLES = {
    "pham vi dieu chinh",
    "doi tuong ap dung",
    "hinh thuc xu phat",
    "bien phap khac phuc hau qua",
    "thoi hieu xu phat vi pham hanh chinh",
}

CONCEPT_RULES: dict[str, tuple[str, ...]] = {
    "employment_service": ("dich vu viec lam",),
    "recruitment": ("tuyen dung lao dong", "tuyen dung", "quan ly lao dong"),
    "labor_contract": (
        "giao ket hop dong lao dong",
        "hop dong lao dong",
        "thu viec",
        "thuc hien hop dong lao dong",
        "sua doi bo sung cham dut hop dong lao dong",
        "chuyen nguoi lao dong lam cong viec khac",
    ),
    "labor_lease": ("cho thue lai lao dong", "thue lai lao dong"),
    "training": ("dao tao", "boi duong", "ky nang nghe", "hoc nghe", "tap nghe"),
    "dialogue": ("doi thoai tai noi lam viec",),
    "collective_bargaining": ("thuong luong tap the", "thoa uoc lao dong tap the"),
    "wage": ("tien luong", "tra luong", "thuong"),
    "work_time": ("thoi gio lam viec", "thoi gio nghi ngoi", "lam them gio", "ngung viec"),
    "discipline": ("ky luat lao dong", "trach nhiem vat chat", "noi quy lao dong", "tam dinh chi cong viec"),
    "safety": ("an toan", "ve sinh lao dong", "tai nan lao dong", "benh nghe nghiep"),
    "female_worker": ("lao dong nu", "thai san"),
    "minor_worker": ("chua thanh nien", "chua du 15 tuoi"),
    "foreign_worker": (
        "nguoi lao dong nuoc ngoai",
        "giay phep lao dong",
        "nguoi lao dong viet nam di lam viec o nuoc ngoai",
    ),
    "disabled_worker": ("khuyet tat",),
    "domestic_worker": ("giup viec gia dinh",),
    "employee_org": ("to chuc dai dien nguoi lao dong", "cong doan", "dinh cong"),
    "dispute": ("tranh chap lao dong",),
}

DIRECT_TARGET_PATTERNS: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "8": (
        ("11", ("thu tien cua nguoi lao dong tham gia tuyen dung lao dong", "tra lai cho nguoi lao dong khoan tien da thu")),
        ("12", ("khai trinh viec su dung lao dong", "so quan ly lao dong", "bao cao tinh hinh thay doi ve lao dong", "quan ly lao dong")),
    ),
    "9": (
        ("14", ("khong bang van ban", "hinh thuc hop dong lao dong")),
        ("17", ("giu ban chinh giay to tuy than", "van bang hoac chung chi", "bao dam bang tien", "tai san khac")),
        ("18", ("uy quyen giao ket hop dong", "tham quyen giao ket hop dong")),
        ("20", ("khong dung loai hop dong lao dong", "loai hop dong lao dong")),
        ("21", ("khong day du cac noi dung chu yeu", "noi dung chu yeu cua hop dong lao dong")),
    ),
    "10": (
        ("24", ("thu viec",)),
        ("27", ("ket qua thu viec", "ket thuc thoi gian thu viec")),
    ),
    "11": (
        ("8", ("quay roi tinh duc tai noi lam viec", "cuong buc lao dong")),
        ("17", ("tra no cho nguoi su dung lao dong",)),
        ("28", ("bo tri nguoi lao dong lam cong viec dung voi hop dong lao dong da giao ket",)),
        ("29", ("chuyen nguoi lao dong lam cong viec khac so voi hop dong lao dong", "dia diem khac voi dia diem lam viec da thoa thuan", "dieu 29 cua bo luat lao dong")),
        ("30", ("tam hoan thuc hien hop dong lao dong",)),
        ("31", ("khong nhan lai nguoi lao dong tro lai lam viec sau khi het thoi han tam hoan", "nhan lai nguoi lao dong tro lai lam viec sau khi het thoi han tam hoan")),
    ),
}

EXPLICIT_LABOR_REF_PATTERN = re.compile(r"dieu\s+(?P<number>\d+)\s+cua\s+bo\s+luat\s+lao\s+dong")

SANCTION_ARTICLE_TO_LABOR_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "7": ((9, 12),),
    "8": ((11, 12),),
    "9": ((13, 23),),
    "10": ((24, 27),),
    "11": ((28, 32),),
    "12": ((33, 51),),
    "13": ((52, 58),),
    "14": ((59, 62),),
    "15": ((63, 64),),
    "16": ((65, 89),),
    "17": ((90, 104),),
    "18": ((105, 116),),
    "19": ((117, 131),),
    "20": ((132, 142),),
    "21": ((132, 142),),
    "22": ((132, 142),),
    "23": ((132, 142),),
    "24": ((132, 142),),
    "25": ((132, 142),),
    "26": ((132, 142),),
    "27": ((132, 142),),
    "28": ((135, 142),),
    "29": ((143, 147),),
    "30": ((161, 165),),
    "31": ((148, 160),),
    "32": ((150, 157),),
    "33": ((150, 157),),
    "34": ((179, 197),),
    "35": ((170, 178),),
    "36": ((170, 178),),
    "37": ((170, 178),),
}

UNMAPPED_SANCTION_ARTICLES = {
    "38",
    "39",
    "40",
    "41",
    "42",
    "43",
    "44",
    "45",
    "46",
    "47",
    "48",
    "49",
    "50",
    "51",
    "52",
    "53",
    "54",
    "55",
    "56",
    "57",
    "58",
    "59",
    "60",
    "61",
    "62",
    "63",
    "64",
}

OUT_OF_SCOPE_LABOR_MAPPING_PHRASES = (
    "dich vu viec lam",
    "quan trac moi truong lao dong",
)

ADDITIONAL_SOURCE_HINT_OCC_SAFETY = "occupational_safety_and_hygiene_law"
GENERIC_LABOR_SAFETY_ARTICLES = {"132", "133", "134"}
ADDITIONAL_SOURCE_SAFETY_PHRASES = (
    "kham suc khoe dinh ky",
    "kham phat hien benh nghe nghiep",
    "boi duong bang hien vat",
    "so cuu",
    "cap cuu",
    "boi thuong",
    "tro cap",
    "phuc hoi chuc nang",
    "giam dinh muc suy giam kha nang lao dong",
    "tai nan lao dong",
    "benh nghe nghiep",
)
ADDITIONAL_SOURCE_SAFETY_TITLE_PHRASES = (
    "phong ngua tai nan lao dong, benh nghe nghiep",
    "trach nhiem cua nguoi su dung lao dong doi voi tai nan lao dong, benh nghe nghiep",
)


@dataclass(slots=True)
class LaborReferenceCandidate:
    article: ArticleChunk
    score: float
    reasons: list[str]
    shared_terms: list[str]
    target_doc_code: str | None
    is_primary_labor_code: bool


def tokenize_keywords(text: str) -> list[str]:
    normalized = normalize_search_text(text)
    tokens = re.findall(r"[a-z0-9]+", normalized)
    return [token for token in tokens if len(token) >= 3 and token not in STOPWORDS]


def title_focus_terms(title: str) -> list[str]:
    normalized = normalize_search_text(title)
    normalized = normalized.replace("vi pham quy dinh ve", " ")
    normalized = normalized.replace("vi pham ve", " ")
    normalized = normalized.replace("quy dinh ve", " ")
    normalized = normalized.replace("quy dinh", " ")
    return tokenize_keywords(normalized)


def longest_clause_phrase_match(clause_text: str, article_blob: str) -> str | None:
    normalized = normalize_search_text(clause_text)
    tokens = [token for token in re.findall(r"[a-z0-9]+", normalized) if len(token) >= 2]
    if len(tokens) < 4:
        return None

    max_window = min(12, len(tokens))
    for window in range(max_window, 3, -1):
        for index in range(len(tokens) - window + 1):
            phrase = " ".join(tokens[index : index + window])
            if len(phrase) < 20:
                continue
            if phrase in article_blob:
                return phrase
    return None


def is_general_sanction_article(title: str) -> bool:
    normalized = normalize_search_text(title)
    if normalized in GENERAL_SANCTION_ARTICLE_TITLES:
        return True
    if normalized.startswith("muc phat tien, tham quyen xu phat"):
        return True
    return False


def detect_concepts(text: str) -> set[str]:
    normalized = normalize_search_text(text)
    concepts: set[str] = set()
    for concept, phrases in CONCEPT_RULES.items():
        if any(phrase in normalized for phrase in phrases):
            concepts.add(concept)
    return concepts


def detect_concept_phrases(text: str) -> dict[str, list[str]]:
    normalized = normalize_search_text(text)
    matches: dict[str, list[str]] = {}
    for concept, phrases in CONCEPT_RULES.items():
        hit_phrases = [phrase for phrase in phrases if phrase in normalized]
        if hit_phrases:
            matches[concept] = hit_phrases
    return matches


def article_search_blob(article: ArticleChunk) -> str:
    clause_text = " ".join(clause.text for clause in article.clauses[:4] if clause.text.strip())
    return normalize_search_text(f"{article.title} {article.content[:2500]} {clause_text}")


def build_reference_article_index(document: ParsedDocument) -> list[dict[str, Any]]:
    indexed_articles: list[dict[str, Any]] = []
    document_summary = document.summary()
    is_primary_labor_code = str(document_summary.get("official_code") or "") == "45/2019/QH14"
    for article in document.articles:
        title_terms = set(title_focus_terms(article.title))
        content_terms = set(tokenize_keywords(article.content[:2500]))
        topic_tags = set(article.metadata.get("topic_tags", []))
        try:
            article_number_int = int(article.article_number)
        except ValueError:
            article_number_int = None
        indexed_articles.append(
            {
                "article": article,
                "article_number_int": article_number_int,
                "title_terms": title_terms,
                "content_terms": content_terms,
                "topic_tags": topic_tags,
                "concepts": detect_concepts(article.title),
                "concept_phrases": detect_concept_phrases(article.title),
                "blob": article_search_blob(article),
                "document_id": document.doc_id,
                "document_title": document.title,
                "document_code": document.doc_code,
                "official_code": document_summary.get("official_code"),
                "doc_role": document_summary.get("doc_role"),
                "is_primary_labor_code": is_primary_labor_code,
            }
        )
    return indexed_articles


def build_reference_article_indices(documents: list[ParsedDocument]) -> list[dict[str, Any]]:
    indexed_articles: list[dict[str, Any]] = []
    for document in documents:
        indexed_articles.extend(build_reference_article_index(document))
    return indexed_articles


def clause_level_source_id(article: ArticleChunk, clause: ClauseChunk) -> str:
    if clause.metadata.get("penalty_rule_count"):
        return clause.clause_id
    return article.article_id


def build_rule_clause(clause: ClauseChunk, rule: dict[str, Any], *, article: ArticleChunk) -> ClauseChunk:
    point_number = str(rule.get("point_number") or clause.clause_number)
    rule_text = str(rule.get("violation_text") or rule.get("evidence_text") or clause.text)
    merged_metadata = clause.metadata.copy()
    merged_metadata.update(
        {
            "penalty_type": rule.get("penalty_type", clause.metadata.get("penalty_type")),
            "violator_scope": rule.get("violator_scope", clause.metadata.get("violator_scope")),
            "subject_scope": rule.get("subject_scope", clause.metadata.get("subject_scope")),
            "mentioned_parties": rule.get("mentioned_parties", clause.metadata.get("mentioned_parties")),
            "fine_min": rule.get("fine_min", clause.metadata.get("fine_min")),
            "fine_max": rule.get("fine_max", clause.metadata.get("fine_max")),
            "fine_conditions": rule.get("fine_conditions", clause.metadata.get("fine_conditions")),
            "remedy_measure": " | ".join(rule.get("remedy_measures", [])) if rule.get("remedy_measures") else clause.metadata.get("remedy_measure"),
            "point_number": rule.get("point_number"),
        }
    )
    return ClauseChunk(
        clause_id=clause.clause_id,
        article_id=article.article_id,
        clause_number=point_number,
        text=rule_text,
        order=clause.order,
        law_type=clause.law_type,
        metadata=merged_metadata,
    )


def build_source_rule_id(clause: ClauseChunk, rule: dict[str, Any], *, rule_index: int) -> str:
    point_number = rule.get("point_number")
    if point_number:
        return f"{clause.clause_id}::point:{point_number}"
    return f"{clause.clause_id}::rule:{rule_index + 1}"


def find_article_by_number(
    labor_index: list[dict[str, Any]],
    article_number: str,
    *,
    primary_labor_code_only: bool = False,
) -> ArticleChunk | None:
    for item in labor_index:
        if primary_labor_code_only and not item.get("is_primary_labor_code"):
            continue
        if item["article"].article_number == article_number:
            return item["article"]
    return None


def is_in_allowed_ranges(article_number: int | None, ranges: tuple[tuple[int, int], ...]) -> bool:
    if article_number is None:
        return False
    return any(start <= article_number <= end for start, end in ranges)


def detect_direct_target_articles(sanction_article: ArticleChunk, clause: ClauseChunk) -> list[str]:
    def prioritize_pattern_matches(text: str) -> list[str]:
        scored_matches: list[tuple[str, int]] = []
        for article_number, patterns in DIRECT_TARGET_PATTERNS.get(sanction_article.article_number, ()):
            best_length = 0
            for pattern in patterns:
                if pattern in text:
                    best_length = max(best_length, len(pattern))
            if best_length:
                scored_matches.append((article_number, best_length))
        if not scored_matches:
            return []

        max_length = max(score for _, score in scored_matches)
        return [article_number for article_number, score in scored_matches if score == max_length]

    rule_text = normalize_search_text(clause.text)
    article_title = normalize_search_text(sanction_article.title)
    matched: list[str] = []

    for article_number in EXPLICIT_LABOR_REF_PATTERN.findall(rule_text):
        if article_number not in matched:
            matched.append(article_number)

    prioritized_matches = prioritize_pattern_matches(rule_text)
    for article_number in prioritized_matches:
        if article_number not in matched:
            matched.append(article_number)

    if matched:
        return matched

    fallback_text = f"{article_title}\n{rule_text}"
    for article_number in EXPLICIT_LABOR_REF_PATTERN.findall(fallback_text):
        if article_number not in matched:
            matched.append(article_number)

    prioritized_matches = prioritize_pattern_matches(fallback_text)
    for article_number in prioritized_matches:
        if article_number not in matched:
            matched.append(article_number)

    return matched


def is_out_of_scope_for_labor_code_mapping(
    sanction_article: ArticleChunk,
    clause: ClauseChunk,
) -> bool:
    normalized = normalize_search_text(f"{sanction_article.title}\n{clause.text}")
    return any(phrase in normalized for phrase in OUT_OF_SCOPE_LABOR_MAPPING_PHRASES)


def detect_additional_legal_source_hint(
    sanction_article: ArticleChunk,
    clause: ClauseChunk,
    candidates: list[LaborReferenceCandidate],
) -> str | None:
    normalized_title = normalize_search_text(sanction_article.title)
    normalized_clause = normalize_search_text(clause.text)
    combined = f"{normalized_title}\n{normalized_clause}"

    is_occ_safety_article = any(
        phrase in normalized_title for phrase in ADDITIONAL_SOURCE_SAFETY_TITLE_PHRASES
    )
    if (
        not is_occ_safety_article
        and "tai nan lao dong" not in combined
        and "benh nghe nghiep" not in combined
    ):
        return None

    if not any(phrase in combined for phrase in ADDITIONAL_SOURCE_SAFETY_PHRASES):
        return None

    if not candidates:
        return ADDITIONAL_SOURCE_HINT_OCC_SAFETY

    if any(not candidate.is_primary_labor_code for candidate in candidates):
        return None

    candidate_numbers = {
        candidate.article.article_number
        for candidate in candidates
        if candidate.article.article_number and candidate.is_primary_labor_code
    }
    if candidate_numbers and candidate_numbers.issubset(GENERIC_LABOR_SAFETY_ARTICLES):
        return ADDITIONAL_SOURCE_HINT_OCC_SAFETY

    return None


def score_labor_match(
    sanction_article: ArticleChunk,
    clause: ClauseChunk,
    labor_index: list[dict[str, Any]],
) -> list[LaborReferenceCandidate]:
    allowed_ranges = SANCTION_ARTICLE_TO_LABOR_RANGES.get(sanction_article.article_number)
    sanction_topic_tags = set(sanction_article.metadata.get("topic_tags", []))
    sanction_terms = set(title_focus_terms(sanction_article.title))
    sanction_terms.update(tokenize_keywords(clause.text[:1200]))
    sanction_title_terms = set(title_focus_terms(sanction_article.title))
    sanction_concepts = detect_concepts(sanction_article.title)
    sanction_concept_phrases = detect_concept_phrases(sanction_article.title)
    penalty_type = clause.metadata.get("penalty_type")

    candidates: list[LaborReferenceCandidate] = []
    for item in labor_index:
        article = item["article"]
        if (
            allowed_ranges is not None
            and item.get("is_primary_labor_code")
            and not is_in_allowed_ranges(item["article_number_int"], allowed_ranges)
        ):
            continue

        score = 0.0
        reasons: list[str] = []

        shared_title_terms = sorted(sanction_terms & item["title_terms"])
        shared_focus_title_terms = sorted(sanction_title_terms & item["title_terms"])
        shared_content_terms = sorted(sanction_terms & item["content_terms"])
        shared_terms = shared_title_terms[:]
        shared_concepts = sorted(sanction_concepts & item["concepts"])

        topic_overlap = sorted(sanction_topic_tags & item["topic_tags"])
        if topic_overlap:
            score += 40 + 8 * len(topic_overlap)
            reasons.append(f"topic_overlap:{','.join(topic_overlap)}")

        if shared_concepts:
            score += 55 + 10 * len(shared_concepts)
            reasons.append(f"concept_overlap:{','.join(shared_concepts)}")

        concept_phrase_hits: list[str] = []
        for concept in shared_concepts:
            for phrase in sanction_concept_phrases.get(concept, []):
                if phrase in item["blob"]:
                    concept_phrase_hits.append(phrase)
        if concept_phrase_hits:
            score += 40 + 8 * len(concept_phrase_hits)
            reasons.append(f"concept_phrases:{','.join(concept_phrase_hits[:4])}")

        if len(shared_focus_title_terms) >= 2:
            score += 35 + 6 * len(shared_focus_title_terms)
            reasons.append(f"focus_title_terms:{','.join(shared_focus_title_terms[:6])}")

        if shared_title_terms:
            score += 18 + 5 * len(shared_title_terms)
            reasons.append(f"title_terms:{','.join(shared_title_terms[:6])}")

        extra_content_terms = [term for term in shared_content_terms if term not in shared_title_terms]
        if extra_content_terms:
            score += min(20, 3 * len(extra_content_terms))
            reasons.append(f"content_terms:{','.join(extra_content_terms[:6])}")
            shared_terms.extend(extra_content_terms[:6])

        article_blob = item["blob"]
        sanction_title_norm = normalize_search_text(sanction_article.title)
        if sanction_title_norm and sanction_title_norm in article_blob:
            score += 28
            reasons.append("title_substring_match")

        longest_phrase = longest_clause_phrase_match(clause.text, article_blob)
        if longest_phrase:
            phrase_token_count = len(longest_phrase.split())
            phrase_bonus = 35 + 15 * phrase_token_count
            score += phrase_bonus
            reasons.append(f"clause_phrase_match:{longest_phrase[:80]}")
            shared_terms.extend(longest_phrase.split()[:6])

        if penalty_type == "fine" and "tien luong" in article_blob and "working_time" in sanction_topic_tags:
            score += 8
            reasons.append("working_time_compensation_hint")

        if score <= 0:
            continue

        if sanction_concepts and not shared_concepts:
            continue

        if not shared_concepts and not topic_overlap and len(shared_focus_title_terms) == 0 and len(shared_title_terms) < 2:
            continue

        candidates.append(
            LaborReferenceCandidate(
                article=article,
                score=score,
                reasons=reasons,
                shared_terms=sorted(set(shared_terms))[:8],
                target_doc_code=item.get("document_code"),
                is_primary_labor_code=bool(item.get("is_primary_labor_code")),
            )
        )

    candidates.sort(key=lambda item: item.score, reverse=True)
    return candidates[:5]


def relation_confidence(score: float) -> str:
    if score >= 85:
        return "high"
    if score >= 55:
        return "medium"
    return "low"


def select_article_anchor(
    sanction_article: ArticleChunk,
    labor_index: list[dict[str, Any]],
) -> LaborReferenceCandidate | None:
    pseudo_clause = ClauseChunk(
        clause_id="",
        article_id=sanction_article.article_id,
        clause_number="0",
        text=sanction_article.title,
        order=0,
        law_type=sanction_article.law_type,
        metadata={"penalty_type": None},
    )
    candidates = score_labor_match(sanction_article, pseudo_clause, labor_index)
    return candidates[0] if candidates else None


def article_document_metadata(labor_index: list[dict[str, Any]], article_id: str) -> dict[str, Any]:
    for item in labor_index:
        article = item["article"]
        if article.article_id == article_id:
            return {
                "target_doc_id": item.get("document_id"),
                "target_doc_title": item.get("document_title"),
                "target_doc_code": item.get("document_code"),
            }
    return {
        "target_doc_id": None,
        "target_doc_title": None,
        "target_doc_code": None,
    }


def extract_penalty_relations(
    *,
    reference_documents: list[ParsedDocument],
    sanction_document: ParsedDocument,
) -> list[dict[str, Any]]:
    labor_index = build_reference_article_indices(reference_documents)
    relations: list[dict[str, Any]] = []

    for sanction_article in sanction_document.articles:
        if is_general_sanction_article(sanction_article.title):
            continue

        if sanction_article.article_number in UNMAPPED_SANCTION_ARTICLES:
            continue

        article_anchor = select_article_anchor(sanction_article, labor_index)
        for clause in sanction_article.clauses:
            penalty_rules = clause.metadata.get("penalty_rules", [])
            if not penalty_rules:
                continue

            for rule_index, rule in enumerate(penalty_rules):
                rule_clause = build_rule_clause(clause, rule, article=sanction_article)
                source_rule_id = build_source_rule_id(clause, rule, rule_index=rule_index)
                source_point_number = rule.get("point_number")

                direct_targets = detect_direct_target_articles(sanction_article, rule_clause)
                if len(direct_targets) == 1:
                    direct_article = find_article_by_number(
                        labor_index,
                        direct_targets[0],
                        primary_labor_code_only=True,
                    )
                    if direct_article is not None:
                        target_metadata = article_document_metadata(labor_index, direct_article.article_id)
                        relations.append(
                            {
                                "source_node": clause_level_source_id(sanction_article, clause),
                                "source_article_id": sanction_article.article_id,
                                "source_article_number": sanction_article.article_number,
                                "source_article_title": sanction_article.title,
                                "source_clause_id": clause.clause_id,
                                "source_rule_id": source_rule_id,
                                "source_point_number": source_point_number,
                                "target_node": direct_article.article_id,
                                "target_article_id": direct_article.article_id,
                                "relationship": "PENALIZES",
                                "confidence": "high",
                                "review_required": False,
                                "penalty_type": rule_clause.metadata.get("penalty_type"),
                                "violator_scope": rule_clause.metadata.get("violator_scope"),
                                "subject_scope": rule_clause.metadata.get("subject_scope"),
                                "mentioned_parties": rule_clause.metadata.get("mentioned_parties"),
                                "fine_min": rule_clause.metadata.get("fine_min"),
                                "fine_max": rule_clause.metadata.get("fine_max"),
                                "fine_conditions": rule_clause.metadata.get("fine_conditions"),
                                "remedy_measure": rule_clause.metadata.get("remedy_measure"),
                                "evidence_text": rule_clause.text[:1200],
                                "match_score": 999.0,
                                "match_reasons": [f"direct_target_article:{direct_targets[0]}"],
                                "shared_terms": [],
                                "target_article_number": direct_article.article_number,
                                "target_article_title": direct_article.title,
                                **target_metadata,
                            }
                        )
                        continue

                if len(direct_targets) > 1:
                    relations.append(
                        {
                            "source_node": clause_level_source_id(sanction_article, clause),
                            "source_article_id": sanction_article.article_id,
                            "source_article_number": sanction_article.article_number,
                            "source_article_title": sanction_article.title,
                            "source_clause_id": clause.clause_id,
                            "source_rule_id": source_rule_id,
                            "source_point_number": source_point_number,
                            "target_node": None,
                            "target_article_id": None,
                            "relationship": "PENALIZES",
                            "confidence": "low",
                            "review_required": True,
                            "penalty_type": rule_clause.metadata.get("penalty_type"),
                            "violator_scope": rule_clause.metadata.get("violator_scope"),
                            "subject_scope": rule_clause.metadata.get("subject_scope"),
                            "mentioned_parties": rule_clause.metadata.get("mentioned_parties"),
                            "fine_min": rule_clause.metadata.get("fine_min"),
                            "fine_max": rule_clause.metadata.get("fine_max"),
                            "fine_conditions": rule_clause.metadata.get("fine_conditions"),
                            "remedy_measure": rule_clause.metadata.get("remedy_measure"),
                            "evidence_text": rule_clause.text[:1200],
                            "match_reasons": [f"ambiguous_direct_targets:{','.join(direct_targets)}"],
                            "shared_terms": [],
                        }
                    )
                    continue

                if is_out_of_scope_for_labor_code_mapping(sanction_article, rule_clause):
                    relations.append(
                        {
                            "source_node": clause_level_source_id(sanction_article, clause),
                            "source_article_id": sanction_article.article_id,
                            "source_article_number": sanction_article.article_number,
                            "source_article_title": sanction_article.title,
                            "source_clause_id": clause.clause_id,
                            "source_rule_id": source_rule_id,
                            "source_point_number": source_point_number,
                            "target_node": None,
                            "target_article_id": None,
                            "relationship": "PENALIZES",
                            "confidence": "low",
                            "review_required": False,
                            "penalty_type": rule_clause.metadata.get("penalty_type"),
                            "violator_scope": rule_clause.metadata.get("violator_scope"),
                            "subject_scope": rule_clause.metadata.get("subject_scope"),
                            "mentioned_parties": rule_clause.metadata.get("mentioned_parties"),
                            "fine_min": rule_clause.metadata.get("fine_min"),
                            "fine_max": rule_clause.metadata.get("fine_max"),
                            "fine_conditions": rule_clause.metadata.get("fine_conditions"),
                            "remedy_measure": rule_clause.metadata.get("remedy_measure"),
                            "evidence_text": rule_clause.text[:1200],
                            "match_reasons": ["out_of_scope_labor_code_mapping"],
                            "shared_terms": [],
                        }
                    )
                    continue

                candidates = score_labor_match(sanction_article, rule_clause, labor_index)
                additional_source_hint = detect_additional_legal_source_hint(
                    sanction_article,
                    rule_clause,
                    candidates,
                )
                if additional_source_hint:
                    relations.append(
                        {
                            "source_node": clause_level_source_id(sanction_article, clause),
                            "source_article_id": sanction_article.article_id,
                            "source_article_number": sanction_article.article_number,
                            "source_article_title": sanction_article.title,
                            "source_clause_id": clause.clause_id,
                            "source_rule_id": source_rule_id,
                            "source_point_number": source_point_number,
                            "target_node": None,
                            "target_article_id": None,
                            "relationship": "PENALIZES",
                            "confidence": "low",
                            "review_required": False,
                            "penalty_type": rule_clause.metadata.get("penalty_type"),
                            "violator_scope": rule_clause.metadata.get("violator_scope"),
                            "subject_scope": rule_clause.metadata.get("subject_scope"),
                            "mentioned_parties": rule_clause.metadata.get("mentioned_parties"),
                            "fine_min": rule_clause.metadata.get("fine_min"),
                            "fine_max": rule_clause.metadata.get("fine_max"),
                            "fine_conditions": rule_clause.metadata.get("fine_conditions"),
                            "remedy_measure": rule_clause.metadata.get("remedy_measure"),
                            "evidence_text": rule_clause.text[:1200],
                            "match_reasons": [f"needs_additional_legal_source:{additional_source_hint}"],
                            "shared_terms": [],
                        }
                    )
                    continue
                if not candidates and article_anchor is not None:
                    candidates = [article_anchor]
                if not candidates:
                    relations.append(
                        {
                            "source_node": clause_level_source_id(sanction_article, clause),
                            "source_article_id": sanction_article.article_id,
                            "source_article_number": sanction_article.article_number,
                            "source_article_title": sanction_article.title,
                            "source_clause_id": clause.clause_id,
                            "source_rule_id": source_rule_id,
                            "source_point_number": source_point_number,
                            "target_node": None,
                            "target_article_id": None,
                            "relationship": "PENALIZES",
                            "confidence": "low",
                            "review_required": True,
                            "penalty_type": rule_clause.metadata.get("penalty_type"),
                            "violator_scope": rule_clause.metadata.get("violator_scope"),
                            "subject_scope": rule_clause.metadata.get("subject_scope"),
                            "mentioned_parties": rule_clause.metadata.get("mentioned_parties"),
                            "fine_min": rule_clause.metadata.get("fine_min"),
                            "fine_max": rule_clause.metadata.get("fine_max"),
                            "fine_conditions": rule_clause.metadata.get("fine_conditions"),
                            "remedy_measure": rule_clause.metadata.get("remedy_measure"),
                            "evidence_text": rule_clause.text[:1200],
                            "match_reasons": ["no_candidate_match"],
                            "shared_terms": [],
                        }
                    )
                    continue

                best = candidates[0]
                target_metadata = article_document_metadata(labor_index, best.article.article_id)
                relations.append(
                    {
                        "source_node": clause_level_source_id(sanction_article, clause),
                        "source_article_id": sanction_article.article_id,
                        "source_article_number": sanction_article.article_number,
                        "source_article_title": sanction_article.title,
                        "source_clause_id": clause.clause_id,
                        "source_rule_id": source_rule_id,
                        "source_point_number": source_point_number,
                        "target_node": best.article.article_id,
                        "target_article_id": best.article.article_id,
                        "relationship": "PENALIZES",
                        "confidence": relation_confidence(best.score),
                        "review_required": best.score < 85,
                        "penalty_type": rule_clause.metadata.get("penalty_type"),
                        "violator_scope": rule_clause.metadata.get("violator_scope"),
                        "subject_scope": rule_clause.metadata.get("subject_scope"),
                        "mentioned_parties": rule_clause.metadata.get("mentioned_parties"),
                        "fine_min": rule_clause.metadata.get("fine_min"),
                        "fine_max": rule_clause.metadata.get("fine_max"),
                        "fine_conditions": rule_clause.metadata.get("fine_conditions"),
                        "remedy_measure": rule_clause.metadata.get("remedy_measure"),
                        "evidence_text": rule_clause.text[:1200],
                        "match_score": round(best.score, 2),
                        "match_reasons": best.reasons,
                        "shared_terms": best.shared_terms,
                        "target_article_number": best.article.article_number,
                        "target_article_title": best.article.title,
                        **target_metadata,
                    }
                )

    return relations


def parse_labor_document(file_path: str) -> ParsedDocument:
    from data_pipeline.text_extraction import extract_text

    parser = LaborLegalDocumentParser()
    raw_text = extract_text(file_path)
    return parser.parse(file_path, raw_text, law_type="labor")


def parse_reference_documents(paths: list[str]) -> list[ParsedDocument]:
    return [parse_labor_document(path) for path in paths]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_node",
        "source_article_id",
        "source_article_number",
        "source_article_title",
        "source_clause_id",
        "source_rule_id",
        "source_point_number",
        "target_node",
        "target_article_id",
        "target_doc_id",
        "target_doc_title",
        "target_doc_code",
        "target_article_number",
        "target_article_title",
        "relationship",
        "confidence",
        "review_required",
        "penalty_type",
        "violator_scope",
        "subject_scope",
        "mentioned_parties",
        "fine_min",
        "fine_max",
        "fine_conditions",
        "remedy_measure",
        "match_score",
        "match_reasons",
        "shared_terms",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            payload = row.copy()
            payload["match_reasons"] = " | ".join(payload.get("match_reasons", []))
            payload["shared_terms"] = " | ".join(payload.get("shared_terms", []))
            payload["mentioned_parties"] = " | ".join(payload.get("mentioned_parties", []))
            payload["fine_conditions"] = json.dumps(payload.get("fine_conditions", []), ensure_ascii=False)
            writer.writerow({key: payload.get(key) for key in fieldnames})


def print_json_summary(payload: dict[str, Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    try:
        sys.stdout.write(text + "\n")
    except UnicodeEncodeError:
        sys.stdout.write(json.dumps(payload, ensure_ascii=True, indent=2) + "\n")


def build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract heuristic PENALIZES relations for the labor sanctions POC.")
    parser.add_argument(
        "--labor-doc",
        default=r"D:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\DuLieu_Test\45_2019_QH14_333670.doc",
        help="Path to the Bộ luật Lao động source document.",
    )
    parser.add_argument(
        "--reference-doc",
        action="append",
        default=[],
        help="Additional reference document path. Can be passed multiple times.",
    )
    parser.add_argument(
        "--sanction-doc",
        default=r"D:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\DuLieu_Test\12_2022_ND-CP_479312.doc",
        help="Path to the Nghị định 12/2022/NĐ-CP source document.",
    )
    parser.add_argument(
        "--output-json",
        default=r"D:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\DuLieu_VBPL\labor_penalty_relations.json",
        help="JSON output path.",
    )
    parser.add_argument(
        "--output-csv",
        default=r"D:\PV\UNIVERSITY\Semester_6\5.Project\ver3\data_pipeline\DuLieu_VBPL\labor_penalty_relations.csv",
        help="CSV output path.",
    )
    return parser


def main() -> None:
    args = build_cli().parse_args()
    reference_paths = [args.labor_doc, *args.reference_doc]
    dedup_reference_paths: list[str] = []
    seen_paths: set[str] = set()
    for path in reference_paths:
        resolved = str(Path(path).resolve())
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        dedup_reference_paths.append(path)

    reference_documents = parse_reference_documents(dedup_reference_paths)
    labor_document = reference_documents[0]
    sanction_document = parse_labor_document(args.sanction_doc)
    relations = extract_penalty_relations(
        reference_documents=reference_documents,
        sanction_document=sanction_document,
    )

    payload = {
        "labor_document": labor_document.summary(),
        "reference_documents": [document.summary() for document in reference_documents],
        "sanction_document": sanction_document.summary(),
        "relation_count": len(relations),
        "relations": relations,
    }
    write_json(Path(args.output_json), payload)
    write_csv(Path(args.output_csv), relations)
    print_json_summary({k: payload[k] for k in ("labor_document", "sanction_document", "relation_count")})


if __name__ == "__main__":
    main()
