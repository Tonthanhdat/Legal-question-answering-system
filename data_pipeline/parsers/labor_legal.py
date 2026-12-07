# FILE MAP — data_pipeline/parsers/labor_legal.py
#
# Vai trò: parser chuyên domain lao động và xử phạt, mở rộng generic parser bằng
# metadata nghiệp vụ để RAG trả lời được đối tượng vi phạm và mức phạt.
#
# Hàm/khái niệm chính:
# - `canonical_doc_code()`: canonicalize mã văn bản.
# - party helpers: detect employer/employee/individual/organization và scope
#   người vi phạm.
# - money/rule helpers: parse_money_amount, extract_remedy_measures,
#   build_penalty_rule, aggregate_penalty_rules, split point/violation segments.
# - `LaborLegalDocumentParser`: parse article/clause, đánh dấu `is_penalty_rule`,
#   `subject_scope`, `fine_min`, `fine_max`, `penalty_type`, remedies/topic.
#
# Các metadata này được dùng tiếp ở query scoring, Qdrant payload, citation và
# fallback answer; sai parser có thể làm retrieval đúng văn bản nhưng sai mức phạt.

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
import re

from data_pipeline.models import ArticleChunk, ClauseChunk, ParsedDocument
from data_pipeline.parsers.legal_text import (
    GenericLegalDocumentParser,
    build_doc_code,
    build_doc_id,
)
from data_pipeline.text_normalization import normalize_search_text


POINT_PATTERN = re.compile(r"(?P<prefix>(?:^|[\r\n;:]))\s*(?P<number>[a-zđ])\)\s+", re.IGNORECASE)
FINE_RANGE_PATTERN = re.compile(
    r"(?:phat\s+tien\s+)?tu\s+(?P<min>[\d\.,\s]+(?:ty|trieu|nghin|ngan)?(?:\s+dong)?)\s+den\s+"
    r"(?P<max>[\d\.,\s]+(?:ty|trieu|nghin|ngan)?(?:\s+dong)?)"
)
FINE_TIER_POINT_PATTERN = re.compile(r"^tu\s+[\d\.,\s]+\s+dong\s+den\s+[\d\.,\s]+\s+dong\s+doi\s+voi\s+vi\s+pham", re.IGNORECASE)
REMEDY_LINE_PATTERN = re.compile(r"(?mi)^\s*-\s*buoc\s+.+$|^\s*buoc\s+.+$")
INTRO_FINE_TIER_TAIL_PATTERN = re.compile(
    r"\s*theo\s+m[oộ]t\s+trong\s+c[aá]c\s+m[uứ]c\s+sau\s+[đd][aâ]y\s*$",
    re.IGNORECASE | re.DOTALL,
)

VIOLATOR_SCOPE_PATTERNS = (
    re.compile(
        r"(?:phat\s+(?:canh\s+cao|tien)|xu\s+phat(?:\s+vi\s+pham\s+hanh\s+chinh)?)\s+(?:doi\s+voi\s+)?"
        r"(?P<party>.+?)\s+co\s+(?:mot\s+trong\s+)?(?:hanh\s+vi|cac\s+hanh\s+vi)"
    ),
    re.compile(
        r"doi\s+voi\s+"
        r"(?P<party>.+?)"
        r"\s+co\s+(?:mot\s+trong\s+)?(?:hanh\s+vi|cac\s+hanh\s+vi)"
    ),
    re.compile(
        r"^buoc\s+(?P<party>.+?)\s+"
        r"(?:tra|giao|nhan|hoan|dong|bao|thanh|nop|xin|thuc|gia|huy)"
    ),
)

LABOR_LAW_CODE = "45/2019/QH14"
LABOR_LAW_TITLE = "Bộ luật Lao động"
SANCTION_CODE = "12/2022/NĐ-CP"
SANCTION_TITLE = (
    "Quy định xử phạt vi phạm hành chính trong lĩnh vực lao động, "
    "bảo hiểm xã hội, người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng"
)


def canonical_doc_code(value: str) -> str:
    normalized = normalize_search_text(value).upper()
    return re.sub(r"[^0-9A-Z]+", "_", normalized).strip("_")


ADDITIONAL_SOURCE_CANDIDATES_PATH = Path(__file__).resolve().parents[1] / "DuLieu_VBPL" / "additional_legal_source_candidates.json"
SHARED_ADDITIONAL_SOURCE_METADATA_PATH = Path("/app/shared_uploads/additional_sources/source_metadata.json")


@lru_cache(maxsize=1)
def load_additional_source_profiles() -> dict[str, dict[str, str]]:
    profiles: dict[str, dict[str, str]] = {}
    candidate_paths = (
        SHARED_ADDITIONAL_SOURCE_METADATA_PATH,
        ADDITIONAL_SOURCE_CANDIDATES_PATH,
    )

    for candidate_path in candidate_paths:
        if not candidate_path.exists():
            continue
        try:
            payload = json.loads(candidate_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, list):
            continue

        for item in payload:
            if not isinstance(item, dict):
                continue
            official_code = str(item.get("code") or "").strip()
            title = str(item.get("title") or "").strip()
            if not official_code or not title:
                continue

            profiles[canonical_doc_code(official_code)] = {
                "official_code": official_code,
                "title": title,
                "doc_code": canonical_doc_code(official_code),
            }
    return profiles


def normalize_party_label(raw_value: str) -> str | None:
    normalized = normalize_search_text(raw_value)
    if "nguoi su dung lao dong" in normalized:
        return "employer"
    if "nguoi lao dong" in normalized:
        return "employee"
    if any(token in normalized for token in ("to chuc", "doanh nghiep", "chi nhanh", "co so", "trung tam", "co quan", "don vi")):
        return "organization"
    if "ca nhan" in normalized:
        return "individual"
    return None


def detect_party_mentions(normalized_text: str) -> list[str]:
    mentions: list[str] = []
    rules = (
        ("individual", "doi voi ca nhan"),
        ("organization", "doi voi to chuc"),
        ("organization", "doanh nghiep"),
        ("organization", "chi nhanh"),
        ("organization", "co so"),
        ("organization", "trung tam"),
        ("employer", "nguoi su dung lao dong"),
        ("employee", "nguoi lao dong"),
    )
    for label, token in rules:
        if token in normalized_text and label not in mentions:
            mentions.append(label)
    return mentions


def detect_party_semantics(normalized_text: str) -> tuple[list[str], list[str]]:
    mentioned_parties = detect_party_mentions(normalized_text)
    violator_scopes: list[str] = []

    for pattern in VIOLATOR_SCOPE_PATTERNS:
        for match in pattern.finditer(normalized_text):
            label = normalize_party_label(match.group("party"))
            if label and label not in violator_scopes:
                violator_scopes.append(label)

    if not violator_scopes:
        scoped_targets = [
            label
            for label, token in (
                ("individual", "doi voi ca nhan"),
                ("organization", "doi voi to chuc"),
                ("organization", "doi voi doanh nghiep"),
                ("organization", "doi voi chi nhanh"),
                ("organization", "doi voi co so"),
                ("organization", "doi voi trung tam"),
                ("employer", "doi voi nguoi su dung lao dong"),
                ("employee", "doi voi nguoi lao dong"),
            )
            if token in normalized_text
        ]
        if scoped_targets:
            violator_scopes.extend(scoped_targets)

    return violator_scopes, mentioned_parties


def detect_subject_scope(normalized_text: str) -> list[str]:
    violator_scopes, _ = detect_party_semantics(normalized_text)
    return violator_scopes


def parse_money_amount(raw_value: str) -> int | None:
    normalized = normalize_search_text(raw_value)
    match = re.search(r"(?P<number>\d+(?:[.,]\d+)*)\s*(?P<unit>ty|trieu|nghin|ngan)?", normalized)
    if match is None:
        return None

    raw_number = match.group("number")
    unit = match.group("unit")

    if unit:
        number = float(raw_number.replace(".", "").replace(",", "."))
        multiplier = {
            "nghin": 1_000,
            "ngan": 1_000,
            "trieu": 1_000_000,
            "ty": 1_000_000_000,
        }[unit]
        return int(number * multiplier)

    digits_only = re.sub(r"[^\d]", "", raw_number)
    if not digits_only:
        return None
    return int(digits_only)


def extract_remedy_measures(text: str) -> list[str]:
    measures = [match.group(0).strip(" -") for match in REMEDY_LINE_PATTERN.finditer(text)]
    if measures:
        return measures

    sentences = re.split(r"(?<=[.;])\s+|\n+", text)
    return [sentence.strip() for sentence in sentences if normalize_search_text(sentence).startswith("buoc ")]


def aggregate_penalty_rules(rules: list[dict[str, object]]) -> dict[str, object]:
    if not rules:
        return {}

    fine_mins = [rule["fine_min"] for rule in rules if isinstance(rule.get("fine_min"), int)]
    fine_maxs = [rule["fine_max"] for rule in rules if isinstance(rule.get("fine_max"), int)]
    penalty_types = sorted({str(rule["penalty_type"]) for rule in rules if rule.get("penalty_type")})
    violator_scopes = sorted({scope for rule in rules for scope in rule.get("violator_scopes", [])})
    mentioned_parties = sorted({scope for rule in rules for scope in rule.get("mentioned_parties", [])})
    remedy_measures = sorted(
        {
            measure
            for rule in rules
            for measure in rule.get("remedy_measures", [])
            if isinstance(measure, str) and measure
        }
    )
    fine_conditions: list[dict[str, object]] = []
    seen_conditions: set[tuple[object, object, object]] = set()
    for rule in rules:
        for condition in rule.get("fine_conditions", []):
            if not isinstance(condition, dict):
                continue
            key = (
                condition.get("condition"),
                condition.get("fine_min"),
                condition.get("fine_max"),
            )
            if key in seen_conditions:
                continue
            seen_conditions.add(key)
            fine_conditions.append(condition)

    return {
        "penalty_rule_count": len(rules),
        "penalty_type": " | ".join(penalty_types) if penalty_types else None,
        "violator_scope": " | ".join(violator_scopes) if violator_scopes else None,
        "subject_scope": " | ".join(violator_scopes) if violator_scopes else None,
        "mentioned_parties": mentioned_parties,
        "fine_min": min(fine_mins) if fine_mins else None,
        "fine_max": max(fine_maxs) if fine_maxs else None,
        "fine_conditions": fine_conditions,
        "fine_ranges": [
            {
                "fine_min": condition.get("fine_min"),
                "fine_max": condition.get("fine_max"),
            }
            for condition in fine_conditions
            if condition.get("fine_min") is not None or condition.get("fine_max") is not None
        ],
        "remedy_measure": " | ".join(remedy_measures) if remedy_measures else None,
    }


def slice_point_segments(text: str) -> list[tuple[str | None, str]]:
    matches = list(POINT_PATTERN.finditer(text))
    if not matches:
        return [(None, text.strip())]

    segments: list[tuple[str | None, str]] = []
    for index, match in enumerate(matches):
        point_number = match.group("number").lower()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        segments.append((point_number, text[start:end].strip()))
    return segments


def split_intro_and_point_segments(text: str) -> tuple[str, list[tuple[str | None, str]]]:
    matches = list(POINT_PATTERN.finditer(text))
    if not matches:
        return text.strip(), [(None, text.strip())]

    intro = text[: matches[0].start()].strip(" \r\n;:")
    return intro, slice_point_segments(text)


def build_penalty_rule(text: str, *, point_number: str | None) -> dict[str, object] | None:
    normalized = normalize_search_text(text)
    penalty_type: str | None = None

    if "phat canh cao" in normalized:
        penalty_type = "warning"
    if "phat tien" in normalized:
        penalty_type = "fine"

    fine_min: int | None = None
    fine_max: int | None = None
    fine_ranges: list[dict[str, int]] = []
    fine_conditions: list[dict[str, object]] = []
    for match in FINE_RANGE_PATTERN.finditer(normalized):
        min_value = parse_money_amount(match.group("min"))
        max_value = parse_money_amount(match.group("max"))
        if min_value is None or max_value is None:
            continue
        fine_ranges.append({"fine_min": min_value, "fine_max": max_value})
        fine_conditions.append(
            {
                "condition": text.strip(),
                "fine_min": min_value,
                "fine_max": max_value,
            }
        )

    if fine_ranges:
        fine_min = fine_ranges[0]["fine_min"]
        fine_max = fine_ranges[0]["fine_max"]

    remedy_measures = extract_remedy_measures(text)
    violator_scopes, mentioned_parties = detect_party_semantics(normalized)

    if penalty_type is None and not fine_ranges and not remedy_measures:
        return None

    return {
        "point_number": point_number,
        "penalty_type": penalty_type,
        "violator_scopes": violator_scopes,
        "violator_scope": " | ".join(violator_scopes) if violator_scopes else None,
        "subject_scopes": violator_scopes,
        "subject_scope": " | ".join(violator_scopes) if violator_scopes else None,
        "mentioned_parties": mentioned_parties,
        "fine_min": fine_min,
        "fine_max": fine_max,
        "fine_ranges": fine_ranges,
        "fine_conditions": fine_conditions,
        "remedy_measures": remedy_measures,
        "violation_text": text.strip(),
        "evidence_text": text.strip(),
    }


def build_inherited_point_rule(
    text: str,
    *,
    point_number: str | None,
    base_rule: dict[str, object] | None,
) -> dict[str, object] | None:
    normalized = normalize_search_text(text)
    remedy_measures = extract_remedy_measures(text)
    violator_scopes, mentioned_parties = detect_party_semantics(normalized)

    inherited_penalty_type = None if base_rule is None else base_rule.get("penalty_type")
    inherited_fine_min = None if base_rule is None else base_rule.get("fine_min")
    inherited_fine_max = None if base_rule is None else base_rule.get("fine_max")
    inherited_scopes = [] if base_rule is None else list(base_rule.get("violator_scopes", []))
    inherited_mentions = [] if base_rule is None else list(base_rule.get("mentioned_parties", []))
    inherited_fine_ranges = [] if base_rule is None else list(base_rule.get("fine_ranges", []))
    inherited_fine_conditions = [] if base_rule is None else list(base_rule.get("fine_conditions", []))

    if inherited_penalty_type is None and inherited_fine_min is None and inherited_fine_max is None and not remedy_measures:
        return None

    effective_scopes = violator_scopes or inherited_scopes
    effective_mentions = mentioned_parties or inherited_mentions
    return {
        "point_number": point_number,
        "penalty_type": inherited_penalty_type,
        "violator_scopes": effective_scopes,
        "violator_scope": " | ".join(effective_scopes) if effective_scopes else None,
        "subject_scopes": effective_scopes,
        "subject_scope": " | ".join(effective_scopes) if effective_scopes else None,
        "mentioned_parties": effective_mentions,
        "fine_min": inherited_fine_min,
        "fine_max": inherited_fine_max,
        "fine_ranges": inherited_fine_ranges,
        "fine_conditions": inherited_fine_conditions,
        "remedy_measures": remedy_measures,
        "violation_text": text.strip(),
        "evidence_text": text.strip(),
    }


def is_fine_tier_point(text: str) -> bool:
    normalized = normalize_search_text(text)
    return bool(FINE_TIER_POINT_PATTERN.match(normalized))


def split_intro_violation_items(text: str) -> list[str]:
    normalized = normalize_search_text(text)
    if "co mot trong cac hanh vi" not in normalized or "theo mot trong cac muc sau day" not in normalized:
        return []

    if ":" not in text:
        return []

    _, body = text.split(":", 1)
    body = INTRO_FINE_TIER_TAIL_PATTERN.sub("", body).strip(" \r\n;:")
    if not body:
        return []

    raw_items = [item.strip(" \r\n;:") for item in re.split(r"\s*;\s*", body) if item.strip(" \r\n;:")]
    return raw_items


def infer_article_topic(title: str) -> list[str]:
    normalized = normalize_search_text(title)
    rules = (
        ("working_time", ("thoi gio lam viec", "nghi ngoi", "lam them gio")),
        ("wage", ("tien luong", "thu lao", "tien cong")),
        ("social_insurance", ("bao hiem xa hoi",)),
        ("employment_relation", ("hop dong lao dong", "viec lam", "tranh chap lao dong")),
        ("sanction", ("xu phat", "vi pham hanh chinh")),
    )

    tags: list[str] = []
    for tag, tokens in rules:
        if any(token in normalized for token in tokens):
            tags.append(tag)
    return tags


class LaborLegalDocumentParser(GenericLegalDocumentParser):
    supported_extensions = (".doc", ".docx", ".pdf", ".txt")

    def parse(self, file_path: str, raw_text: str, *, law_type: str) -> ParsedDocument:
        profile = self._detect_profile(file_path=file_path, raw_text=raw_text)
        file_name = Path(file_path).name
        doc_code = profile["doc_code"]
        doc_id = build_doc_id(doc_code)
        articles = self._extract_articles(doc_id=doc_id, doc_code=doc_code, raw_text=raw_text, law_type=law_type)

        if profile["doc_role"] == "sanction_decree":
            self._annotate_sanction_document(articles)
        else:
            self._annotate_non_penalty_document(articles, role=str(profile["doc_role"]))

        return ParsedDocument(
            doc_id=doc_id,
            doc_code=doc_code,
            title=str(profile["title"] or file_name),
            source_path=str(Path(file_path).resolve()),
            law_type=law_type,
            raw_text=raw_text,
            articles=articles,
            metadata={
                "doc_role": profile["doc_role"],
                "official_code": profile["official_code"],
                "official_title": profile["title"],
                "is_penalty_rule": profile["doc_role"] == "sanction_decree",
            },
        )

    def _detect_profile(self, *, file_path: str, raw_text: str) -> dict[str, str]:
        stem_token = canonical_doc_code(Path(file_path).stem)
        intro = normalize_search_text(raw_text[:4000])

        if stem_token.startswith(canonical_doc_code(LABOR_LAW_CODE)) or LABOR_LAW_CODE.lower() in intro:
            return {
                "doc_role": "labor_code",
                "doc_code": canonical_doc_code(LABOR_LAW_CODE),
                "official_code": LABOR_LAW_CODE,
                "title": LABOR_LAW_TITLE,
            }

        if stem_token.startswith(canonical_doc_code(SANCTION_CODE)) or SANCTION_CODE.lower() in intro:
            return {
                "doc_role": "sanction_decree",
                "doc_code": canonical_doc_code(SANCTION_CODE),
                "official_code": SANCTION_CODE,
                "title": SANCTION_TITLE,
            }

        additional_source_profile = load_additional_source_profiles().get(stem_token)
        if additional_source_profile is not None:
            return {
                "doc_role": "labor_related",
                "doc_code": str(additional_source_profile["doc_code"]),
                "official_code": str(additional_source_profile["official_code"]),
                "title": str(additional_source_profile["title"]),
            }

        return {
            "doc_role": "labor_related",
            "doc_code": build_doc_code(Path(file_path).name),
            "official_code": "",
            "title": Path(file_path).name,
        }

    def _annotate_non_penalty_document(self, articles: list[ArticleChunk], *, role: str) -> None:
        for article in articles:
            article.metadata.update(
                {
                    "doc_role": role,
                    "is_penalty_rule": False,
                    "topic_tags": infer_article_topic(article.title),
                }
            )
            for clause in article.clauses:
                clause.metadata.update(
                    {
                        "doc_role": role,
                        "is_penalty_rule": False,
                        "topic_tags": article.metadata.get("topic_tags", []),
                    }
                )

    def _annotate_sanction_document(self, articles: list[ArticleChunk]) -> None:
        for article in articles:
            article_rules: list[dict[str, object]] = []
            article.metadata.update(
                {
                    "doc_role": "sanction_decree",
                    "is_penalty_rule": True,
                    "topic_tags": infer_article_topic(article.title),
                }
            )

            for clause in article.clauses:
                clause_rules, structure_type = self._extract_clause_rules(clause.text)
                clause.metadata.update(
                    {
                        "doc_role": "sanction_decree",
                        "is_penalty_rule": True,
                        "clause_structure_type": structure_type,
                        "penalty_rules": clause_rules,
                        **aggregate_penalty_rules(clause_rules),
                    }
                )
                article_rules.extend(clause_rules)

            article.metadata.update(aggregate_penalty_rules(article_rules))

    def _extract_clause_rules(self, clause_text: str) -> tuple[list[dict[str, object]], str]:
        rules: list[dict[str, object]] = []
        intro_text, point_segments = split_intro_and_point_segments(clause_text)
        base_rule = build_penalty_rule(clause_text, point_number=None)
        intro_rule = build_penalty_rule(intro_text, point_number=None) if intro_text else None

        point_only_segments = [(point_number, point_text) for point_number, point_text in point_segments if point_number is not None]
        normalized_intro = normalize_search_text(intro_text)
        if point_only_segments and intro_rule is not None:
            all_fine_tiers = all(is_fine_tier_point(point_text) for _, point_text in point_only_segments)
            if all_fine_tiers or "theo mot trong cac muc sau day" in normalized_intro:
                tier_ranges: list[dict[str, int]] = []
                tier_conditions: list[dict[str, object]] = []
                for _, point_text in point_only_segments:
                    point_rule = build_penalty_rule(point_text, point_number=None)
                    if point_rule is None:
                        continue
                    tier_ranges.extend(point_rule.get("fine_ranges", []))
                    tier_conditions.extend(point_rule.get("fine_conditions", []))

                if tier_ranges:
                    intro_rule["fine_ranges"] = tier_ranges
                    intro_rule["fine_min"] = min(item["fine_min"] for item in tier_ranges)
                    intro_rule["fine_max"] = max(item["fine_max"] for item in tier_ranges)
                if tier_conditions:
                    intro_rule["fine_conditions"] = tier_conditions
                violation_items = split_intro_violation_items(intro_text)
                if violation_items:
                    for item in violation_items:
                        inherited_rule = build_inherited_point_rule(item, point_number=None, base_rule=intro_rule)
                        if inherited_rule is not None:
                            rules.append(inherited_rule)
                    if rules:
                        return rules, "violation_list_with_fine_tiers"
                return [intro_rule], "fine_tier_clause"

        for point_number, point_text in point_segments:
            rule = build_penalty_rule(point_text, point_number=point_number)
            if rule is None and point_number is not None:
                rule = build_inherited_point_rule(point_text, point_number=point_number, base_rule=base_rule)
            if rule is not None:
                rules.append(rule)

        if rules:
            structure_type = "simple_clause"
            if any(rule.get("point_number") is not None for rule in rules):
                structure_type = "point_based_clause"
            return rules, structure_type

        fallback_rule = build_penalty_rule(clause_text, point_number=None)
        if fallback_rule is not None:
            return [fallback_rule], "single_rule_clause"
        return [], "unparsed_clause"
