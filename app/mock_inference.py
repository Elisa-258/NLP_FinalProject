"""
app/mock_inference.py
Mô phỏng hợp đồng giao tiếp khớp hoàn toàn với src/inference.py (LiteraryPipeline).
"""

from typing import Any, Dict, List

# ==================== 4 CÂU MẪU CHIẾN LƯỢC ====================
DEMO_SAMPLES: Dict[str, Dict[str, str]] = {
    "standard": {
        "name": "1. Ca tiêu chuẩn đa quan hệ (Ove)",
        "description": "Đủ 5 nhãn WORK, AUTHOR, TIME, LOC, CHAR và cả 4 loại quan hệ.",
        "text": (
            "Tiểu thuyết Người đàn ông mang tên Ove của Fredrik Backman xuất bản năm 2012, "
            "lấy bối cảnh Thụy Điển với nhân vật chính là Ove."
        ),
    },
    "ambiguous": {
        "name": "2. Ca thực thể đa nghĩa & đa câu (Stoner)",
        "description": "Chữ 'Stoner' vừa là WORK vừa là CHAR trên 2 câu — kiểm tra ngữ cảnh và gom đỉnh KG.",
        "text": (
            "Tiểu thuyết Stoner của John Williams ra mắt năm 1965, xoay quanh cuộc đời lặng lẽ của "
            "giáo sư đại học Stoner tại vùng nông thôn Missouri. Trong Stoner, nhân vật Stoner "
            "đại diện cho vẻ đẹp bền bỉ của tri thức giữa biến động thế kỷ 20."
        ),
    },
    "long_distance": {
        "name": "3. Ca quan hệ xa (> 10 từ)",
        "description": "Subject và Object cách nhau 14 từ để kiểm tra khả năng bắt ngữ cảnh dài.",
        "text": (
            "Lấy bối cảnh từ thời kỳ đầy biến động với những cơn bão lịch sử kéo dài suốt nhiều thập kỷ "
            "tại Nhật Bản, cuốn tiểu thuyết Rừng Na Uy giàu chất tự sự và nỗi cô đơn sâu thẳm này "
            "được nhà văn Haruki Murakami xuất bản lần đầu vào năm 1987, khắc họa tâm hồn mong manh "
            "của chàng sinh viên Toru Watanabe."
        ),
    },
    "hard_negative": {
        "name": "4. Ca bẫy âm tính (Hard Negative)",
        "description": "WORK và AUTHOR đứng chung câu nhưng KHÔNG có quan hệ WRITTEN_BY.",
        "text": (
            "Nhiều nhà phê bình nhận xét văn phong lạnh lùng trong Stoner mang âm hưởng hiện thực "
            "tương đồng với các sáng tác cùng thời của Nam Cao, nhưng vẫn giữ nét tối giản đặc trưng."
        ),
    },
}

# Hệ số tinh chỉnh giả lập cho cả khóa ngắn (xgb, lr) lẫn khóa dài (xgboost, logistic_regression)
_MODEL_SCORE_SHIFT = {
    "mlp": 0.00,
    "xgb": -0.02,
    "xgboost": -0.02,
    "svm": -0.04,
    "lr": -0.07,
    "logistic_regression": -0.07,
    "best": 0.00,
}

# ==================== MOCK OUTPUT CHUẨN JSON CONTRACT ====================
_MOCK_DB: Dict[str, Dict[str, Any]] = {
    DEMO_SAMPLES["standard"]["text"]: {
        "entities": [
            {"id": "E1", "text": "Người đàn ông mang tên Ove", "label": "WORK", "start": 12, "end": 38, "score": 0.96},
            {"id": "E2", "text": "Fredrik Backman", "label": "AUTHOR", "start": 43, "end": 58, "score": 0.98},
            {"id": "E3", "text": "2012", "label": "TIME", "start": 72, "end": 76, "score": 0.94},
            {"id": "E4", "text": "Thụy Điển", "label": "LOC", "start": 91, "end": 100, "score": 0.97},
            {"id": "E5", "text": "Ove", "label": "CHAR", "start": 123, "end": 126, "score": 0.95},
        ],
        "relations": [
            {
                "head_id": "E1", "tail_id": "E2",
                "head_text": "Người đàn ông mang tên Ove", "tail_text": "Fredrik Backman",
                "head_label": "WORK", "tail_label": "AUTHOR",
                "label": "WRITTEN_BY", "relation": "WRITTEN_BY", "score": 0.91,
            },
            {
                "head_id": "E1", "tail_id": "E3",
                "head_text": "Người đàn ông mang tên Ove", "tail_text": "2012",
                "head_label": "WORK", "tail_label": "TIME",
                "label": "PUBLISHED_IN", "relation": "PUBLISHED_IN", "score": 0.89,
            },
            {
                "head_id": "E1", "tail_id": "E4",
                "head_text": "Người đàn ông mang tên Ove", "tail_text": "Thụy Điển",
                "head_label": "WORK", "tail_label": "LOC",
                "label": "SET_IN", "relation": "SET_IN", "score": 0.84,
            },
            {
                "head_id": "E5", "tail_id": "E1",
                "head_text": "Ove", "tail_text": "Người đàn ông mang tên Ove",
                "head_label": "CHAR", "tail_label": "WORK",
                "label": "APPEARS_IN", "relation": "APPEARS_IN", "score": 0.88,
            },
        ],
    },
    DEMO_SAMPLES["ambiguous"]["text"]: {
        "entities": [
            {"id": "E1", "text": "Stoner", "label": "WORK", "start": 12, "end": 18, "score": 0.95},
            {"id": "E2", "text": "John Williams", "label": "AUTHOR", "start": 23, "end": 36, "score": 0.98},
            {"id": "E3", "text": "1965", "label": "TIME", "start": 48, "end": 52, "score": 0.96},
            {"id": "E4", "text": "Stoner", "label": "CHAR", "start": 102, "end": 108, "score": 0.93},
            {"id": "E5", "text": "Missouri", "label": "LOC", "start": 128, "end": 136, "score": 0.95},
            {"id": "E6", "text": "Stoner", "label": "WORK", "start": 144, "end": 150, "score": 0.94},
            {"id": "E7", "text": "Stoner", "label": "CHAR", "start": 161, "end": 167, "score": 0.92},
            {"id": "E8", "text": "thế kỷ 20", "label": "TIME", "start": 223, "end": 232, "score": 0.90},
        ],
        "relations": [
            {
                "head_id": "E1", "tail_id": "E2",
                "head_text": "Stoner", "tail_text": "John Williams",
                "head_label": "WORK", "tail_label": "AUTHOR",
                "label": "WRITTEN_BY", "relation": "WRITTEN_BY", "score": 0.94,
            },
            {
                "head_id": "E1", "tail_id": "E3",
                "head_text": "Stoner", "tail_text": "1965",
                "head_label": "WORK", "tail_label": "TIME",
                "label": "PUBLISHED_IN", "relation": "PUBLISHED_IN", "score": 0.92,
            },
            {
                "head_id": "E4", "tail_id": "E1",
                "head_text": "Stoner", "tail_text": "Stoner",
                "head_label": "CHAR", "tail_label": "WORK",
                "label": "APPEARS_IN", "relation": "APPEARS_IN", "score": 0.86,
            },
            {
                "head_id": "E4", "tail_id": "E5",
                "head_text": "Stoner", "tail_text": "Missouri",
                "head_label": "CHAR", "tail_label": "LOC",
                "label": "SET_IN", "relation": "SET_IN", "score": 0.85,
            },
            {
                "head_id": "E7", "tail_id": "E6",
                "head_text": "Stoner", "tail_text": "Stoner",
                "head_label": "CHAR", "tail_label": "WORK",
                "label": "APPEARS_IN", "relation": "APPEARS_IN", "score": 0.91,
            },
            {
                "head_id": "E6", "tail_id": "E8",
                "head_text": "Stoner", "tail_text": "thế kỷ 20",
                "head_label": "WORK", "tail_label": "TIME",
                "label": "SET_IN", "relation": "SET_IN", "score": 0.78,
            },
        ],
    },
    DEMO_SAMPLES["long_distance"]["text"]: {
        "entities": [
            {"id": "E1", "text": "Nhật Bản", "label": "LOC", "start": 95, "end": 103, "score": 0.97},
            {"id": "E2", "text": "Rừng Na Uy", "label": "WORK", "start": 122, "end": 132, "score": 0.96},
            {"id": "E3", "text": "Haruki Murakami", "label": "AUTHOR", "start": 189, "end": 204, "score": 0.98},
            {"id": "E4", "text": "1987", "label": "TIME", "start": 230, "end": 234, "score": 0.95},
            {"id": "E5", "text": "Toru Watanabe", "label": "CHAR", "start": 283, "end": 296, "score": 0.94},
        ],
        "relations": [
            {
                "head_id": "E2", "tail_id": "E1",
                "head_text": "Rừng Na Uy", "tail_text": "Nhật Bản",
                "head_label": "WORK", "tail_label": "LOC",
                "label": "SET_IN", "relation": "SET_IN", "score": 0.83,
            },
            {
                "head_id": "E2", "tail_id": "E3",
                "head_text": "Rừng Na Uy", "tail_text": "Haruki Murakami",
                "head_label": "WORK", "tail_label": "AUTHOR",
                "label": "WRITTEN_BY", "relation": "WRITTEN_BY", "score": 0.87,
            },
            {
                "head_id": "E2", "tail_id": "E4",
                "head_text": "Rừng Na Uy", "tail_text": "1987",
                "head_label": "WORK", "tail_label": "TIME",
                "label": "PUBLISHED_IN", "relation": "PUBLISHED_IN", "score": 0.90,
            },
            {
                "head_id": "E5", "tail_id": "E2",
                "head_text": "Toru Watanabe", "tail_text": "Rừng Na Uy",
                "head_label": "CHAR", "tail_label": "WORK",
                "label": "APPEARS_IN", "relation": "APPEARS_IN", "score": 0.76,
            },
        ],
    },
    DEMO_SAMPLES["hard_negative"]["text"]: {
        "entities": [
            {"id": "E1", "text": "Stoner", "label": "WORK", "start": 54, "end": 60, "score": 0.95},
            {"id": "E2", "text": "Nam Cao", "label": "AUTHOR", "start": 127, "end": 134, "score": 0.97},
        ],
        "relations": [],
    },
}


class MockLiteraryPipeline(dict):
    """Kế thừa dict để giữ nguyên cơ chế nhận diện badge 'mock' trên Streamlit, đồng thời có .predict() như LiteraryPipeline."""

    def __init__(self, ner_dir=None, re_dir=None, device=None):
        super().__init__(mode="mock", status="ready")
        self.ner_dir = ner_dir
        self.re_dir = re_dir
        self.device = device or "cpu"

    def predict(
        self,
        raw_text: str,
        model_name: str = "mlp",
        conf_threshold: float = 0.5,
    ) -> Dict[str, Any]:
        clean_input = raw_text.strip()
        shift = _MODEL_SCORE_SHIFT.get((model_name or "mlp").lower(), 0.0)

        if clean_input in _MOCK_DB:
            record = _MOCK_DB[clean_input]
            entities: List[Dict[str, Any]] = [dict(e) for e in record["entities"]]
            relations: List[Dict[str, Any]] = []
            for rel in record["relations"]:
                adjusted_score = round(max(0.0, min(0.99, rel["score"] + shift)), 4)
                if adjusted_score >= conf_threshold:
                    r_copy = dict(rel)
                    r_copy["score"] = adjusted_score
                    relations.append(r_copy)
            return {
                "text": clean_input,
                "entities": entities,
                "relations": relations,
            }

        return {
            "text": raw_text,
            "entities": [],
            "relations": [],
        }


def load_pipeline(ner_dir=None, re_dir=None, device=None, **kwargs) -> MockLiteraryPipeline:
    """Khớp chữ ký của src.inference.load_pipeline(ner_dir, re_dir, device)."""
    return MockLiteraryPipeline(ner_dir=ner_dir, re_dir=re_dir, device=device)


def predict(
    raw_text: str,
    model_name: str = "mlp",
    conf_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Giữ dự phòng nếu có nơi nào gọi trực tiếp hàm predict cấp module."""
    return MockLiteraryPipeline().predict(
        raw_text=raw_text,
        model_name=model_name,
        conf_threshold=conf_threshold,
    )