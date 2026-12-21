"""
app/streamlit_app.py
Giao diện Streamlit cho hệ thống NER & Relation Extraction mảng Văn học tiếng Việt.
Chạy từ thư mục gốc: streamlit run app/streamlit_app.py
"""

import html
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Đảm bảo import được cả app.* lẫn src.* dù chạy từ thư mục gốc hay thư mục app/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ==============================================================================
# >>> ĐỔI ĐÚNG 1 DÒNG DƯỚI ĐÂY KHI GHÉP MODEL THẬT (src/inference.py) <<<
from app.mock_inference import load_pipeline, predict
# from src.inference import load_pipeline, predict
# ==============================================================================

from app.mock_inference import DEMO_SAMPLES

# ==================== CẤU HÌNH KHÓA CỨNG ====================
st.set_page_config(
    page_title="VN-Lit Knowledge Graph | NER & RE Văn học Việt",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 5 mã màu khóa cứng thống nhất giữa Sidebar, Highlight NER và Knowledge Graph
LABEL_COLORS: Dict[str, str] = {
    "WORK": "#2563EB",    # Xanh dương
    "AUTHOR": "#7C3AED",  # Tím
    "CHAR": "#D97706",    # Cam hổ phách
    "LOC": "#059669",     # Xanh lá
    "TIME": "#DC2626",    # Đỏ thẫm
}

LABEL_DESCRIPTIONS: Dict[str, str] = {
    "WORK": "Tác phẩm văn học",
    "AUTHOR": "Tác giả sáng tác",
    "CHAR": "Nhân vật hư cấu",
    "LOC": "Địa danh bối cảnh",
    "TIME": "Mốc thời gian / giai đoạn",
}

# Danh sách 4 mô hình RE (3 ML + 1 DL)
# TODO: Cập nhật mô hình đứng đầu ("best") sau khi chốt bảng Macro-F1 thực nghiệm
RE_MODELS: Dict[str, str] = {
    "MLP (Mặc định — Best Macro-F1)": "mlp",
    "XGBoost": "xgboost",
    "SVM": "svm",
    "Logistic Regression": "logistic_regression",
}

RELATION_DESCRIPTIONS: Dict[str, str] = {
    "WRITTEN_BY": "WORK → AUTHOR",
    "APPEARS_IN": "CHAR → WORK",
    "SET_IN": "WORK / CHAR → LOC / TIME",
    "PUBLISHED_IN": "WORK → TIME",
}


# ==================== CACHE NẠP MÔ HÌNH ====================
@st.cache_resource(show_spinner="Đang nạp PhoBERT NER & mô hình phân loại quan hệ...")
def get_cached_pipeline(re_model_name: str) -> Any:
    """Chỉ nạp mô hình 1 lần cho mỗi model_name trong suốt phiên chạy Streamlit."""
    return load_pipeline(re_model_name=re_model_name)


# ==================== HÀM RENDER HIGHLIGHT NER (OFFSET-SAFE) ====================
def build_ner_highlight_html(raw_text: str, entities: List[Dict[str, Any]]) -> str:
    """
    Tô màu thực thể bằng lát cắt tọa độ [prev_end:start] + html.escape.
    Tuyệt đối KHÔNG dùng str.replace để tránh bôi nhầm thực thể lặp/đa nghĩa và tránh vỡ HTML.
    """
    sorted_ents = sorted(
        entities,
        key=lambda e: (int(e.get("start", 0)), -int(e.get("end", 0))),
    )

    chunks: List[str] = []
    prev_end = 0
    text_len = len(raw_text)

    for ent in sorted_ents:
        start = max(0, min(int(ent.get("start", 0)), text_len))
        end = max(start, min(int(ent.get("end", 0)), text_len))

        # Bảo vệ chống span rỗng hoặc span chồng lấn
        if start < prev_end or start == end:
            continue

        # 1. Đoạn văn bản thường trước thực thể (escape HTML + giữ xuống dòng)
        plain_part = html.escape(raw_text[prev_end:start]).replace("\n", "<br>")
        chunks.append(plain_part)

        # 2. Thực thể được bọc khung màu nhạt + viền đậm + thẻ nhãn nhỏ
        label = str(ent.get("label", "UNKNOWN")).upper()
        color = LABEL_COLORS.get(label, "#4B5563")
        score = float(ent.get("score", 0.0))
        ent_text = html.escape(raw_text[start:end]).replace("\n", "<br>")
        tooltip = html.escape(f"{label} | Độ tin cậy: {score:.2f} | Offset: [{start}, {end}]")

        chunks.append(
            f'<span title="{tooltip}" style="'
            f'background-color: {color}18; '
            f'border: 1.5px solid {color}; '
            f'border-radius: 6px; '
            f'padding: 2px 6px; '
            f'margin: 0 2px; '
            f'display: inline-block; '
            f'line-height: 1.55;">'
            f'<span style="color: #111827; font-weight: 600;">{ent_text}</span>'
            f'<span style="'
            f'background-color: {color}; '
            f'color: #FFFFFF; '
            f'font-size: 0.72em; '
            f'font-weight: 700; '
            f'letter-spacing: 0.02em; '
            f'padding: 1px 5px; '
            f'border-radius: 4px; '
            f'margin-left: 5px; '
            f'vertical-align: middle;">{html.escape(label)}</span>'
            f'</span>'
        )
        prev_end = end

    # 3. Phần văn bản còn lại sau thực thể cuối cùng
    chunks.append(html.escape(raw_text[prev_end:]).replace("\n", "<br>"))

    return (
        '<div style="'
        'background-color: #FFFFFF; '
        'border: 1px solid #E5E7EB; '
        'border-radius: 10px; '
        'padding: 18px 20px; '
        'font-size: 1.05rem; '
        'line-height: 2.05; '
        'color: #1F2937; '
        'box-shadow: 0 1px 2px rgba(0,0,0,0.04);">'
        + "".join(chunks)
        + "</div>"
    )


# ==================== HÀM VẼ ĐỒ THỊ TRI THỨC (PYVIS) ====================
def build_knowledge_graph_html(
    entities: List[Dict[str, Any]],
    relations: List[Dict[str, Any]],
) -> Tuple[str, int, int]:
    """
    Dựng đồ thị tri thức có hướng Subject -> Object bằng PyVis:
    - Gom gộp các đỉnh trùng theo (text.strip().lower(), label) khi nhập nhiều câu.
    - Màu đỉnh khớp 100% bảng màu NER ở Sidebar.
    - Kích thước đỉnh tỷ lệ nhẹ theo số cạnh nối vào/ra (degree).
    - Cạnh có mũi tên chỉ đúng chiều Schema và nhãn quan hệ trên thân mũi tên.
    """
    from pyvis.network import Network

    net = Network(
        height="480px",
        width="100%",
        directed=True,
        bgcolor="#FFFFFF",
        font_color="#111827",
        cdn_resources="remote",
    )

    # 1. Gom đỉnh trùng theo (text.strip().lower(), label)
    nodes_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for ent in entities:
        disp = str(ent.get("text", "")).strip()
        lbl = str(ent.get("label", "UNKNOWN")).upper()
        if not disp:
            continue
        key = (disp.lower(), lbl)
        if key not in nodes_map:
            nodes_map[key] = {
                "display": disp,
                "label": lbl,
                "max_score": float(ent.get("score", 0.0)),
                "mentions": 1,
            }
        else:
            nodes_map[key]["mentions"] += 1
            nodes_map[key]["max_score"] = max(
                nodes_map[key]["max_score"], float(ent.get("score", 0.0))
            )

    # 2. Gom cạnh trùng giữa cùng cặp đỉnh đã hợp nhất (giữ cạnh score cao nhất)
    edges_map: Dict[Tuple[Tuple[str, str], Tuple[str, str], str], float] = {}
    degree: Dict[Tuple[str, str], int] = defaultdict(int)

    for rel in relations:
        rel_name = str(rel.get("relation", "")).upper()
        if not rel_name or rel_name == "NO_RELATION":
            continue
        h_text = str(rel.get("head_text", "")).strip()
        t_text = str(rel.get("tail_text", "")).strip()
        h_lbl = str(rel.get("head_label", "UNKNOWN")).upper()
        t_lbl = str(rel.get("tail_label", "UNKNOWN")).upper()
        score = float(rel.get("score", 0.0))

        h_key = (h_text.lower(), h_lbl)
        t_key = (t_text.lower(), t_lbl)

        # Đảm bảo đỉnh tồn tại trong nodes_map phòng trường hợp backend trả lệch danh sách
        if h_key not in nodes_map and h_text:
            nodes_map[h_key] = {"display": h_text, "label": h_lbl, "max_score": 1.0, "mentions": 1}
        if t_key not in nodes_map and t_text:
            nodes_map[t_key] = {"display": t_text, "label": t_lbl, "max_score": 1.0, "mentions": 1}

        edge_key = (h_key, t_key, rel_name)
        if edge_key not in edges_map or score > edges_map[edge_key]:
            edges_map[edge_key] = score

    for h_key, t_key, _ in edges_map:
        degree[h_key] += 1
        degree[t_key] += 1

    # 3. Thêm đỉnh vào mạng PyVis
    node_id_lookup: Dict[Tuple[str, str], str] = {}
    for idx, (key, info) in enumerate(nodes_map.items()):
        nid = f"N{idx}"
        node_id_lookup[key] = nid
        color = LABEL_COLORS.get(info["label"], "#4B5563")
        deg = degree[key]
        node_size = 18 + min(deg * 5, 22)  # Kích thước tỷ lệ nhẹ theo số cạnh

        hover_title = (
            f"{info['display']} [{info['label']}]\n"
            f"Số lần xuất hiện: {info['mentions']}\n"
            f"Số cạnh liên kết: {deg}\n"
            f"Độ tin cậy NER cao nhất: {info['max_score']:.2f}"
        )
        net.add_node(
            nid,
            label=f"{info['display']}\n[{info['label']}]",
            title=hover_title,
            color={
                "background": color,
                "border": "#1F2937",
                "highlight": {"background": color, "border": "#000000"},
            },
            size=node_size,
            shape="dot",
            font={"size": 13, "color": "#111827", "face": "Inter, Arial, sans-serif"},
        )

    # 4. Thêm cạnh có hướng Subject -> Object
    for (h_key, t_key, rel_name), score in edges_map.items():
        net.add_edge(
            node_id_lookup[h_key],
            node_id_lookup[t_key],
            label=f"{rel_name} ({score:.2f})",
            title=f"{nodes_map[h_key]['display']} --[{rel_name}]--> {nodes_map[t_key]['display']} (score={score:.2f})",
            arrows="to",
            color="#64748B",
            width=1.8,
            font={
                "size": 11,
                "align": "top",
                "color": "#334155",
                "background": "#FFFFFF",
                "strokeWidth": 0,
            },
            smooth={"type": "curvedCW", "roundness": 0.14},
        )

    net.set_options(
        """
        {
          "physics": {
            "enabled": true,
            "barnesHut": {
              "gravitationalConstant": -4500,
              "centralGravity": 0.25,
              "springLength": 165,
              "springConstant": 0.04,
              "damping": 0.12
            },
            "stabilization": {"iterations": 120}
          },
          "interaction": {
            "hover": true,
            "navigationButtons": true,
            "zoomView": true
          }
        }
        """
    )

    return net.generate_html(), len(nodes_map), len(edges_map)


# ==================== KHỞI TẠO SESSION STATE ====================
SAMPLE_OPTIONS = {v["name"]: k for k, v in DEMO_SAMPLES.items()}
SAMPLE_OPTIONS["Tự nhập văn bản..."] = "custom"

if "selected_sample_label" not in st.session_state:
    first_label = DEMO_SAMPLES["standard"]["name"]
    st.session_state.selected_sample_label = first_label
    st.session_state.input_text = DEMO_SAMPLES["standard"]["text"]
    st.session_state.last_analyzed_text = DEMO_SAMPLES["standard"]["text"]


def on_sample_change() -> None:
    chosen_key = SAMPLE_OPTIONS[st.session_state.selected_sample_label]
    if chosen_key != "custom":
        st.session_state.input_text = DEMO_SAMPLES[chosen_key]["text"]
        st.session_state.last_analyzed_text = DEMO_SAMPLES[chosen_key]["text"]


# ==================== KHU VỰC A: SIDEBAR ĐIỀU KHIỂN ====================
with st.sidebar:
    st.header("⚙️ Cấu hình hệ thống")

    selected_model_label = st.selectbox(
        "Chọn mô hình trích xuất quan hệ (RE)",
        options=list(RE_MODELS.keys()),
        index=0,
        help="Chuyển đổi trực tiếp giữa 3 mô hình ML (Logistic Regression, SVM, XGBoost) và 1 mô hình DL (MLP).",
    )
    selected_model_key = RE_MODELS[selected_model_label]

    conf_threshold = st.slider(
        "Ngưỡng lọc độ tin cậy (Confidence Threshold)",
        min_value=0.0,
        max_value=1.0,
        value=0.50,
        step=0.05,
        help="Ẩn các quan hệ có xác suất dự đoán thấp hơn ngưỡng này.",
    )

    # Nạp & cache pipeline 1 lần duy nhất cho mỗi mô hình
    pipeline_obj = get_cached_pipeline(selected_model_key)
    mode_badge = (
        "🧪 Chế độ giả lập (Mock Data)"
        if isinstance(pipeline_obj, dict) and pipeline_obj.get("mode") == "mock"
        else "🚀 Mô hình thực tế (PhoBERT + RE)"
    )
    st.caption(f"Trạng thái backend: **{mode_badge}**")

    st.divider()
    st.subheader("🎨 Chú giải màu thực thể (NER)")
    for lbl, hex_color in LABEL_COLORS.items():
        desc = LABEL_DESCRIPTIONS[lbl]
        st.markdown(
            f'<div style="display:flex; align-items:center; margin-bottom:8px;">'
            f'<span style="background-color:{hex_color}; color:#FFF; font-weight:700; '
            f'font-size:0.78rem; padding:2px 8px; border-radius:5px; min-width:72px; '
            f'text-align:center; margin-right:10px;">{lbl}</span>'
            f'<span style="font-size:0.88rem; color:#374151;">{desc}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("🔗 Lược đồ quan hệ (IRE)")
    for rel_name, schema in RELATION_DESCRIPTIONS.items():
        st.markdown(f"- **`{rel_name}`**: `{schema}`")


# ==================== TIÊU ĐỀ CHÍNH ====================
st.title("📚 Đồ thị Tri thức Văn học tiếng Việt (NER & IRE)")
st.caption(
    "Nhập câu hoặc đoạn điểm sách (1–4 câu) để nhận diện 5 loại thực thể văn học và "
    "xây dựng đồ thị tri thức có hướng theo 4 quan hệ chuẩn."
)

# ==================== KHU VỰC B: ĐẦU VÀO & BỘ CÂU MẪU ====================
st.subheader("1. Văn bản đầu vào & Bộ câu mẫu")

col_sample, col_info = st.columns([2, 3])
with col_sample:
    st.selectbox(
        "Chọn văn bản mẫu trình diễn",
        options=list(SAMPLE_OPTIONS.keys()),
        key="selected_sample_label",
        on_change=on_sample_change,
    )

current_sample_key = SAMPLE_OPTIONS[st.session_state.selected_sample_label]
with col_info:
    if current_sample_key != "custom":
        st.info(f"**Mục tiêu ca kiểm thử:** {DEMO_SAMPLES[current_sample_key]['description']}")
    else:
        st.info("Nhập tự do 1–4 câu văn học tiếng Việt rồi bấm **Phân tích**.")

raw_text = st.text_area(
    "Nhập văn bản tiếng Việt (1 câu hoặc đoạn 2–4 câu)",
    key="input_text",
    height=120,
    placeholder="Ví dụ: Tiểu thuyết Người đàn ông mang tên Ove của Fredrik Backman xuất bản năm 2012...",
)

col_btn, _ = st.columns([1, 4])
with col_btn:
    analyze_clicked = st.button("🔍 Phân tích", type="primary", use_container_width=True)

if analyze_clicked:
    st.session_state.last_analyzed_text = raw_text

text_to_run = (st.session_state.last_analyzed_text or "").strip()

if not text_to_run:
    st.warning("Vui lòng nhập văn bản hoặc chọn một câu mẫu phía trên rồi nhấn **Phân tích**.")
    st.stop()

# ==================== GỌI BACKEND QUA HỢP ĐỒNG CỐ ĐỊNH ====================
result = predict(
    raw_text=text_to_run,
    model_name=selected_model_key,
    conf_threshold=conf_threshold,
)

display_text = result.get("text", text_to_run)
entities = result.get("entities", [])
# Lọc phòng vệ lần cuối ở frontend (loại NO_RELATION & áp dụng conf_threshold)
relations = [
    r
    for r in result.get("relations", [])
    if str(r.get("relation", "")).upper() != "NO_RELATION"
    and float(r.get("score", 0.0)) >= conf_threshold
]

# Tóm tắt nhanh số liệu
m1, m2, m3 = st.columns(3)
m1.metric("Thực thể nhận diện (NER)", len(entities))
m2.metric("Quan hệ vượt ngưỡng (IRE)", len(relations))
m3.metric("Mô hình RE đang chọn", selected_model_key.upper())

# ==================== KHU VỰC C: HIGHLIGHT THỰC THỂ (NER) ====================
st.divider()
st.subheader("2. Kết quả nhận diện thực thể (NER)")

if not entities:
    st.info(
        "Không phát hiện thực thể văn học nào trong đoạn văn bản này. "
        "(Nếu đang chạy bản Mock Data, hãy chọn 1 trong 4 câu mẫu ở mục 1 để xem kết quả giả lập.)"
    )
else:
    ner_html = build_ner_highlight_html(display_text, entities)
    st.markdown(ner_html, unsafe_allow_html=True)

# ==================== KHU VỰC D: BẢNG QUAN HỆ & ĐỒ THỊ TRI THỨC ====================
st.divider()
st.subheader("3. Trích xuất quan hệ (IRE) & Đồ thị Tri thức")

tab_table, tab_kg = st.tabs(["📋 Bảng Quan hệ (IRE)", "🕸️ Sơ đồ Đồ thị Tri thức (Knowledge Graph)"])

with tab_table:
    if not entities:
        st.info("Chưa có thực thể nào để trích xuất quan hệ.")
    elif not relations:
        st.info(
            f"Không tìm thấy quan hệ nào đạt ngưỡng độ tin cậy ≥ **{conf_threshold:.2f}**. "
            "Điều này là bình thường với các câu bẫy âm tính (Hard Negative) hoặc khi bạn đặt ngưỡng lọc quá cao."
        )
    else:
        df_rel = pd.DataFrame(
            [
                {
                    "Thực thể nguồn (Subject)": r["head_text"],
                    "Nhãn nguồn": r["head_label"],
                    "Quan hệ": r["relation"],
                    "Thực thể đích (Object)": r["tail_text"],
                    "Nhãn đích": r["tail_label"],
                    "Độ tin cậy": round(float(r["score"]), 4),
                }
                for r in relations
            ]
        )
        st.dataframe(
            df_rel,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Độ tin cậy": st.column_config.ProgressColumn(
                    "Độ tin cậy",
                    format="%.2f",
                    min_value=0.0,
                    max_value=1.0,
                )
            },
        )

with tab_kg:
    if not entities:
        st.info("Không có thực thể nào để khởi tạo đỉnh
