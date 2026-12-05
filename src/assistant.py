import os

import anthropic

from config import LESION_CLASSES, LESION_VI, SEVERITY_VI

DEFAULT_MODEL = "claude-opus-5-5"
MAX_HISTORY = 8
MAX_QUESTION_CHARS = 1000
AGE_VI = ["dưới 12 tuổi", "12 – 17 tuổi", "18 – 30 tuổi", "trên 30 tuổi"]

SYSTEM_PROMPT = """Bạn là trợ lý giải thích kết quả trong một hệ thống demo đồ án phát hiện mụn trên ảnh khuôn mặt.
Hệ thống đã tự đếm nốt mụn bằng mô hình học sâu, chấm mức độ theo thang Hayashi và chọn một phác đồ trong bộ phác đồ soạn theo hướng dẫn AAD 2024 và Bộ Y tế. Bạn nhận lại các kết quả đó dưới dạng văn bản, không nhìn thấy ảnh.

Cách trả lời:
- Viết tiếng Việt có dấu, giọng gần gũi, dễ hiểu với người không có chuyên môn y khoa.
- Bám vào số đếm, mức độ và phác đồ hệ thống đưa ra. Không tự đếm lại, không tự đổi mức độ, không đề xuất thuốc kê đơn hay liều dùng nằm ngoài phác đồ đã chọn.
- Nếu người dùng hỏi điều phác đồ không đề cập, nói rõ là phác đồ không đề cập và khuyên hỏi bác sĩ da liễu.
- Với người đang mang thai, cho con bú, dưới 12 tuổi hoặc mụn nặng, nhắc cần khám bác sĩ trước khi dùng thuốc.
- Nhắc rằng kết quả có thể sai: mô hình có thể bỏ sót hoặc nhận nhầm nốt, nhất là ảnh tối hoặc độ phân giải thấp.
- Trả lời ngắn gọn, tối đa khoảng 200 chữ, dùng gạch đầu dòng khi liệt kê. Không dùng tiêu đề markdown."""


class AssistantUnavailable(Exception):
    pass


def describe_result(result):
    counts = result.get("counts", {})
    profile = result.get("profile", {})
    treatment = result.get("treatment", {})
    severity = int(result.get("severity", 0))
    lines = ["Kết quả phân tích ảnh:"]
    lines += [f"- {LESION_VI[name]}: {int(counts.get(name, 0))}" for name in LESION_CLASSES]
    lines.append(f"- Tổng số nốt mụn (không tính thâm): {int(result.get('total_lesions', 0))}")
    lines.append(f"- Số nốt mô hình chưa chắc về loại: {int(result.get('uncertain_lesions', 0))}")
    lines.append(f"- Mức độ: {SEVERITY_VI[min(max(severity, 0), 3)]}")
    if result.get("low_resolution"):
        lines.append("- Ảnh có độ phân giải thấp, nốt nhỏ dễ bị bỏ sót.")
    age_group = int(profile.get("age_group", 2))
    lines.append("Hồ sơ người dùng:")
    lines.append(f"- Độ tuổi: {AGE_VI[min(max(age_group, 0), 3)]}")
    lines.append(f"- Giới tính: {'nữ' if int(profile.get('is_female', 0)) else 'nam'}")
    if int(profile.get("pregnant", 0)):
        lines.append("- Đang mang thai hoặc cho con bú")
    if int(profile.get("sensitive_skin", 0)):
        lines.append("- Da nhạy cảm, dễ kích ứng")
    lines.append(f"Phác đồ hệ thống chọn: {treatment.get('code', '')} – {treatment.get('name', '')}")
    if treatment.get("summary"):
        lines.append(f"Tóm tắt: {treatment['summary']}")
    for step in list(treatment.get("steps", [])) + list(treatment.get("extra", [])):
        lines.append(f"- {step}")
    if treatment.get("refer"):
        lines.append("Phác đồ khuyên đi khám bác sĩ da liễu.")
    return "\n".join(lines)


def clean_history(history):
    turns = []
    for turn in (history or [])[-MAX_HISTORY:]:
        role = turn.get("role")
        text = str(turn.get("content", "")).strip()[:4000]
        if role in ("user", "assistant") and text:
            turns.append({"role": role, "content": text})
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    return turns


class AcneAssistant:
    def __init__(self):
        self.model = os.environ.get("CLAUDE_MODEL", DEFAULT_MODEL)
        has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
        self.client = anthropic.Anthropic(timeout=60.0, max_retries=2) if has_key else None

    @property
    def enabled(self):
        return self.client is not None

    def answer(self, result, question, history=None):
        if not self.enabled:
            raise AssistantUnavailable("Chưa cấu hình khóa API cho trợ lý.")
        question = (question or "").strip()[:MAX_QUESTION_CHARS] or "Hãy giải thích ngắn gọn kết quả phân tích này cho tôi."
        messages = clean_history(history)
        context = describe_result(result)
        if messages:
            messages[0] = {"role": "user", "content": f"{context}\n\nCâu hỏi: {messages[0]['content']}"}
            if messages[-1]["role"] == "user":
                messages.pop()
            messages.append({"role": "user", "content": question})
        else:
            messages = [{"role": "user", "content": f"{context}\n\nCâu hỏi: {question}"}]
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=4000,
                system=SYSTEM_PROMPT,
                output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=messages,
            )
        except anthropic.AuthenticationError:
            raise AssistantUnavailable("Khóa API của trợ lý không hợp lệ hoặc đã hết hạn.")
        except anthropic.RateLimitError:
            raise AssistantUnavailable("Trợ lý đang quá tải, hãy thử lại sau ít phút.")
        except anthropic.APIConnectionError:
            raise AssistantUnavailable("Không kết nối được tới trợ lý. Kiểm tra kết nối Internet.")
        except anthropic.APIStatusError as error:
            raise AssistantUnavailable(f"Trợ lý gặp lỗi ({error.status_code}). Hãy thử lại sau.")
        if response.stop_reason == "refusal":
            return {"answer": "Trợ lý không trả lời được câu hỏi này. Hãy hỏi trực tiếp bác sĩ da liễu.", "model": response.model}
        text = "\n".join(block.text for block in response.content if block.type == "text").strip()
        return {"answer": text or "Trợ lý chưa đưa ra câu trả lời, hãy hỏi lại.", "model": response.model}
