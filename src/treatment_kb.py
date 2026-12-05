REGIMENS = {
    "T0": {
        "name": "Chăm sóc da cơ bản, phòng ngừa",
        "summary": "Hầu như không có mụn hoạt động. Duy trì chu trình chăm sóc da nhẹ nhàng để phòng ngừa.",
        "steps": [
            "Rửa mặt 2 lần/ngày bằng sữa rửa mặt dịu nhẹ, pH cân bằng, không chứa xà phòng.",
            "Dùng kem dưỡng ẩm không gây bít tắc lỗ chân lông (non-comedogenic).",
            "Chống nắng phổ rộng SPF 30+ mỗi sáng, thoa lại sau 2-3 giờ khi ra ngoài.",
            "Không nặn, cạy mụn; thay vỏ gối và khăn mặt thường xuyên.",
        ],
        "refer": False,
    },
    "T1": {
        "name": "Mụn nhân (mụn đầu đen, đầu trắng) mức nhẹ",
        "summary": "Chủ yếu là mụn không viêm. Ưu tiên thuốc thông thoáng lỗ chân lông.",
        "steps": [
            "Retinoid bôi: adapalene 0,1% gel bôi mỏng toàn vùng mụn mỗi tối (bắt đầu cách ngày trong 2 tuần đầu).",
            "Có thể phối hợp salicylic acid (BHA) 0,5-2% dạng sữa rửa mặt hoặc toner vào buổi sáng.",
            "Dưỡng ẩm và chống nắng đầy đủ vì retinoid làm da nhạy nắng, dễ khô.",
            "Đánh giá lại sau 8-12 tuần; không tự lấy nhân mụn tại nhà.",
        ],
        "refer": False,
    },
    "T2": {
        "name": "Mụn viêm nhẹ / mụn hỗn hợp nhẹ",
        "summary": "Có mụn sẩn, mụn mủ số lượng ít. Phối hợp kháng khuẩn và retinoid bôi.",
        "steps": [
            "Benzoyl peroxide (BPO) 2,5-5% bôi chấm hoặc dạng rửa vào buổi sáng.",
            "Retinoid bôi (adapalene 0,1%) mỗi tối, hoặc dạng phối hợp cố định adapalene + BPO.",
            "Nếu viêm nhiều hơn: clindamycin 1% bôi, LUÔN dùng kèm BPO để tránh kháng thuốc.",
            "Dưỡng ẩm, chống nắng; đánh giá lại sau 6-8 tuần.",
        ],
        "refer": False,
    },
    "T3": {
        "name": "Mụn viêm mức trung bình",
        "summary": "Mụn viêm lan rộng hoặc đã có nốt bọc nhỏ. Cần bác sĩ da liễu kê đơn.",
        "steps": [
            "Phác đồ bôi 3 thành phần: retinoid + BPO ± kháng sinh bôi.",
            "Bác sĩ có thể kê kháng sinh uống nhóm tetracycline (doxycycline) tối đa 3-4 tháng, phối hợp thuốc bôi.",
            "Nữ giới có thể được cân nhắc thuốc nội tiết (thuốc tránh thai phối hợp, spironolactone) theo chỉ định.",
            "Tái khám sau 6-8 tuần để điều chỉnh phác đồ.",
        ],
        "refer": True,
    },
    "T4": {
        "name": "Mụn nặng / mụn bọc - nang",
        "summary": "Nhiều mụn viêm hoặc mụn bọc nang, nguy cơ để lại sẹo cao. Cần khám bác sĩ da liễu sớm.",
        "steps": [
            "Khám bác sĩ da liễu càng sớm càng tốt để hạn chế sẹo.",
            "Isotretinoin uống là lựa chọn hàng đầu cho mụn nặng, mụn nang (bắt buộc theo dõi xét nghiệm, tránh thai tuyệt đối).",
            "Có thể dùng kháng sinh uống + thuốc bôi trong giai đoạn đầu.",
            "Nốt nang lớn, đau: bác sĩ có thể tiêm corticoid nội tổn thương.",
        ],
        "refer": True,
    },
    "T5": {
        "name": "Phác đồ an toàn cho phụ nữ mang thai / cho con bú",
        "summary": "Tránh tuyệt đối retinoid (bôi và uống), tetracycline, spironolactone.",
        "steps": [
            "Azelaic acid 15-20% bôi 1-2 lần/ngày (an toàn khi mang thai).",
            "Benzoyl peroxide nồng độ thấp (2,5%) bôi chấm.",
            "Nếu viêm nhiều: clindamycin hoặc erythromycin bôi, phối hợp BPO, theo chỉ định bác sĩ.",
            "Luôn hỏi ý kiến bác sĩ sản khoa và da liễu trước khi dùng bất kỳ thuốc nào.",
        ],
        "refer": True,
    },
}

DARK_SPOT_ADDON = [
    "Thâm sau mụn: azelaic acid 10-20%, niacinamide 4-5% hoặc vitamin C bôi buổi sáng.",
    "Chống nắng nghiêm ngặt là yếu tố quan trọng nhất để thâm mờ nhanh.",
]
SENSITIVE_NOTE = "Da nhạy cảm: dùng nồng độ thấp nhất, bôi cách ngày, thử trên vùng nhỏ trước 2-3 ngày."
DISCLAIMER = (
    "Kết quả chỉ mang tính tham khảo, hỗ trợ sàng lọc, KHÔNG thay thế chẩn đoán của bác sĩ da liễu. "
    "Thuốc kê đơn (kháng sinh uống, isotretinoin, nội tiết) chỉ dùng khi có chỉ định của bác sĩ."
)

FEATURES = [
    "blackhead",
    "whitehead",
    "papule",
    "pustule",
    "nodule",
    "dark_spot",
    "total_lesions",
    "inflammatory",
    "comedonal",
    "severity",
    "age_group",
    "is_female",
    "pregnant",
    "sensitive_skin",
]
LABELS = ["T0", "T1", "T2", "T3", "T4", "T5"]


def derived(counts):
    comedonal = counts["blackhead"] + counts["whitehead"]
    inflammatory = counts["papule"] + counts["pustule"]
    total = comedonal + inflammatory + counts["nodule"]
    return comedonal, inflammatory, total


def guideline_label(row):
    comedonal, inflammatory, total = row["comedonal"], row["inflammatory"], row["total_lesions"]
    nodule, severity = row["nodule"], row["severity"]
    if total == 0:
        return "T0"
    if row["pregnant"]:
        return "T5"
    if nodule >= 3 or severity >= 2:
        return "T4"
    if nodule >= 1 or severity == 1 or inflammatory >= 15:
        return "T3"
    if inflammatory >= 1:
        return "T2"
    if comedonal >= 1:
        return "T1"
    return "T0"


def build_advice(label, row):
    regimen = REGIMENS[label]
    extra = []
    if row.get("dark_spot", 0) > 0:
        extra += DARK_SPOT_ADDON
    if row.get("sensitive_skin"):
        extra.append(SENSITIVE_NOTE)
    if row.get("age_group") == 0:
        extra.append("Người dưới 12 tuổi: nên khám bác sĩ da liễu nhi trước khi dùng thuốc.")
    return {
        "code": label,
        "name": regimen["name"],
        "summary": regimen["summary"],
        "steps": regimen["steps"],
        "extra": extra,
        "refer": regimen["refer"],
        "disclaimer": DISCLAIMER,
    }
