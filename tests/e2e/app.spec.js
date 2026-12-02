const { test, expect } = require("@playwright/test");
const path = require("path");

const sample = path.join(__dirname, "..", "fixtures", "sample_face.jpg");
const mild = path.join(__dirname, "..", "fixtures", "sample_mild.jpg");
const shot = (name) => path.join(__dirname, "..", "..", "screenshots", name);

test("trang chủ hiển thị form phân tích", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Phân tích ảnh khuôn mặt" })).toBeVisible();
  await expect(page.getByText("Chưa có ảnh")).toBeVisible();
  await expect(page.locator("#results")).toBeHidden();
  await expect(page.getByRole("button", { name: "Phân tích ảnh" })).toBeDisabled();
  await page.screenshot({ path: shot("01_trang_chu.png"), fullPage: true });
});

test("phân tích ảnh mụn trung bình: khoanh nốt mụn, đếm loại, gợi ý phác đồ", async ({ page }) => {
  await page.goto("/");
  await page.locator("#file").setInputFiles(sample);
  await expect(page.locator("#viewer")).toBeVisible();
  await page.getByRole("button", { name: "Phân tích ảnh" }).click();
  await expect(page.locator("#regimen h3")).not.toBeEmpty({ timeout: 120000 });
  await expect(page.getByRole("heading", { name: "Sổ đếm tổn thương" })).toBeVisible();
  await expect(page.locator("#loading")).toBeHidden();
  await expect(page.locator("#totalLine")).toContainText("nốt mụn");
  await expect(page.locator("#scale li.on")).toHaveCount(1);
  await expect(page.locator("#regimen h3")).not.toBeEmpty();
  await expect(page.getByText("KHÔNG thay thế chẩn đoán")).toBeVisible();
  await page.screenshot({ path: shot("02_ket_qua_phan_tich.png"), fullPage: true });

  await page.locator('.ledger button[data-key="dark_spot"]').click();
  await expect(page.locator('.ledger button[data-key="dark_spot"]')).toHaveAttribute("aria-pressed", "false");
  await page.screenshot({ path: shot("03_an_vet_tham.png"), fullPage: true });
});

test("hồ sơ nữ mang thai nhận phác đồ an toàn thai kỳ", async ({ page }) => {
  await page.goto("/");
  await page.locator("#file").setInputFiles(sample);
  await page.getByRole("radio", { name: "Nữ" }).check();
  await page.getByRole("checkbox", { name: "Đang mang thai hoặc cho con bú" }).check();
  await page.getByRole("button", { name: "Phân tích ảnh" }).click();
  await expect(page.locator("#regimen")).toContainText("mang thai", { timeout: 120000 });
  await page.screenshot({ path: shot("04_phac_do_thai_ky.png"), fullPage: true });
});

test("ảnh mụn nhẹ", async ({ page }) => {
  await page.goto("/");
  await page.locator("#file").setInputFiles(mild);
  await page.getByRole("button", { name: "Phân tích ảnh" }).click();
  await expect(page.locator("#regimen h3")).not.toBeEmpty({ timeout: 120000 });
  await expect(page.getByRole("heading", { name: "Sổ đếm tổn thương" })).toBeVisible();
  await expect(page.locator("#loading")).toBeHidden();
  await page.screenshot({ path: shot("05_ket_qua_mun_nhe.png"), fullPage: true });
});

test("báo lỗi khi chọn tệp không phải ảnh", async ({ page }) => {
  await page.goto("/");
  await page.locator("#file").setInputFiles({ name: "ghichu.txt", mimeType: "text/plain", buffer: Buffer.from("abc") });
  await expect(page.getByRole("alert")).toContainText("không phải ảnh");
  await page.screenshot({ path: shot("06_loi_tep_khong_hop_le.png"), fullPage: true });
});

test.describe("giao diện điện thoại", () => {
  test.use({ viewport: { width: 390, height: 844 } });
  test("kết quả hiển thị gọn trên màn hình hẹp", async ({ page }) => {
    await page.goto("/");
    await page.locator("#file").setInputFiles(sample);
    await page.getByRole("button", { name: "Phân tích ảnh" }).click();
    await expect(page.locator("#regimen h3")).not.toBeEmpty({ timeout: 120000 });
  await expect(page.getByRole("heading", { name: "Sổ đếm tổn thương" })).toBeVisible();
  await expect(page.locator("#loading")).toBeHidden();
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    expect(overflow).toBeFalsy();
    await page.screenshot({ path: shot("07_dien_thoai.png"), fullPage: true });
  });
});

test("ảnh độ phân giải thấp hiện cảnh báo và đánh dấu nốt chưa chắc chắn", async ({ page }) => {
  await page.goto("/");
  await page.locator("#file").setInputFiles(path.join(__dirname, "..", "fixtures", "sample_lowres.jpg"));
  await page.getByRole("button", { name: "Phân tích ảnh" }).click();
  await expect(page.locator("#regimen h3")).not.toBeEmpty({ timeout: 120000 });
  await expect(page.locator("#lowRes")).toBeVisible();
  await expect(page.locator("#lowRes")).toContainText("độ phân giải thấp");
  await page.screenshot({ path: shot("08_canh_bao_anh_thap.png"), fullPage: true });
});

test("chế độ sàng lọc khoanh thêm vùng nghi ngờ, giữ nguyên số đếm và phác đồ", async ({ page }) => {
  await page.goto("/");
  await page.locator("#file").setInputFiles(sample);
  await expect(page.locator("#modeHint")).toContainText("Chỉ khoanh nốt");
  const accurateResponse = page.waitForResponse("**/api/analyze", { timeout: 120000 });
  await page.getByRole("button", { name: "Phân tích ảnh" }).click();
  const accurate = await (await accurateResponse).json();
  await expect(page.locator("#regimen h3")).not.toBeEmpty({ timeout: 120000 });
  await expect(page.locator("#screeningNote")).toBeHidden();
  expect(accurate.mode).toBe("accurate");

  await page.getByRole("radio", { name: "Sàng lọc" }).check();
  await expect(page.locator("#modeHint")).toContainText("82%");
  const screeningResponse = page.waitForResponse("**/api/analyze", { timeout: 120000 });
  await page.getByRole("button", { name: "Phân tích ảnh" }).click();
  const screening = await (await screeningResponse).json();
  await expect(page.locator("#screeningNote")).toBeVisible({ timeout: 120000 });
  await expect(page.locator("#screeningNote")).toContainText("Chế độ sàng lọc");
  expect(screening.mode).toBe("screening");
  expect(screening.lesions.length).toBeGreaterThan(accurate.lesions.length);
  expect(screening.total_lesions).toBe(accurate.total_lesions);
  expect(screening.treatment.code).toBe(accurate.treatment.code);
  expect(screening.severity).toBe(accurate.severity);
  await page.screenshot({ path: shot("09_che_do_sang_loc.png"), fullPage: true });
});

test("trợ lý giải thích kết quả và trả lời câu hỏi tiếp theo", async ({ page }) => {
  await page.goto("/");
  await page.locator("#file").setInputFiles(sample);
  await page.getByRole("radio", { name: "Nữ" }).check();
  await page.getByRole("checkbox", { name: "Đang mang thai hoặc cho con bú" }).check();
  await page.getByRole("button", { name: "Phân tích ảnh" }).click();
  await expect(page.locator("#regimen h3")).not.toBeEmpty({ timeout: 120000 });
  await expect(page.getByRole("heading", { name: "Hỏi trợ lý về kết quả" })).toBeVisible();

  const firstAnswer = page.waitForResponse("**/api/assistant", { timeout: 120000 });
  await page.getByRole("button", { name: "Giải thích kết quả" }).click();
  await expect(page.locator(".bubble.bot.wait")).toBeVisible();
  expect((await firstAnswer).ok()).toBeTruthy();
  await expect(page.locator(".bubble.bot:not(.wait):not(.fail)")).toHaveCount(1);
  await expect(page.locator(".bubble.bot").first()).toContainText(/nốt|mụn/);

  const secondAnswer = page.waitForResponse("**/api/assistant", { timeout: 120000 });
  await page.getByLabel("Câu hỏi cho trợ lý").fill("Tôi có tự mua isotretinoin uống được không?");
  await page.getByRole("button", { name: "Gửi" }).click();
  const second = await (await secondAnswer).json();
  expect(second.answer.length).toBeGreaterThan(20);
  await expect(page.locator(".bubble.user")).toHaveCount(2);
  await expect(page.locator(".bubble.bot:not(.wait):not(.fail)")).toHaveCount(2);
  await expect(page.locator(".bubble.bot").last()).toContainText(/bác sĩ/);
  await page.locator("#assistant").scrollIntoViewIfNeeded();
  await page.screenshot({ path: shot("10_tro_ly_hoi_dap.png"), fullPage: true });
  await page.locator("#chatLog").evaluate((log) => (log.style.maxHeight = "none"));
  await page.locator("#assistant").screenshot({ path: shot("11_khung_tro_ly.png") });
});
