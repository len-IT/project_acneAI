const { test, expect } = require("@playwright/test");
const path = require("path");

const sample = path.join(__dirname, "..", "fixtures", "sample_face.jpg");
const mild = path.join(__dirname, "..", "fixtures", "sample_mild.jpg");
const shot = (name) => path.join(__dirname, "..", "..", "screenshots", name);

const historyTotal = async (request) => (await (await request.get("/api/history?limit=1")).json()).total;

async function analyze(page, file) {
  await page.locator("#file").setInputFiles(file);
  const response = page.waitForResponse("**/api/analyze", { timeout: 120000 });
  await page.locator("#submit").click();
  const body = await (await response).json();
  await expect(page.locator("#regimen h3")).not.toBeEmpty({ timeout: 120000 });
  return body;
}

test("phân tích xong được lưu vào lịch sử và xem lại được sau khi tải lại trang", async ({ page, request }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Lịch sử phân tích" })).toBeVisible();
  const before = await historyTotal(request);

  await page.getByRole("radio", { name: "Nữ" }).check();
  const body = await analyze(page, sample);
  expect(body.history_id).toMatch(/^[0-9a-f]{32}$/);
  expect(await historyTotal(request)).toBe(before + 1);

  const card = page.locator(`.history-item[data-id="${body.history_id}"]`);
  await expect(card).toBeVisible();
  await expect(card).toHaveClass(/active/);
  await expect(card).toContainText(`${body.total_lesions} nốt mụn`);
  await expect(card).toContainText(body.severity_vi);
  await expect(card).toContainText(`Phác đồ ${body.treatment.code}`);
  await expect(page.locator("#historyTotal")).toContainText(`${before + 1} lần phân tích`);
  const totalLine = await page.locator("#totalLine").textContent();
  const regimen = await page.locator("#regimen h3").textContent();
  await page.screenshot({ path: shot("16_lich_su_phan_tich.png"), fullPage: true });

  await page.reload();
  await expect(page.locator("#viewer")).toBeHidden();
  await expect(page.locator("#results")).toBeHidden();
  const thumbnail = page.locator(`.history-item[data-id="${body.history_id}"] img`);
  await expect(thumbnail).toBeVisible();
  await expect.poll(() => thumbnail.evaluate((img) => img.naturalWidth)).toBeGreaterThan(0);

  await page.locator(`.history-item[data-id="${body.history_id}"] .history-open`).click();
  await expect(page.locator("#results")).toBeVisible();
  await expect(page.locator("#totalLine")).toHaveText(totalLine);
  await expect(page.locator("#regimen h3")).toHaveText(regimen);
  await expect(page.locator("#scale li.on")).toHaveCount(1);
  await expect(page.locator("#meta")).toContainText("Xem lại lần phân tích lúc");
  await expect(page.locator("#meta")).toContainText("hồ sơ: nữ");
  await expect(page.locator("#submit")).toBeDisabled();
  const size = await page.locator("#canvas").evaluate((canvas) => [canvas.width, canvas.height]);
  expect(size[0]).toBeGreaterThan(200);
  expect(size[1]).toBeGreaterThan(200);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: shot("17_xem_lai_lich_su.png"), fullPage: true });
});

test("bỏ chọn lưu lịch sử thì kết quả không được lưu", async ({ page, request }) => {
  await page.goto("/");
  const before = await historyTotal(request);
  await page.getByRole("checkbox", { name: "Lưu kết quả vào lịch sử" }).uncheck();
  const body = await analyze(page, mild);
  expect(body.history_id).toBeNull();
  expect(await historyTotal(request)).toBe(before);
  await expect(page.locator(".history-item.active")).toHaveCount(0);
});

test("xóa một lần phân tích khỏi lịch sử", async ({ page, request }) => {
  await page.goto("/");
  const body = await analyze(page, mild);
  const before = await historyTotal(request);
  const card = page.locator(`.history-item[data-id="${body.history_id}"]`);
  await expect(card).toBeVisible();

  await page.getByRole("button", { name: "Xóa toàn bộ lịch sử" }).click();
  await expect(page.locator("#historyClear")).toContainText("Bấm lần nữa");
  expect(await historyTotal(request)).toBe(before);

  await card.locator(".history-delete").click();
  await expect(card).toHaveCount(0);
  await expect(page.locator("#results")).toBeHidden();
  expect(await historyTotal(request)).toBe(before - 1);
  expect((await request.get(`/api/history/${body.history_id}`)).status()).toBe(404);
  expect((await request.get(`/api/history/${body.history_id}/image`)).status()).toBe(404);
  expect((await request.get("/api/history/khong-hop-le")).status()).toBe(404);
});

test.describe("lịch sử trên điện thoại", () => {
  test.use({ viewport: { width: 390, height: 844 } });
  test("danh sách lịch sử không tràn ngang trên màn hình hẹp", async ({ page }) => {
    await page.goto("/");
    const body = await analyze(page, sample);
    await expect(page.locator(`.history-item[data-id="${body.history_id}"]`)).toBeVisible();
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    expect(overflow).toBeFalsy();
    await page.locator("#history").scrollIntoViewIfNeeded();
    await page.screenshot({ path: shot("18_lich_su_dien_thoai.png"), fullPage: true });
  });
});
