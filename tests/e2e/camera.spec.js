const { test, expect } = require("@playwright/test");
const path = require("path");

const fakeCamera = path.join(__dirname, "..", "fixtures", "camera_gia_lap.mjpeg");
const shot = (name) => path.join(__dirname, "..", "..", "screenshots", name);

test.use({
  permissions: ["camera"],
  launchOptions: {
    args: [
      "--use-fake-ui-for-media-stream",
      "--use-fake-device-for-media-stream",
      `--use-file-for-fake-video-capture=${fakeCamera}`,
    ],
  },
});

test("chuyển sang camera trực tiếp hiển thị khung chờ và nút bật camera", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("radio", { name: "Camera trực tiếp" }).check();
  await expect(page.getByRole("button", { name: "Bật camera" })).toBeVisible();
  await expect(page.getByText("Camera đang tắt")).toBeVisible();
  await expect(page.getByRole("button", { name: "Chụp và phân tích đầy đủ" })).toBeDisabled();
  await expect(page.locator("#drop")).toBeHidden();
  await expect(page.locator("#submit")).toBeHidden();
  await page.screenshot({ path: shot("12_camera_dang_tat.png"), fullPage: true });
});

test("camera trực tiếp khoanh nốt mụn theo từng khung hình", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("radio", { name: "Camera trực tiếp" }).check();
  const firstFrame = page.waitForResponse("**/api/realtime", { timeout: 120000 });
  await page.getByRole("button", { name: "Bật camera" }).click();
  const first = await (await firstFrame).json();
  expect(first.image_size).toEqual([1280, 720]);
  expect(first.lesions.length).toBeGreaterThan(0);
  expect(first.classified).toBe(first.lesions.length);

  await expect(page.getByText("Trực tiếp", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Tắt camera" })).toBeVisible();
  await expect.poll(async () => Number(await page.locator("#live").getAttribute("data-frames")), { timeout: 60000 }).toBeGreaterThan(15);
  await expect(page.locator("#liveTotal")).toContainText("nốt mụn");
  await expect(page.locator("#liveMeta")).toContainText("khung hình/giây");
  await expect(page.locator("#error")).toBeHidden();

  const later = await (await page.waitForResponse("**/api/realtime")).json();
  expect(later.classified).toBeLessThan(later.lesions.length);
  const painted = await page.locator("#overlay").evaluate((canvas) => {
    const pixels = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
    let count = 0;
    for (let i = 3; i < pixels.length; i += 4) if (pixels[i] > 0) count += 1;
    return count;
  });
  expect(painted).toBeGreaterThan(200);
  await page.screenshot({ path: shot("13_camera_truc_tiep.png"), fullPage: true });

  await page.getByRole("button", { name: "Tắt camera" }).click();
  await expect(page.getByText("Camera đang tắt")).toBeVisible();
  await expect(page.getByRole("button", { name: "Bật camera" })).toBeVisible();
});

test("chụp từ camera rồi phân tích đầy đủ ra mức độ và phác đồ", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("radio", { name: "Camera trực tiếp" }).check();
  await page.getByRole("button", { name: "Bật camera" }).click();
  await expect.poll(async () => Number(await page.locator("#live").getAttribute("data-frames")), { timeout: 120000 }).toBeGreaterThan(2);
  const analyzed = page.waitForResponse("**/api/analyze", { timeout: 120000 });
  await page.getByRole("button", { name: "Chụp và phân tích đầy đủ" }).click();
  const body = await (await analyzed).json();
  expect(body.image_size).toEqual([1280, 720]);
  await expect(page.locator("#regimen h3")).not.toBeEmpty({ timeout: 120000 });
  await expect(page.getByRole("radio", { name: "Tải ảnh lên" })).toBeChecked();
  await expect(page.locator("#live")).toBeHidden();
  await expect(page.locator("#dropText")).toContainText("camera_");
  await expect(page.locator("#scale li.on")).toHaveCount(1);
  await page.screenshot({ path: shot("14_chup_tu_camera_phan_tich.png"), fullPage: true });
});

test.describe("camera trên điện thoại", () => {
  test.use({ viewport: { width: 390, height: 844 } });
  test("khung camera không tràn ngang trên màn hình hẹp", async ({ page }) => {
    await page.goto("/");
    await page.getByRole("radio", { name: "Camera trực tiếp" }).check();
    await page.getByRole("button", { name: "Bật camera" }).click();
    await expect.poll(async () => Number(await page.locator("#live").getAttribute("data-frames")), { timeout: 120000 }).toBeGreaterThan(5);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
    expect(overflow).toBeFalsy();
    await page.screenshot({ path: shot("15_camera_dien_thoai.png"), fullPage: true });
  });
});
