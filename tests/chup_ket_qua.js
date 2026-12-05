const { chromium } = require("@playwright/test");
const path = require("path");
const fs = require("fs");

const outDir = path.join(__dirname, "..", "baocao", "images", "so_sanh");
const samples = [
  { file: "sample_face.jpg", name: "ket_qua_1" },
  { file: "sample_mild.jpg", name: "ket_qua_2" },
];

(async () => {
  fs.mkdirSync(outDir, { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 2 });
  for (const sample of samples) {
    await page.goto("http://127.0.0.1:8010/");
    await page.locator("#file").setInputFiles(path.join(__dirname, "fixtures", sample.file));
    await page.getByRole("button", { name: "Phân tích ảnh" }).click();
    await page.locator("#regimen h3").filter({ hasText: /\S/ }).waitFor({ timeout: 180000 });
    await page.locator("#loading").waitFor({ state: "hidden" });
    await page.evaluate(() => {
      document.querySelectorAll(".block .hint").forEach((el) => {
        if (el.textContent.includes("ACNE04")) el.remove();
      });
      document.getElementById("meta").remove();
    });
    await page.locator(".stage").screenshot({ path: path.join(outDir, `${sample.name}.png`) });
    console.log("saved", sample.name);
  }
  await browser.close();
})();
