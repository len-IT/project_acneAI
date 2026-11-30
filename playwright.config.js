const { defineConfig } = require("@playwright/test");

module.exports = defineConfig({
  testDir: "tests/e2e",
  timeout: 180000,
  workers: 1,
  reporter: [["list"]],
  use: { baseURL: "http://127.0.0.1:8010", viewport: { width: 1440, height: 900 } },
});
